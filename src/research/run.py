"""Run a predefined smoke, pilot or final Monte Carlo experiment matrix."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import tomllib
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from statsmodels.stats.proportion import proportion_confint

from src.research.design import analytical_targets, comparison

ROOT = Path(__file__).resolve().parents[2]
PROBABILITIES = {"reject", "coverage", "fwer"}


def streams(seed, stage_id, condition_id, replication):
    """Stable PCG64 substreams, independent of traversal order and method list."""
    sequence = np.random.SeedSequence(seed, spawn_key=(stage_id, condition_id, replication))
    data, bootstrap = sequence.spawn(2)
    return np.random.Generator(np.random.PCG64(data)), np.random.Generator(
        np.random.PCG64(bootstrap)
    )


def mean_and_mcse(values):
    values = np.asarray(values, dtype=float)
    return {
        "value": float(values.mean()),
        "mcse": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None,
    }


def summarize(rows, truth):
    if not rows:
        return {}
    metrics = {}
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        if key == "estimate":
            errors = values - truth
            metrics["bias"] = mean_and_mcse(errors)
            mse = mean_and_mcse(errors**2)
            rmse = np.sqrt(mse["value"])
            metrics["rmse"] = {
                "value": float(rmse),
                "mcse": mse["mcse"] / (2 * rmse) if rmse and mse["mcse"] is not None else None,
            }
            if len(values) > 1:
                sd = values.std(ddof=1)
                squared = (values - values.mean()) ** 2
                metrics["empirical_sd"] = {
                    "value": float(sd),
                    "mcse": float(squared.std(ddof=1) / (2 * sd * np.sqrt(len(values))))
                    if sd
                    else None,
                }
        else:
            output_name = "fdr" if key == "fdp" else key
            metrics[output_name] = mean_and_mcse(values)
            if key in PROBABILITIES or key.startswith("stop_look_"):
                metrics[output_name]["mc_interval_95"] = [
                    float(value)
                    for value in proportion_confint(
                        int(values.sum()),
                        len(values),
                        method="wilson",
                    )
                ]
            if key in {"max_weight", "min_overlap"}:
                metrics[output_name]["quantiles_05_50_95"] = np.quantile(
                    values,
                    [0.05, 0.5, 0.95],
                ).tolist()
    return metrics


def paired_reduction(reference, adjusted):
    pairs = [
        (left["estimate"], right["estimate"])
        for left, right in zip(reference, adjusted, strict=True)
        if left is not None and right is not None
    ]
    if len(pairs) < 2:
        return None
    x, y = np.asarray(pairs).T
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    if vx == 0:
        return None
    ratio = vy / vx
    squared_x, squared_y = (x - x.mean()) ** 2, (y - y.mean()) ** 2
    influence = (ratio * squared_x - squared_y) / vx
    return {
        "value": float(1 - ratio),
        "mcse": float(influence.std(ddof=1) / np.sqrt(len(pairs))),
        "paired_replications": len(pairs),
    }


def run_condition(condition, stage, seed, alpha, bootstrap_batch, evidence=None):
    start = perf_counter()
    replications = stage.get("replications", condition["final_replications"])
    methods = condition["methods"]
    results = {method: [] for method in methods}
    failures = {method: Counter() for method in methods}
    failed_rows = {method: {} for method in methods}
    for index in range(replications):
        data, bootstrap = streams(seed, stage["id"], condition["id"], index)
        try:
            observations, errors = comparison(condition, data, bootstrap, alpha, bootstrap_batch)
        except Exception as error:
            raise RuntimeError(f"Condition {condition['id']}, replication index {index}") from error
        if observations.keys() & errors.keys() or (observations.keys() | errors.keys()) != set(
            methods
        ):
            raise RuntimeError(f"Incomplete method accounting in condition {condition['id']}")
        for method in methods:
            results[method].append(observations.get(method))
            if method in errors:
                failures[method][errors[method]] += 1
                failed_rows[method][str(index)] = errors[method]

    summaries = {}
    for method, records in results.items():
        valid = [row for row in records if row is not None]
        metrics = summarize(valid, condition["effect"])
        for metric in metrics.values():
            metric["denominator"] = len(valid)
        if condition["module"] == "variance" and method != "welch":
            reduction = paired_reduction(results["welch"], records)
            if reduction is not None:
                metrics["variance_reduction"] = reduction
                if analytical_targets(condition, alpha):
                    metrics["equivalent_sample_size_reduction"] = reduction
        summaries[method] = {
            "attempted": replications,
            "completed": len(valid),
            "failures": dict(failures[method]),
            "metrics": metrics,
        }
    summary = {
        "condition": condition,
        "replications": replications,
        "completed_replications": replications,
        "all_methods_succeeded": sum(
            all(row is not None for row in aligned)
            for aligned in zip(*results.values(), strict=True)
        ),
        "targets": analytical_targets(condition, alpha),
        "methods": summaries,
    }
    if evidence is not None:
        evidence.mkdir(parents=True, exist_ok=True)
        columns = {}
        for method, records in results.items():
            fields = sorted({key for row in records if row is not None for key in row})
            columns[f"{method}__valid"] = np.array([row is not None for row in records])
            for field in fields:
                columns[f"{method}__{field}"] = np.array(
                    [row[field] if row is not None else np.nan for row in records], dtype=float
                )
        path = evidence / f"{condition['id']:02}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **columns)
        temporary.replace(path)
        summary["evidence"] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
            "failed_rows": failed_rows,
            "worker_peak_rss_bytes": peak_rss(psutil.Process()),
        }
    summary["wall_seconds"] = perf_counter() - start
    if evidence is not None:
        write_json(evidence / f"{condition['id']:02}.json", summary)
    return summary


def peak_rss(process):
    if platform.system() == "Windows":
        return process.memory_info().peak_wset
    try:
        import resource
    except ImportError:
        return None
    scale = 1 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def run(matrix, stage_name, *, evidence=None, jobs=1):
    start = perf_counter()
    raw_matrix = matrix.read_bytes()
    specification = tomllib.loads(raw_matrix.decode("utf-8"))
    stage = specification["stage"][stage_name]
    seed, alpha = specification["seed"], specification["alpha"]
    process = psutil.Process()
    memory = psutil.virtual_memory()
    conditions = [
        {**specification["module"][entry["module"]], **entry}
        for entry in specification["condition"]
    ]
    if len({entry["id"] for entry in conditions}) != len(conditions):
        raise ValueError("Condition IDs must be unique")
    # Bootstrap indexing can hold a float and an index per observation in a batch.
    # Cap it at 32 rows for this matrix, with a 1% available-memory ceiling.
    largest_n = max((c["n"] for c in conditions if "bootstrap_draws" in c), default=1)
    bootstrap_batch = min(32, max(1, int(memory.available * 0.01) // (16 * largest_n)))
    metadata = {
        "stage": stage_name,
        "stage_id": stage["id"],
        "seed": seed,
        "alpha": alpha,
        "analysis": specification["analysis"],
        "matrix_sha256": hashlib.sha256(raw_matrix).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "versions": {
                package: importlib.metadata.version(package)
                for package in ("numpy", "scipy", "statsmodels", "psutil")
            },
            "logical_cpus": psutil.cpu_count(),
            "physical_cores": psutil.cpu_count(logical=False),
            "ram_bytes": memory.total,
            "available_at_start_bytes": memory.available,
            "bootstrap_batch": bootstrap_batch,
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }
    if evidence is None:
        output = [
            run_condition(condition, stage, seed, alpha, bootstrap_batch)
            for condition in conditions
        ]
        tree_peak = process.memory_info().rss
    else:
        simulation_sources = sorted((ROOT / "src/research").glob("*.py"))
        source_paths = [
            p
            for p in simulation_sources
            if p.stem in {"run", "estimators", "design", "causal", "monitoring"}
        ] + [ROOT / "src/hypothesis_testing.py"]
        identity = {
            "stage": stage_name,
            "stage_id": stage["id"],
            "matrix_sha256": metadata["matrix_sha256"],
            "lock_sha256": metadata["lock_sha256"],
            "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
            "versions": metadata["environment"]["versions"],
            "python": metadata["environment"]["python"],
            "openblas_num_threads": metadata["environment"]["openblas_num_threads"],
            "bootstrap_batch": bootstrap_batch,
        }
        evidence.mkdir(parents=True, exist_ok=True)
        manifest = evidence / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != identity:
                raise ValueError("Existing evidence has a different execution fingerprint")
        else:
            write_json(manifest, identity)
        output, tree_peak = run_checkpoints(
            conditions, stage, seed, alpha, bootstrap_batch, evidence, jobs, process
        )
    return {
        **metadata,
        "conditions": output,
        "jobs": jobs,
        "peak_rss_bytes": peak_rss(process),
        "sampled_process_tree_rss_bytes": tree_peak,
        "wall_seconds": perf_counter() - start,
    }


def run_checkpoints(conditions, stage, seed, alpha, batch, evidence, jobs, process):
    results = {}
    pending = []
    for condition in conditions:
        identifier = condition["id"]
        path = evidence / f"{identifier:02}.json"
        if not path.exists():
            pending.append(condition)
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        arrays = evidence / saved["evidence"]["file"]
        if (
            saved["condition"] != condition
            or saved["replications"] != stage.get("replications", condition["final_replications"])
            or hashlib.sha256(arrays.read_bytes()).hexdigest() != saved["evidence"]["sha256"]
        ):
            raise ValueError(f"Condition {identifier} checkpoint failed validation")
        results[identifier] = saved
    peak = process.memory_info().rss
    if pending:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            tasks = {
                pool.submit(run_condition, c, stage, seed, alpha, batch, evidence): c
                for c in pending
            }
            while tasks:
                done, _ = wait(tasks, timeout=0.5, return_when=FIRST_COMPLETED)
                rss = process.memory_info().rss
                for child in process.children():
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                peak = max(peak, rss)
                for future in done:
                    condition = tasks.pop(future)
                    identifier = condition["id"]
                    try:
                        results[identifier] = future.result()
                    except Exception:
                        import traceback

                        with (evidence / "execution_errors.log").open("a", encoding="utf-8") as log:
                            log.write(f"Condition {identifier}\n{traceback.format_exc()}\n")
                        raise
                    print(
                        f"Completed {len(results)}/{len(conditions)}: {condition['name']}",
                        flush=True,
                    )
    return [results[c["id"]] for c in conditions], peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "pilot", "final"))
    parser.add_argument("--matrix", type=Path, default=ROOT / "studies" / "matrix.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--evidence", type=Path, help="Condition checkpoints and replication metrics"
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or (args.jobs != 1 and args.evidence is None):
        parser.error("Jobs must be positive. Parallel execution requires an evidence directory.")
    if args.output.exists():
        parser.error("Output file already exists")
    output = run(args.matrix, args.stage, evidence=args.evidence, jobs=args.jobs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, output)
    print(f"{args.stage}: {len(output['conditions'])} conditions, {output['wall_seconds']:.3f} s")
    print(f"Peak RSS: {output['peak_rss_bytes']} bytes; output: {args.output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
