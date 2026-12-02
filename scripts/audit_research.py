"""Recalculate final summaries and paired contrasts from condition evidence."""

import csv
import hashlib
import json
import re
import tomllib
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import norm

from src.research.design import comparison
from src.research.run import streams

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports/research"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=1e-12)


def mean_error(values):
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def wilson(events):
    n = len(events)
    p = events.mean()
    z = norm.isf(0.025)
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return [max(center - radius, 0), min(center + radius, 1)]


def verify_metrics(metrics, values, truth):
    checked = set()
    for field, rows in values.items():
        n = len(rows)
        if field == "estimate":
            err = rows - truth
            mse = np.dot(err, err) / n
            rmse = np.sqrt(mse)
            sd = np.sqrt(np.dot(rows - rows.mean(), rows - rows.mean()) / (n - 1))
            estimates = {
                "bias": (err.mean(), mean_error(err)),
                "rmse": (rmse, mean_error(err**2) / (2 * rmse)),
                "empirical_sd": (sd, mean_error((rows - rows.mean()) ** 2) / (2 * sd)),
            }
        else:
            metric = "fdr" if field == "fdp" else field
            estimates = {metric: (rows.mean(), mean_error(rows))}
            if field in {"reject", "coverage", "fwer"} or field.startswith("stop_look_"):
                assert np.isin(rows, [0.0, 1.0]).all()
                close(metrics[metric]["mc_interval_95"], wilson(rows))
            if field in {"power", "fdp", "min_overlap"}:
                assert np.logical_and(rows >= 0, rows <= 1).all()
            if field in {"width", "max_weight", "ess_control", "ess_treatment"}:
                assert (rows > 0).all()
            if field in {"max_weight", "min_overlap"}:
                close(metrics[metric]["quantiles_05_50_95"], np.percentile(rows, [5, 50, 95]))
        for metric, (value, error) in estimates.items():
            item = metrics[metric]
            assert item["denominator"] == n
            close((item["value"], item["mcse"]), (value, error))
            checked.add(metric)
    return checked


def verify_reduction(summary, reference, adjusted, mask):
    x, y = reference[mask], adjusted[mask]
    var_x, var_y = np.cov(np.column_stack([x, y]), rowvar=False).diagonal()
    ratio = var_y / var_x
    z = np.column_stack([(x - x.mean()) ** 2, (y - y.mean()) ** 2])
    gradient = np.array([ratio, -1]) / var_x
    error = np.sqrt(gradient @ np.cov(z, rowvar=False) @ gradient / len(x))
    assert summary["paired_replications"] == len(x)
    close((summary["value"], summary["mcse"]), (1 - ratio, error))


def verify_design_metrics(condition, columns):
    if condition["module"] == "sequential":
        looks = condition["looks_per_arm"]
        indicators = np.column_stack([columns[f"stop_look_{j + 1}"] for j in range(len(looks))])
        close(indicators.sum(axis=1), np.ones(len(indicators)))
        close(columns["stopping_n"], indicators @ (2 * np.asarray(looks)))
        assert (columns["stopping_n"][columns["reject"] == 0] == 2 * looks[-1]).all()
    if condition["module"] == "multiple":
        discoveries = columns["discoveries"]
        false = columns["fdp"] * np.maximum(discoveries, 1)
        close(discoveries, np.rint(discoveries))
        close(false, np.rint(false))
        false = np.rint(false)
        assert ((discoveries >= 0) & (discoveries <= condition["m"])).all()
        assert (
            (false >= 0)
            & (false <= np.minimum(discoveries, condition["m"] - condition["alternatives"]))
        ).all()
        close(columns["fwer"], np.rint(false) > 0)
        if condition["alternatives"]:
            close(columns["power"], (discoveries - false) / condition["alternatives"])
        else:
            assert "power" not in columns


def verify_targets(condition, targets, alpha):
    expected = {}
    module = condition["module"]
    if module == "sequential":
        maximum = 2 * condition["looks_per_arm"][-1]
        expected["maximum_n"] = maximum
        shift = condition["effect"] * np.sqrt(maximum) / 2
        expected["fixed_rejection"] = norm.sf(norm.isf(alpha / 2) - shift) + norm.cdf(
            -norm.isf(alpha / 2) - shift
        )
    if module == "reliability" and "known_normal_z" in condition["methods"]:
        n = condition["n"]
        treated = round(n * condition.get("allocation", 0.5))
        se = np.sqrt(1 / (n - treated) + condition.get("treatment_sd", 1) ** 2 / treated)
        shift = condition["effect"] / se
        expected["known_normal_z_rejection"] = norm.sf(norm.isf(alpha / 2) - shift) + norm.cdf(
            -norm.isf(alpha / 2) - shift
        )
    if module == "variance" and not (condition.get("curvature") or condition.get("slope_shift")):
        expected["ideal_variance_reduction"] = condition["rho"] ** 2
    if module == "multiple" and condition["rho"] == 0:
        expected["unadjusted_fwer"] = 1 - (1 - alpha) ** (
            condition["m"] - condition["alternatives"]
        )
    assert targets.keys() == expected.keys()
    for key, value in expected.items():
        close(targets[key], value)


def replicate_rows(condition, arrays, output, record):
    n = record["replications"]
    for index in (0, n // 2, n - 1):
        data, bootstrap = streams(output["seed"], output["stage_id"], condition["id"], index)
        observed, failures = comparison(
            condition,
            data,
            bootstrap,
            output["alpha"],
            output["environment"]["bootstrap_batch"],
        )
        for method in condition["methods"]:
            assert arrays[f"{method}__valid"][index] == (method in observed)
            assert record["evidence"]["failed_rows"][method].get(str(index)) == failures.get(method)
            for field, value in observed.get(method, {}).items():
                close(arrays[f"{method}__{field}"][index], value)


def paired_rows(condition, arrays):
    for left, right in combinations(condition["methods"], 2):
        mask = arrays[f"{left}__valid"] & arrays[f"{right}__valid"]
        if mask.sum() < 2:
            continue
        for field in (
            "estimate",
            "width",
            "reject",
            "coverage",
            "stopping_n",
            "fwer",
            "fdp",
            "power",
        ):
            left_key, right_key = f"{left}__{field}", f"{right}__{field}"
            if left_key not in arrays or right_key not in arrays:
                continue
            x, y = arrays[left_key][mask], arrays[right_key][mask]
            differences = [
                (
                    {"estimate": "bias", "fdp": "fdr"}.get(field, field),
                    (x - y).mean(),
                    mean_error(x - y),
                )
            ]
            if field == "estimate":
                sq_x, sq_y = (x - condition["effect"]) ** 2, (y - condition["effect"]) ** 2
                rmse_x, rmse_y = np.sqrt(sq_x.mean()), np.sqrt(sq_y.mean())
                if rmse_x > 0 and rmse_y > 0:
                    differences.append(
                        (
                            "rmse",
                            rmse_x - rmse_y,
                            mean_error(sq_x / (2 * rmse_x) - sq_y / (2 * rmse_y)),
                        )
                    )
            for metric, value, error in differences:
                yield {
                    "condition_id": condition["id"],
                    "condition": condition["name"],
                    "left": left,
                    "right": right,
                    "metric": metric,
                    "difference": value,
                    "mcse": error,
                    "paired_replications": int(mask.sum()),
                }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit():
    matrix = ROOT / "studies/matrix.toml"
    spec = tomllib.loads(matrix.read_text(encoding="utf-8"))
    preflight = read_json(ROOT / "studies/final-run.json")
    output = read_json(RESULTS / "final.json")
    evidence = RESULTS / "evidence"
    manifest = read_json(evidence / "manifest.json")
    assert output["stage"] == manifest["stage"] == "final"
    assert output["stage_id"] == manifest["stage_id"] == preflight["stage_id"] == 2
    assert output["seed"] == preflight["seed"] == spec["seed"]
    assert output["alpha"] == preflight["alpha"] == spec["alpha"]
    assert output["jobs"] == preflight["environment"]["workers"]
    assert (
        output["environment"]["bootstrap_batch"] <= preflight["environment"]["bootstrap_batch_cap"]
    )
    assert (
        int(output["environment"]["openblas_num_threads"])
        == preflight["environment"]["openblas_num_threads"]
    )
    assert all(
        version == preflight["environment"]["versions"][package]
        for package, version in manifest["versions"].items()
    )
    assert (
        output["matrix_sha256"]
        == manifest["matrix_sha256"]
        == preflight["matrix_sha256"]
        == digest(matrix)
    )
    assert (
        output["lock_sha256"]
        == manifest["lock_sha256"]
        == preflight["lock_sha256"]
        == digest(ROOT / "uv.lock")
    )
    for name, sha in manifest["sources"].items():
        file = ROOT / "src" / (name if name == "hypothesis_testing.py" else f"research/{name}")
        original = file.read_bytes()
        lf = original.replace(b"\r\n", b"\n")
        assert sha in {
            hashlib.sha256(data).hexdigest() for data in (original, lf, lf.replace(b"\n", b"\r\n"))
        }
    counts = Counter()
    failure_reasons = Counter()
    metric_rows, contrasts = [], []
    for entry, record in zip(spec["condition"], output["conditions"], strict=True):
        condition = {**spec["module"][entry["module"]], **entry}
        assert record["condition"] == condition
        verify_targets(condition, record["targets"], spec["alpha"])
        n = condition["final_replications"]
        assert record["replications"] == record["completed_replications"] == n
        counts["conditions"] += 1
        counts["primary" if n == 10000 else "stress"] += 1
        counts["replications"] += n
        counts["completed_replications"] += record["completed_replications"]
        file_info = record["evidence"]
        assert record == read_json(evidence / f"{entry['id']:02}.json")
        path = evidence / file_info["file"]
        assert path.stat().st_size == file_info["bytes"] and digest(path) == file_info["sha256"]
        counts["replication_evidence_bytes"] += path.stat().st_size
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        assert all(value.shape == (n,) for value in arrays.values())
        replicate_rows(condition, arrays, output, record)
        counts["same_seed_replications"] += 3
        all_valid = []
        assert set(record["methods"]) == set(condition["methods"])
        for method, analysis in record["methods"].items():
            valid = arrays[f"{method}__valid"]
            assert valid.dtype == np.dtype(bool)
            all_valid.append(valid)
            fail = file_info["failed_rows"][method]
            assert set(map(int, fail)) == set(np.flatnonzero(~valid))
            assert dict(Counter(fail.values())) == analysis["failures"]
            assert analysis["attempted"] == n
            assert analysis["completed"] == int(valid.sum())
            failure_reasons.update(fail.values())
            counts["method_evaluations"] += n
            counts["successful_method_evaluations"] += int(valid.sum())
            counts["failed_method_evaluations"] += len(fail)
            all_rows = {
                key.split("__", 1)[1]: rows
                for key, rows in arrays.items()
                if key.startswith(f"{method}__") and not key.endswith("__valid")
            }
            assert all(np.isnan(rows[~valid]).all() for rows in all_rows.values())
            rows = {field: vals[valid] for field, vals in all_rows.items()}
            assert all(np.isfinite(vals).all() for vals in rows.values())
            verify_design_metrics(condition, rows)
            metrics = analysis["metrics"]
            checked = verify_metrics(metrics, rows, condition["effect"])
            for metric in ("variance_reduction", "equivalent_sample_size_reduction"):
                if metric in metrics:
                    verify_reduction(
                        metrics[metric],
                        arrays["welch__estimate"],
                        arrays[f"{method}__estimate"],
                        arrays["welch__valid"] & valid,
                    )
                    checked.add(metric)
            assert checked == set(metrics)
            for name, item in metrics.items():
                limits = item.get("mc_interval_95", ["", ""])
                metric_rows.append(
                    {
                        "condition_id": condition["id"],
                        "module": condition["module"],
                        "condition": condition["name"],
                        "truth": condition["effect"],
                        "method": method,
                        "metric": name,
                        "value": item["value"],
                        "mcse": item["mcse"],
                        "mc_low": limits[0],
                        "mc_high": limits[1],
                        "denominator": item.get("denominator", item.get("paired_replications")),
                    }
                )
        assert record["all_methods_succeeded"] == int(np.all(all_valid, axis=0).sum())
        counts["all_methods_succeeded_replications"] += record["all_methods_succeeded"]
        contrasts.extend(paired_rows(condition, arrays))
    assert all(counts[key] == n for key, n in preflight["counts"].items())
    assert (
        counts["method_evaluations"]
        == counts["successful_method_evaluations"] + counts["failed_method_evaluations"]
    )
    error_log = evidence / "execution_errors.log"
    error_count = (
        len(re.findall(r"(?m)^Condition \d+$", error_log.read_text(encoding="utf-8")))
        if error_log.exists()
        else 0
    )
    write_csv(RESULTS / "metrics.csv", metric_rows)
    write_csv(RESULTS / "paired.csv", contrasts)
    report = {
        **counts,
        "metric_rows": len(metric_rows),
        "paired_contrasts": len(contrasts),
        "method_failure_reasons": dict(failure_reasons),
        "execution_failures": error_count,
        "matrix_sha256": output["matrix_sha256"],
        "seed": output["seed"],
        "stage_id": output["stage_id"],
        "final_json_sha256": digest(RESULTS / "final.json"),
    }
    (RESULTS / "audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit()
