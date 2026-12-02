"""Create publication-quality figures from the audited Monte Carlo summaries."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RESULTS = Path(__file__).resolve().parents[1] / "reports/research"
COLORS = ("#235784", "#AD5714", "#20746C", "#766397", "#59636E")
MARKERS = ("o", "s", "^", "D", "P")
LABELS = {
    "welch": "Welch",
    "known_normal_z": "Known-normal Z",
    "pooled_z": "Pooled Z",
    "percentile_bootstrap": "Percentile bootstrap",
    "fisher": "Fisher exact",
    "cuped": "CUPED",
    "interacted_ols": "Interacted OLS",
    "fixed": "Fixed horizon",
    "naive": "Naive",
    "bonferroni_looks": "Scheduled Bonferroni",
    "unadjusted": "Unadjusted",
    "bonferroni": "Bonferroni",
    "fdr_bh": "Benjamini–Hochberg",
    "outcome_regression": "Outcome regression",
    "ipw": "IPW",
    "aipw": "AIPW",
}


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#77808A",
            "axes.labelcolor": "#202A35",
            "xtick.color": "#202A35",
            "ytick.color": "#202A35",
            "grid.color": "#DEE5EB",
            "legend.frameon": False,
            "figure.dpi": 120,
            "pdf.fonttype": 42,
        }
    )


def axes(title, panels, *, width=10, height=3.8):
    fig, slots = plt.subplots(
        1, panels, figsize=(width, height), layout="constrained", squeeze=False
    )
    fig.suptitle(title, fontsize=13, fontweight="bold", color="#172D41")
    return fig, slots[0]


def select(data, module, predicate=lambda _: True):
    return [
        row for row in data if row["condition"]["module"] == module and predicate(row["condition"])
    ]


def metric(row, method, field):
    return row["methods"].get(method, {}).get("metrics", {}).get(field)


def point(ax, x, item, color, marker, scale=1, *, hollow=False):
    value = item["value"]
    low, high = item.get(
        "mc_interval_95", (value - 1.96 * (item["mcse"] or 0), value + 1.96 * (item["mcse"] or 0))
    )
    ax.errorbar(
        x,
        scale * value,
        yerr=[[max(0, scale * (value - low))], [max(0, scale * (high - value))]],
        fmt=marker,
        color=color,
        capsize=2.6,
        markersize=6.4 if hollow else 4.8,
        markerfacecolor="none" if hollow else color,
        elinewidth=1.1,
        zorder=3,
    )


def grouped(
    ax,
    records,
    labels,
    methods,
    field,
    ylabel,
    *,
    scale=1,
    limit=None,
    reference=None,
    style_start=0,
):
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * (0.6 / len(methods))
    for index, row in enumerate(records):
        for j, method in enumerate(methods):
            item = metric(row, method, field)
            if item is not None:
                point(
                    ax,
                    index + offsets[j],
                    item,
                    COLORS[style_start + j],
                    MARKERS[style_start + j],
                    scale,
                )
    if limit:
        bottom, top = ax.get_ylim()
        data_low, data_high = ax.dataLim.intervaly
        ax.set_ylim(
            min(bottom, data_low) if data_low < limit[0] else limit[0],
            max(top, data_high) if data_high > limit[1] else limit[1],
        )
    ax.set(xticks=range(len(records)), xticklabels=labels, ylabel=ylabel)
    ax.set_xlim(-0.55, len(records) - 0.45)
    ax.grid(axis="y", alpha=0.85)
    if reference is not None:
        ax.axhline(reference, color="#697681", ls="--", linewidth=0.9, zorder=1)


def legend(fig, methods, labels=None):
    entries = [
        Line2D(
            [],
            [],
            linestyle="",
            marker=MARKERS[j],
            markersize=5,
            color=COLORS[j],
            label=(labels or LABELS)[method],
        )
        for j, method in enumerate(methods)
    ]
    fig.legend(handles=entries, loc="outside lower center", ncols=min(5, len(methods)), fontsize=9)


def save(fig, name):
    folder = RESULTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=240, facecolor="white")
    fig.savefig(
        folder / f"{name}.pdf", metadata={"Creator": "StatLab / Matplotlib", "CreationDate": None}
    )
    plt.close(fig)


def reliability(data):
    methods = ("welch", "known_normal_z", "pooled_z", "fisher", "percentile_bootstrap")
    nulls = select(data, "reliability", lambda c: not c["effect"])
    names = {
        "normal-80-0": "Normal\n80",
        "normal-400-0": "Normal\n400",
        "unequal-normal-0": "Unequal\nnormal",
        "skewed-0": "Skewed",
        "heavy-tailed-0": "Heavy\ntails",
        "binary-100-0": "Binary\n100",
        "binary-600-0": "Binary\n600",
        "binary-1600-0": "Binary\n1,600",
    }
    # A fifth method needs its own mark because bootstrap coverage shares skewed cells.
    fig, panels = axes("Null rejection and confidence interval coverage", 2, width=13.5, height=4.2)
    grouped(
        panels[0],
        nulls,
        [names[r["condition"]["name"]] for r in nulls],
        methods[:-1],
        "reject",
        "Type I error (%)",
        scale=100,
        reference=5,
        limit=(0, 8),
    )
    grouped(
        panels[1],
        nulls,
        [names[r["condition"]["name"]] for r in nulls],
        methods,
        "coverage",
        "Coverage (%)",
        scale=100,
        reference=95,
        limit=(90, 100.5),
    )
    for ax in panels:
        ax.set_xlabel("Outcome design and total N where shown")
    legend(fig, methods)
    save(fig, "01_reliability_null")

    fig, (ax, binary) = axes(
        "Empirical power compared with analytical and sparse-count references", 2
    )
    normal = select(
        data, "reliability", lambda c: bool(c["effect"]) and c["distribution"] == "normal"
    )
    for j, method in enumerate(("welch", "known_normal_z")):
        for row in normal:
            power = row["targets"]["known_normal_z_rejection"]
            point(
                ax,
                power * 100,
                metric(row, method, "reject"),
                COLORS[j],
                MARKERS[j],
                100,
                hollow=bool(j),
            )
    ax.plot([0, 100], [0, 100], color="#697681", linestyle="--", linewidth=0.9)
    ax.set(
        xlabel="Analytical known-normal power (%)",
        ylabel="Empirical power (%)",
        xlim=(0, 102),
        ylim=(0, 102),
        title="Normal alternatives",
    )
    ax.grid(alpha=0.7)
    alternatives = select(
        data, "reliability", lambda c: bool(c["effect"]) and c["distribution"] == "binary"
    )
    labels = [
        f"N={row['condition']['n']:,}\nΔ={100 * row['condition']['effect']:g} pp"
        for row in alternatives
    ]
    grouped(
        binary,
        alternatives,
        labels,
        ("pooled_z", "fisher"),
        "reject",
        "Empirical power (%)",
        scale=100,
        limit=(0, 100),
        style_start=2,
    )
    binary.set_title("Binary alternatives")
    legend(fig, ("welch", "known_normal_z", "pooled_z", "fisher"))
    save(fig, "02_reliability_power")


def variance(data):
    ideal = sorted(
        select(
            data, "variance", lambda c: c["name"].startswith("ideal-") and c["name"] != "ideal-null"
        ),
        key=lambda row: row["condition"]["rho"],
    )
    fig, (ax,) = axes(
        "Variance reduction across pre-treatment correlations", 1, width=6.5, height=4.1
    )
    rho = np.linspace(0, 0.93, 200)
    ax.plot(rho, 100 * rho**2, "--", color="#697681", label="Ideal ρ²")
    for row in ideal:
        for j, method in enumerate(("cuped", "interacted_ols")):
            point(
                ax,
                row["condition"]["rho"],
                metric(row, method, "variance_reduction"),
                COLORS[j],
                MARKERS[j],
                100,
                hollow=bool(j),
            )
    ax.set(xlabel="Correlation parameter ρ", ylabel="Variance reduction (%)", xlim=(-0.04, 0.95))
    ax.grid(axis="y", alpha=0.8)
    ax.legend(loc="upper left", fontsize=9)
    legend(fig, ("cuped", "interacted_ols"))
    save(fig, "03_cuped_correlation")
    selected = {
        "ideal-0": "ρ = 0",
        "ideal-0.9": "ρ = 0.9",
        "skewed-larger": "Skewed",
        "heterogeneous-nonlinear": "Heterogeneous\nnonlinear",
    }
    rows = select(data, "variance", lambda c: c["name"] in selected)
    labels = [selected[r["condition"]["name"]] for r in rows]
    methods = ("welch", "cuped", "interacted_ols")
    fig, (rmse, power) = axes("Precision and power of covariate adjustment", 2, height=4.1)
    grouped(rmse, rows, labels, methods, "rmse", "RMSE (outcome units)")
    grouped(power, rows, labels, methods, "reject", "Power (%)", scale=100, limit=(0, 103))
    legend(fig, methods)
    save(fig, "04_adjustment_precision")


def monitoring(data):
    methods = ("fixed", "naive", "bonferroni_looks")
    rows = select(data, "sequential", lambda c: not c["effect"])
    fig, (ax,) = axes("False positives under repeated monitoring", 1, width=6.2, height=4)
    grouped(
        ax,
        rows,
        [f"{len(r['condition']['looks_per_arm'])} looks" for r in rows],
        methods,
        "reject",
        "Type I error (%)",
        scale=100,
        reference=5,
        limit=(0, 23),
    )
    legend(fig, methods)
    save(fig, "05_monitoring_false_positives")
    rows = select(data, "sequential", lambda c: bool(c["effect"]))
    labels = [f"{len(r['condition']['looks_per_arm'])} looks" for r in rows]
    fig, (power, stop) = axes("Power and stopping at a common budget of 400 observations", 2)
    grouped(power, rows, labels, methods, "reject", "Power (%)", scale=100, limit=(45, 100))
    grouped(
        stop, rows, labels, methods, "stopping_n", "Mean total sample at stopping", limit=(120, 420)
    )
    legend(fig, methods)
    save(fig, "06_monitoring_power_and_stopping")

    methods = ("unadjusted", "bonferroni", "fdr_bh")
    rows = select(data, "multiple")
    labels = [
        f"{'Mixed' if r['condition']['alternatives'] else 'Null'}\nρ={r['condition']['rho']:g}"
        for r in rows
    ]
    fig, panels = axes(
        "Error control and discovery power across hypothesis families", 3, width=12.5
    )
    for ax, field, ylabel in zip(
        panels, ("fwer", "fdr", "power"), ("FWER (%)", "FDR (%)", "Power (%)"), strict=True
    ):
        relevant = [
            (r, l)
            for r, l in zip(rows, labels, strict=True)
            if field != "power" or r["condition"]["alternatives"]
        ]
        grouped(
            ax,
            [r for r, _ in relevant],
            [l for _, l in relevant],
            methods,
            field,
            ylabel,
            scale=100,
            reference=5 if field != "power" else None,
            limit=(0, 92 if field == "power" else 72),
        )
    legend(fig, methods)
    save(fig, "07_multiple_testing")


def causal(data):
    labels = {
        "randomized": "Randomized\n600",
        "both-correct-2400": "Both\ncorrect",
        "propensity-only-2400": "Propensity\ncorrect",
        "outcome-only-2400": "Outcome\ncorrect",
        "both-misspecified-2400": "Both\nmisspecified",
        "limited-overlap": "Limited\noverlap 600",
    }
    rows = select(data, "causal", lambda c: c["name"] in labels)
    methods = ("naive", "outcome_regression", "ipw", "aipw")
    tick = [labels[r["condition"]["name"]] for r in rows]
    fig, (bias, rmse) = axes(
        "Causal estimation error under confounding and misspecification", 2, width=12.5, height=4.2
    )
    grouped(bias, rows, tick, methods, "bias", "Bias (outcome units)", reference=0)
    grouped(rmse, rows, tick, methods, "rmse", "RMSE (outcome units)")
    for ax in (bias, rmse):
        ax.set_xlabel("Population ATE = 0.5. Observational N = 2,400 except where shown.")
    legend(fig, methods)
    save(fig, "08_causal_error")

    fig, (coverage, overlap) = axes(
        "Causal interval coverage and inverse-weight instability", 2, width=12.1, height=4.3
    )
    grouped(
        coverage,
        rows,
        tick,
        methods,
        "coverage",
        "95% interval coverage (%)",
        scale=100,
        limit=(-2, 103),
        reference=95,
    )
    subset = select(data, "causal", lambda c: c["name"] in {"both-correct-600", "limited-overlap"})
    for index, row in enumerate(subset):
        stats = metric(row, "ipw", "max_weight")
        lo, median, hi = stats["quantiles_05_50_95"]
        overlap.errorbar(
            index,
            median,
            yerr=[[median - lo], [hi - median]],
            fmt="o",
            capsize=5,
            color=COLORS[2],
            linewidth=1.5,
        )
        c, t = (metric(row, "ipw", k)["value"] for k in ("ess_control", "ess_treatment"))
        overlap.annotate(
            f"Mean ESS\n{c:.0f} control / {t:.0f} treated",
            (index, median),
            xytext=(10, 5),
            textcoords="offset points",
            fontsize=9,
        )
    overlap.set(
        xlim=(-0.6, 1.8),
        xticks=[0, 1],
        xticklabels=["Standard\noverlap", "Limited\noverlap"],
        ylabel="Maximum weight per replication",
        yscale="log",
        title="Median and 5th–95th percentiles, N = 600",
    )
    overlap.grid(axis="y", alpha=0.8)
    legend(fig, methods)
    save(fig, "09_causal_coverage_overlap")


def main():
    style()
    data = json.loads((RESULTS / "final.json").read_text(encoding="utf-8"))["conditions"]
    audit = json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))
    if len(data) != audit["conditions"]:
        raise ValueError("Figure inputs disagree with the audited results")
    for plot in (reliability, variance, monitoring, causal):
        plot(data)


if __name__ == "__main__":
    main()
