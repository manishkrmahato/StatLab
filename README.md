# StatLab

**Statistical Reliability, Variance Reduction and Causal Inference in Online Experiments**

Manish Mahato · Department of Computer Science and Engineering, National Institute of Technology Warangal

StatLab uses simulations with known effects to study when online experiment estimates and decisions are reliable. A separate historical landing-page case study examines how assignment and exposure conflicts affect interpretation.

[Research report (PDF)](reports/manuscript/statlab.pdf) · [LaTeX source](reports/manuscript/statlab.tex) · [Numerical results](reports/research/metrics.csv) · [Independent audit](reports/research/audit.json)

## Research questions and methods

| Question | Methods |
|---|---|
| How do sample size, allocation, and outcome distributions affect reliability? | Welch inference, known-normal power, percentile bootstrap, pooled Z, Fisher exact, and Newcombe intervals. |
| When does pre-treatment adjustment improve precision and power? | Unadjusted arm means, CUPED, and interacted OLS. |
| How do repeated looks and simultaneous testing change errors and power? | Fixed-horizon and naive monitoring, scheduled Bonferroni, and Bonferroni and Benjamini–Hochberg for test families. |
| Which estimators recover the population ATE under confounding or weak overlap? | Crude means, outcome regression, Horvitz–Thompson IPW, and AIPW with stacked sandwich uncertainty. |

The frozen matrix contains **42 conditions, 355,000 independent replications, and 1,030,000 method evaluations**. Methods share inputs within each replication. The final seed namespace is separate from the pilot, and paired contrasts use shared replication indices. Compressed replication outputs, Monte Carlo standard errors, and confidence interval coverage counts are retained for verification. [Matrix](studies/matrix.toml) · [Methodology](studies/README.md) · [Paired contrasts](reports/research/paired.csv)

## Selected findings

- With a normal effect of 0.35 at total N = 400, known-normal power was **93.60%**, versus **93.82%** analytically. In the skewed alternative, percentile-bootstrap coverage was **92.12%**, versus **93.98%** for Welch.
- At correlation 0.9, CUPED reduced estimated treatment-effect variance by **80.88%**, close to the ideal **81%**. The zero-correlation condition showed a small precision loss.
- At ten scheduled looks, null rejection was **5.00%** at the fixed horizon, **19.34%** with naive monitoring, and **2.74%** with scheduled Bonferroni. The scheduled correction traded power for error control.
- At confounded N = 2,400, AIPW bias was **+0.00189** with only propensity correct, **+0.00097** with only the outcome model correct, and **+0.71450** with both misspecified. Under limited overlap, AIPW gave higher interval coverage than IPW, while AIPW RMSE rose relative to standard overlap.

![CUPED and interacted OLS variance reduction increase with pre-treatment correlation, close to the ideal squared-correlation curve](reports/research/figures/03_cuped_correlation.png)

![Naive repeated monitoring rejects true nulls more often than fixed-horizon or scheduled Bonferroni testing](reports/research/figures/05_monitoring_false_positives.png)

The results concern the specified designs. The monitoring rule applies to scheduled looks. The BH analysis uses independent or one-sided Gaussian tests with established positive regression dependence. Causal effects depend on identification, including measurement of the confounder and adequate treatment overlap. [Full findings and figures](reports/research/findings.md)

## Reproduce and test

Use Python 3.13 and uv. The audit rebuilds numerical tables from saved synthetic evidence. The plot command rebuilds the research figures. Neither reads the historical dataset.

```powershell
uv sync --locked
$env:OPENBLAS_NUM_THREADS = "1"
uv run --locked python -m pytest -q
uv run --locked python -m scripts.audit_research
uv run --locked python -m scripts.plot_research
```

Install Tectonic to compile the report from the repository root. The first TeX build may need access to its support bundle.

```powershell
tectonic --outdir reports/manuscript reports/manuscript/statlab.tex
```

The historical case study covers **294,478 raw records and 290,584 unique visitors**. The observed treatment-minus-control conversion difference was **−0.1578 percentage points** (95% Wald CI **−0.3938 to +0.0781**, pooled Z p = **0.1899**). Conflicting assignment and exposure records prevent a reliable causal rollout conclusion. With the documented, hash-verified CSVs present, run `uv run --locked python -X utf8 -m src.run_pipeline`. Tests that require those files skip when they are absent. [Case-study report](reports/final_experiment_report.md) · [Dataset provenance](data/README.md)

## Repository and rights

`src/`, `sql/`, and `notebooks/` contain the estimators and historical pipeline. `tests/` and `scripts/` provide verification and artifact generation. `studies/` holds the frozen specification, and `reports/` holds the evidence, figures, and manuscript.

The [MIT license](LICENSE) applies to the software. The repository specifies no separate reuse license for the research text and figures. Third-party CSV redistribution rights remain unverified. OpenAI Codex assisted with implementation, testing, artifact verification, and drafting.
