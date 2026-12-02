# StatLab

**Statistical Reliability, Variance Reduction and Causal Inference in Online Experiments**

Manish Mahato · Third-year undergraduate, National Institute of Technology Warangal

StatLab uses simulations with known effects to study when online experiment estimates and decisions are reliable. The original landing-page experiment remains available as a case study in data quality and reproducible descriptive analysis.

## Research questions

1. How do sample size, treatment effect, allocation, and outcome distribution affect Type I error, power, and confidence interval coverage?
2. How much precision and power do CUPED and regression adjustment provide, and under which conditions?
3. How does repeated significance checking affect false positives, and how do scheduled monitoring and multiple-testing corrections control errors?
4. How accurately do crude, regression, weighting, and doubly robust estimators recover the population ATE under confounding, model misspecification, and limited overlap?

[Methodology](studies/README.md) · [Experiment matrix](studies/matrix.toml) · [Milestone 2 findings](reports/research/findings.md)

## Run locally

Use Python 3.13 and uv. Run these commands from the repository root.

```powershell
uv sync --locked
uv run --locked python -m pytest -q
$env:OPENBLAS_NUM_THREADS = "1"
uv run --locked python -m src.research.run smoke --output reports/runs/smoke.json
uv run --locked python -m src.research.run pilot --output reports/runs/pilot.json
```

Each run requires a fresh output path. Synthetic runs use no third-party data. Historical regression tests run when the corresponding CSVs are available. Use `uv sync --locked --extra notebooks` to install the notebook execution tools. The included pilot contains aggregate simulation metrics and run metadata.

## Landing-page case study

The [case-study report](reports/final_experiment_report.md) and [dataset documentation](data/README.md) describe the four cohort rules and the assignment and exposure inconsistencies. The benchmark matched cohort showed 12.0386% control conversion and 11.8808% treatment conversion. The observed difference was −0.1578 percentage points (95% Wald CI −0.3938 to +0.0781, two-sided pooled Z-test p = 0.1899). Assignment records are insufficient for a causal interpretation.

To reproduce the historical checks, obtain the two documented CSVs and verify their hashes before running the pipeline and tests.

```powershell
uv run --locked python -X utf8 -m src.run_pipeline
uv run --locked python -m pytest -q
```

The source CSVs and generated row-level artifacts are Git-ignored. The project's [MIT license](LICENSE) applies to the project code. Dataset redistribution rights remain unverified.

## Repository layout

| Path | Contents |
|---|---|
| `src/research/` | Estimators, data-generating processes, monitoring and Monte Carlo execution |
| `studies/` | Methodology and predefined experiment matrix |
| `src/`, `sql/`, `notebooks/` | Existing landing-page pipeline, SQL, and analysis notebooks |
| `reports/` | Historical case study, pilot summary, and audited final simulations with figures |
| `tests/` | Mathematical checks, case-study tests and SQL/Python reconciliation |
| `pyproject.toml`, `uv.lock` | Locked dependencies and optional notebook tools |

The completed study contains 355,000 independent experiments across 42 conditions. The [frozen execution record](studies/final-run.json), [audit](reports/research/audit.json), and [paired numerical comparisons](reports/research/paired.csv) are available for review. AI assistance was used for implementation, verification, and documentation.

Recalculate the tables and render the figures from the saved replication evidence with these commands.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
uv run --locked python -m scripts.audit_research
uv run --locked python -m scripts.plot_research
```
