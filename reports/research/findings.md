# StatLab Milestone 2 findings

The frozen study completed 355,000 independent simulated experiments across 42 conditions and evaluated methods 1,030,000 times on those inputs. All scheduled evaluations succeeded. Stage 2 used seed 20261202. The audit reconciled denominators and checksums, regenerated 126 original rows, and recalculated all 822 metrics and 542 paired contrasts from the saved arrays. [Execution record](../../studies/final-run.json) · [Audit](audit.json)

Uncertainty values below are Monte Carlo standard errors (MCSEs). They quantify precision over simulated experiments. They are expressed in percentage points for rates and in outcome units for causal estimates. Binary-event rows in the numerical tables also carry 95% Wilson Monte Carlo intervals. Paired contrasts use the same successful replication indices for both methods. Figure bars represent 95% Wilson Monte Carlo intervals for binary rates and 1.96 times MCSE for other estimates. The weight bars in Figure 9 show the 5th and 95th percentiles across replications. [Numerical metrics](metrics.csv) · [Paired contrasts](paired.csv)

## RQ1 · Reliability

For a balanced normal alternative of 0.35 outcome units, known-normal Z power rose from 34.80% (MCSE 0.48 pp) at total (N=80) to 93.60% (0.24 pp) at (N=400), versus 34.67% and 93.82% analytically. Welch RMSE fell from 0.2242 to 0.1001. In the normal nulls, Welch rejection ranged from 4.70% to 4.83%.

At binary (N=100) and a 2% baseline, the pooled Z-test rejected 1.52% (MCSE 0.17 pp) of nulls and Fisher rejected 0.36% (0.08 pp). Both were conservative in this design. Fisher's conditional test gives a valid sparse-count reference, with a discreteness cost. At a 5-point alternative, pooled Z and Fisher power were 23.72% and 15.72%, a paired difference of 8.00 pp (MCSE 0.38 pp). The shared Newcombe interval covered 99.64% of sparse nulls and 95.12% at (N=1{,}600) and a 12% baseline. The test and interval use different constructions.

The percentile bootstrap undercovered in the skewed alternative: 92.12% against Welch's 93.98%, a paired gap of 1.86 pp (MCSE 0.21 pp). Both methods had the same point estimate. Welch was also below 95% in that condition. [Null calibration](figures/01_reliability_null.pdf) · [Power](figures/02_reliability_power.pdf)

## RQ2 · Variance reduction

In ideal Gaussian designs, CUPED variance reduction was −0.31%, 8.99%, 24.29%, 48.31%, and 80.88% at correlations 0, 0.3, 0.5, 0.7, and 0.9 respectively. The slight precision cost at zero correlation is consistent with estimating a coefficient of little value. At correlation 0.9, variance reduction was 80.88% (MCSE 0.35 pp), against the ideal 81%. Power rose from 41.23% unadjusted to 98.11% with CUPED, a paired gain of 56.88 pp (MCSE 0.50 pp). RMSE fell from 0.1412 to 0.0618, and CUPED coverage was 94.88% (0.22 pp). The equivalent sample-size reduction at correlation 0.9 is approximately 81% under inverse-sample-size variance scaling and fixed allocation.

With heterogeneous slopes, an imbalanced allocation, and a nonlinear outcome, interacted OLS reduced RMSE by 0.00739 relative to CUPED (paired MCSE 0.00089). Its bias was −0.01352 (MCSE 0.00229) and coverage was 93.82% (0.34 pp). CUPED bias was −0.00205 (0.00240) and coverage 93.92% (0.34 pp). The nonlinear design lies outside the ideal ρ² calculation. [Correlation](figures/03_cuped_correlation.pdf) · [Precision and power](figures/04_adjustment_precision.pdf)

## RQ3 · Sequential and multiple testing

| Scheduled looks | Fixed horizon Type I error | Naive Type I error | Scheduled Bonferroni Type I error |
|---|---:|---:|---:|
| 4 | 4.98% | 11.72% | 3.23% |
| 10 | 5.00% | 19.34% | 2.74% |

At ten looks, naive monitoring increased Type I error by 14.34 pp versus the fixed horizon (paired MCSE 0.50 pp, 3.87 times the fixed-horizon rate). Its 95% Wilson Monte Carlo interval was 18.27% to 20.46%. The scheduled correction's 95% interval was 2.32% to 3.23%. At the 0.3 alternative and the same 400-observation budget, scheduled Bonferroni used 290.4 observations on average (MCSE 1.65) with 64.96% power, versus 400 observations and 84.70% power at the fixed horizon. The paired power cost was 19.74 pp (MCSE 0.58 pp). The guarantee concerns scheduled looks.

Under the independent global null with 20 tests, unadjusted FWER was 64.05%, against 64.15% analytically. Bonferroni and BH gave 4.82% and 4.96%. In the independent family with five alternatives, BH delivered 53.04% power, 3.66% FDR, and 13.30% FWER. Bonferroni gave 37.46%, 1.54%, and 3.58%. The paired BH power gain was 15.58 pp (MCSE 0.19 pp). At Gaussian equicorrelation 0.4, mixed-family BH FDR was 3.23% (0.10 pp). The procedures target different errors. [Null monitoring](figures/05_monitoring_false_positives.pdf) · [Power and stopping](figures/06_monitoring_power_and_stopping.pdf) · [Multiple testing](figures/07_multiple_testing.pdf)

## RQ4 · Causal inference

| Confounded (N=2{,}400), true ATE 0.5 | AIPW bias (MCSE) | AIPW RMSE | AIPW coverage |
|---|---:|---:|---:|
| Both nuisance models correct | +0.00061 (0.00051) | 0.05064 | 94.79% |
| Propensity only correct | +0.00189 (0.00064) | 0.06394 | 94.86% |
| Outcome only correct | +0.00097 (0.00048) | 0.04816 | 94.77% |
| Both misspecified | +0.71450 (0.00061) | 0.71714 | 0 of 10,000 |

Under both correct models at (N=2{,}400), the crude mean difference had bias +1.34782 and RMSE 1.34985. AIPW reduced RMSE by 1.29921 (paired MCSE 0.00081). With only the propensity correct, outcome regression had +0.65827 bias. With only the outcome model correct, IPW had +0.65235 bias. AIPW's near-zero bias under either correct nuisance model is consistent with double robustness under the design's identification assumptions. Under both misspecified models, the 95% Wilson upper limit on AIPW coverage was 0.0384%.

With weak overlap at (N=600), mean arm ESS fell from 183.8 control and 237.6 treated in the standard-overlap case to 123.2 and 99.1. The median of the per-replication maximum weight was 32.0, and its 95th percentile was 321.7. IPW coverage fell to 46.84% (95% Wilson Monte Carlo interval 45.46% to 48.23%). AIPW coverage was 94.44%, but its RMSE rose from 0.1025 to 0.4138. These cases show why point-estimator consistency and interval performance need separate checks. [Causal error](figures/08_causal_error.pdf) · [Coverage and overlap](figures/09_causal_coverage_overlap.pdf)

## Scope and evidence

The results apply to the specified sample sizes, effects, allocation rules, distributions, and working models. The heavy-tailed (t_3) design has an infinite fourth moment, which limits conventional uncertainty approximations for squared-error summaries. The sequential results concern balanced normal outcomes with known variance. The causal design observes its confounder and assumes identification. It supplies no evidence of protection from unmeasured confounding or of effects on real customers.

The historical landing-page study reproduced its visitor counts and conversion benchmarks independently of the simulation evidence. Its assignment and exposure conflicts limit causal interpretation. The case study supplies no verified pre-treatment covariate. [Historical case study](../final_experiment_report.md)
