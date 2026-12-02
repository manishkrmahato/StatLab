# StatLab methodology

The four research questions are listed in the [project README](../README.md). The [matrix](matrix.toml) is the executable specification. All simulated causal effects and pre-period covariates in this study are synthetic. The landing-page records contain no verified pre-period covariate suitable for CUPED.

## RQ1 · Reliability

The effect is treatment minus control. For independent continuous outcomes, the difference in sample means uses Welch inference, with standard error $\sqrt{s_0^2/n_0+s_1^2/n_1}$ and Welch–Satterthwaite degrees of freedom. The Gaussian reference uses the known variances. For known standard error $s$, two-sided power is $\Phi(|\delta|/s-z_{1-\alpha/2})+\Phi(-|\delta|/s-z_{1-\alpha/2})$. The positive MDE inverts this expression numerically. The original binary power/MDE code is retained for large-sample, equal-arm planning. Sparse-binomial power is evaluated by simulation. [Welch (1947)](https://academic.oup.com/biomet/article-abstract/34/1-2/28/210174)

Continuous outcomes use additive mean shifts with unit-variance base noise. The skewed noise is Exponential(1) minus 1 and the heavy-tailed noise is Student $t_3$ divided by $\sqrt{3}$. One Gaussian stratum also changes the treatment variance and allocation. In skewed strata, the percentile bootstrap independently resamples within the two arms and reports an interval from 399 draws. Its small-sample coverage is an empirical question.

For binary outcomes both arms are independent binomials with predefined denominators and probabilities. The estimand is the risk difference. Newcombe's hybrid interval combines Wilson limits for the two arms. Fisher's conditional exact test is the reference for sparse counts. The pooled two-proportion Z-test is included there as an approximation stress check. The interval and test use different constructions, so rejection and exclusion of zero can differ. [Newcombe (1998)](https://pubmed.ncbi.nlm.nih.gov/9595617/)

## RQ2 · Variance reduction

In the ideal design, $X$ is a pre-treatment standard normal covariate and $Y(a)=a\delta+\rho X+\sqrt{1-\rho^2}\epsilon$, with independent centered, unit-variance noise. CUPED uses $Y^*=Y-\hat\theta(X-\bar X)$. The coefficient is the pooled within-arm outcome–covariate cross-product divided by the pooled within-arm covariate sum of squares. A common-slope OLS fit with an arm indicator gives this same coefficient and the same treatment contrast. HC2 estimates uncertainty from the joint regression fit.

The interacted regression includes $A(X-\bar X)$ and uses HC2 plus $\hat\beta_{A X}^2s_X^2/n$ for the variation in the sampled covariate mean when targeting the superpopulation ATE. The added term uses independence of assignment and covariate and asymptotic orthogonality of the residual component and the sample covariate mean. The stress stratum adds a centered quadratic term in both arms and changes the treatment slope. Common-slope adjustment can lose precision with unequal allocation and heterogeneous slopes. These intervals are asymptotic. [Deng et al. (2013)](https://doi.org/10.1145/2433396.2433413) · [Lin (2013)](https://www.stat.berkeley.edu/~winston/agnostic.pdf)

For the ideal common-slope model with known optimal $\theta$, residual variance is $\operatorname{Var}(Y)(1-\rho^2)$ within an arm. The same ratio applies to the variance of the treatment contrast in this homoskedastic design. Empirical variance reduction is $1-\operatorname{Var}(\hat\tau_{adj})/\operatorname{Var}(\hat\tau_{raw})$ on paired replications. Under fixed allocation and variances scaling inversely with sample size, this is also the approximate equivalent fraction of sample size saved at the same precision. It concerns statistical efficiency.

## RQ3 · Repeated looks and multiple hypotheses

**Repeated looks.** Equal-size independent normal arms have known unit variance. At per-arm size $n_j$, $Z_j=(\bar Y_{1,j}-\bar Y_{0,j})/\sqrt{2/n_j}$. All procedures use the same cumulative data, two-sided hypotheses and maximum total sample size of 400. Fixed horizon uses the last look at $\alpha$. Naive monitoring stops at the first p-value at most $\alpha$. Equal Bonferroni allocation stops at the first at most $\alpha/K$, where $K$ is the scheduled number of looks. By the union bound and valid marginal p-values, false-rejection probability is at most $\alpha$ even though cumulative looks are dependent. This rule applies to scheduled looks and can be conservative. Runs with no rejection end at the last look. The reported stopping distribution includes those runs. [Johari et al., Always Valid Inference](https://doi.org/10.1287/opre.2021.2135)

**Multiple hypotheses.** The family contains 20 one-sided Gaussian tests and either zero or five shifted statistics. Equicorrelation 0.4 uses a common Gaussian factor and independent idiosyncratic terms. The Bonferroni threshold is $\alpha/m$. Benjamini–Hochberg rejects through the largest rank $i$ with $p_{(i)}\le i\alpha/m$. Bonferroni controls FWER with valid marginal p-values under arbitrary dependence. BH controls FDR under independence and the positive regression dependence condition applicable to these one-sided Gaussian statistics. FWER is $P(V>0)$, FDR is $E[V/\max(D,1)]$, $V$ counts false rejections, and $D$ counts all rejections. Power is the mean fraction of true alternatives rejected and is undefined under the global null. [Benjamini and Hochberg (1995)](https://rss.onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1995.tb02031.x) · [Benjamini and Yekutieli (2001)](https://www.math.tau.ac.il/~ybenja/MyPapers/benjamini_yekutieli_ANNSTAT2001.pdf)

## RQ4 · Causal inference

The target is $\operatorname{ATE}=E[Y(1)-Y(0)]$ over the population covariate distribution. The ATT instead averages that contrast among the treated. The DGP draws $X$ uniformly on $[-\sqrt{3},\sqrt{3}]$ and sets $Q=X^2-1$. Treatment is Bernoulli with probability $\operatorname{expit}(s(0.8X+0.9Q))$, where $s$ is 0, 1, or 2.5. The potential outcome is $Y(a)=1+X+Q+a(\tau+0.5X)+\epsilon$, with independent standard normal noise. Thus the population ATE is $\tau$, while the ATT can differ under confounding. Consistency, conditional exchangeability given the measured $X$, and positivity hold by construction. Overlap weakens as $s$ increases.

With $e=P(A=1\mid X)$ and $m_a=E[Y\mid A=a,X]$, outcome regression averages $\hat m_1-\hat m_0$ across all sampled covariates. Horvitz–Thompson IPW averages $AY/\hat e-(1-A)Y/(1-\hat e)$. AIPW averages

$$
\hat m_1-\hat m_0+\frac{A(Y-\hat m_1)}{\hat e}-\frac{(1-A)(Y-\hat m_0)}{1-\hat e}.
$$

The randomized comparison uses known $e=0.5$. Other conditions fit logistic regression and separate arm OLS regressions. Misspecified models omit $Q$. The outcome models allow the slopes to vary by arm. The nuisance fits are low-dimensional parametric models fitted on the same sample. The stacked sandwich uses each score's empirical influence plus its nuisance gradients times the logistic and OLS influence terms. The standard error is the sample SD of the resulting influence values divided by $\sqrt n$. This accounts for nuisance fitting under regularity, including convergence to pseudo-true nuisance parameters. When both models are wrong, coverage is still evaluated against the true ATE and can deteriorate from bias. The parametric fits support a same-sample sandwich analysis. [Bang and Robins (2005)](https://doi.org/10.1111/j.1541-0420.2005.00377.x) · [Hernán and Robins, Causal Inference: What If](https://miguelhernan.org/whatifbook)

AIPW can be consistent if either nuisance model is correct under identification and regularity. Poor overlap can produce unstable weights and poor Wald intervals even then. Unmeasured confounding falls outside this result. No clipping is applied. Numerical boundary or singular-fit failures are counted and reported, with causal methods summarized on successful shared fits. Weight diagnostics include arm-specific effective sample size $(\sum w)^2/\sum w^2$, maximum observed weight, and fitted overlap.

## Monte Carlo design and interpretation

Every replication draws a new experiment or hypothesis family. Competing methods share the same simulated data, and the bootstrap uses its own stream. NumPy PCG64 seeds derive from the matrix seed, stage ID, condition ID and replication index. Smoke uses 2 runs per condition. The development pilot uses 400. The final allocation uses 10,000 replications in primary conditions and 5,000 in secondary stress conditions.

Report empirical rejection (Type I error under the null, power under an alternative), bias, RMSE, empirical SD, coverage, and interval width when defined. RQ3 reports stopping and family metrics as defined above. Summaries use successful replications and report denominators and numerical failure reasons. Monte Carlo standard errors for means use the sample SD divided by the square root of the completed replications. For a Bernoulli event this approaches $\sqrt{\hat p(1-\hat p)/R}$. Wilson intervals for Bernoulli Monte Carlo probabilities show uncertainty even when no event was observed. RMSE, empirical SD and paired variance reductions use delta-method MCSEs where defined. The heavy-tailed $t_3$ stratum has an infinite fourth moment for individual outcomes, so interpret the finite-run MCSEs for squared-error metrics cautiously.

The final budget gives probability MCSEs near 0.22 percentage points at $p=0.05$ and 0.50 points at $p=0.5$ for $R=10{,}000$. For $R=5{,}000$, these are about 0.31 and 0.71 points respectively. The pilot's worst-case probability MCSE is about 2.5 points. The final evaluation will compare estimates against nominal or exact analytical targets where available and report uncertainty and failures without tuning on final draws.

The CUPED and Bang–Robins DOI redirects were unavailable in the browser used for review. The papers were checked through [the CUPED author copy](https://ai.stanford.edu/~ronnyk/2013-02CUPEDImprovingSensitivityOfControlledExperiments.pdf) and [the institutional Bang–Robins copy](https://www.math.mcgill.ca/dstephens/PSMMA/Articles/bang_robins_2005.pdf).

## Milestone 1 pilot

The [pilot output](../reports/pilot.json) contains 400 replications for each of the 42 conditions, with zero recorded numerical failures across 47,200 method evaluations. Selected checks below report Monte Carlo standard errors (MCSEs). These values describe the pilot's random draws.

| Check | Pilot result |
|---|---|
| Normal, total N = 400, effect 0.35 | Known-variance Z rejection 94.75% (MCSE 1.12 pp) versus analytical power 93.82%. |
| Rare binary null, total N = 100, baseline 2% | Fisher rejected in 0 of 400 runs (95% Monte Carlo Wilson upper limit 0.95%). The pooled Z-test rejected in 2.25% (MCSE 0.74 pp). |
| Ideal CUPED, total N = 200 | At correlations 0 and 0.9, estimated variance reduction was 0.04% and 79.69%, respectively (MCSEs 0.60 and 1.75 pp). |
| Four looks, null, maximum total N = 400 | Fixed horizon 3.75%, naive 12.50%, and scheduled Bonferroni 4.00% rejection (MCSEs 0.95, 1.66, and 0.98 pp). |
| Independent family with five alternatives | BH FDR 3.59% (MCSE 0.53 pp) and FWER 13.00% (MCSE 1.68 pp). Bonferroni FWER 2.75% (MCSE 0.82 pp). |
| Confounded ATE 0.5, N = 2,400 | AIPW bias +0.0014 with the correct propensity, +0.0030 with the correct outcome model, and +0.7171 with both misspecified (MCSEs 0.0032, 0.0025, and 0.0031). |
| Limited overlap, N = 600 | IPW coverage 42.75% (MCSE 2.48 pp). The average maximum weight was 88.6 and mean effective sample sizes were 125.5 control and 100.5 treatment. |

The pilot CUPED variance reduction at correlation 0.5 was 37.75% (MCSE 3.07 pp), compared with the ideal 25%. The N = 80 normal null produced 8.25% Welch rejection (MCSE 1.38 pp). A post-pilot diagnostic used a new seed namespace (stage ID 11) and 2,000 replications each for these two conditions. CUPED variance reduction was 24.73% (MCSE 1.69 pp), and Welch rejection was 5.85% (MCSE 0.52 pp). The final matrix retains both original conditions.

The locked pilot took 51.64 seconds, used 137.1 MiB peak process resident memory and wrote 179,959 bytes. At launch, 3.91 GiB of 15.72 GiB RAM was available. Replications ran serially with one OpenBLAS thread and bootstrap batches of 32. The runner keeps one condition's result rows in memory at a time. A same-seed replay reproduced all reported method summaries exactly.

| Study component | Conditions at 10,000 | Conditions at 5,000 |
|---|---:|---:|
| RQ1 reliability | 8 | 8 |
| RQ2 variance reduction | 6 | 2 |
| RQ3 sequential monitoring | 2 | 2 |
| RQ3 multiple testing | 4 | 0 |
| RQ4 causal inference | 9 | 1 |
| Total | 29 | 13 |

Scaling the recorded time for each condition by its final-to-pilot replication ratio projects about 19.2 minutes for 355,000 replications on this machine. Load and fit cost can change the wall time. The final JSON uses the same aggregate schema, so its expected size is about 0.2 MB. Peak memory for the full allocation is unmeasured.

## Final execution preflight

The [frozen execution record](final-run.json) captures the approved matrix hash, dependency lock hash, method configurations, environment, and expected counts. Final streams use stage 2 and zero-based replication indices. The pilot and smoke stages use different seed namespaces. Condition-level parallel execution preserves each method's paired inputs and does not alter the matrix.

The preflight suite checked CUPED and interacted OLS against independent Statsmodels fits, cumulative looks against a direct Gaussian calculation, and multiplicity against SciPy BH and direct Bonferroni thresholds. The causal check fitted nuisance models independently with Statsmodels, differentiated the full stack of estimating equations numerically, and compared the resulting sandwich with the implemented covariance in all four specification combinations. It includes nuisance estimation in both the bread and the propagated score. The sandwich's asymptotic justification under one correct regular parametric working model is distinct from finite-sample confidence interval coverage, especially under weak overlap. [Shook-Sa et al. (2025)](https://academic.oup.com/biometrics/article/81/2/ujaf054/8124911)

The multiplicity design uses one-sided p-values from positively equicorrelated Gaussian statistics. Conditional means of the other statistics increase with a null statistic, with a conditional covariance independent of its value. This gives positive regression dependence on the true-null subset for this setting. A generic positive pairwise correlation claim is insufficient for the BH guarantee. [Benjamini and Yekutieli (2001)](https://doi.org/10.1214/aos/1013699998)

Each committed condition checkpoint contains an aggregate JSON record and compressed arrays indexed by replication. The evidence includes method-valid flags and failure reasons. A single coordinator can restart an interrupted run from the same output paths. It validates existing condition checksums and replays unfinished work at the same seed coordinates. The recorded wall time is for the full session when it finishes without a restart. Memory sampling sums resident sets across the coordinator and workers and can count shared pages more than once.
