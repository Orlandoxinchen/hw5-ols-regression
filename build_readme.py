"""Build README.md (the full homework write-up, rendered on GitHub) from computed results.
Part 1 numbers are recomputed here; Part 2 numbers come from results.json written by hw5_regression.py."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
r = json.loads((ROOT / "results.json").read_text())

# ---------------- Part 1 ----------------
P = {}
n1 = n2 = 60; x1, x2 = 42, 48; s1, s2 = 10, 12
P["1_sp"] = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
P["1_se"] = P["1_sp"] * np.sqrt(1 / n1 + 1 / n2)
P["1_t"] = (x2 - x1) / P["1_se"]
P["1_crit"] = stats.t.ppf(0.95, 118)
P["1_p"] = stats.t.sf(P["1_t"], 118)

n1, n2 = 25, 35; x1, x2 = 2.1, 5.2; s1, s2 = 0.8, 2.4
a, b = s1**2 / n1, s2**2 / n2
P["2_a"], P["2_b"] = a, b
P["2_se"] = np.sqrt(a + b)
P["2_t"] = (x1 - x2) / P["2_se"]
P["2_df"] = (a + b) ** 2 / (a**2 / (n1 - 1) + b**2 / (n2 - 1))
P["2_num"] = (a + b) ** 2
P["2_den1"], P["2_den2"] = a**2 / (n1 - 1), b**2 / (n2 - 1)
P["2_p"] = 2 * stats.t.sf(abs(P["2_t"]), P["2_df"])
P["2_crit"] = stats.t.ppf(0.975, P["2_df"])
ci = (x1 - x2) + np.array([-1, 1]) * P["2_crit"] * P["2_se"]
P["2_cilo"], P["2_cihi"] = -ci[1], -ci[0]

pp = (160 + 200) / 4000
P["3_p"] = pp
P["3_se"] = np.sqrt(pp * (1 - pp) * (1 / 2000 + 1 / 2000))
P["3_z"] = (0.10 - 0.08) / P["3_se"]
P["3_pv"] = stats.norm.sf(P["3_z"])

X = np.array([2, 4, 6, 8, 10.]); Y = np.array([65, 75, 82, 90, 95.])
xb, yb = X.mean(), Y.mean()
sxy = ((X - xb) * (Y - yb)).sum(); sxx = ((X - xb) ** 2).sum()
b1 = sxy / sxx; b0 = yb - b1 * xb
yhat6 = b0 + b1 * 6
rows4 = "\n".join(
    f"| {i+1} | {x:g} | {y:g} | {x-xb:g} | {y-yb:.1f} | {(x-xb)*(y-yb):.1f} | {(x-xb)**2:g} |"
    for i, (x, y) in enumerate(zip(X, Y)))

f = lambda v, nd=3: f"{v:.{nd}f}"
m, e = f"{r['p_b1']:.1e}".split("e")
pb1 = f"{m}\\times 10^{{{int(e)}}}"
m2, e2 = f"{P['2_p']:.1e}".split("e")
p2 = f"{m2}\\times 10^{{{int(e2)}}}"

md = f"""# Homework 5 — Two-Sample Tests, Proportions, and Simple Linear Regression

**Xinchen Leng**

> The complete homework is shown on this page. The same write-up as a PDF: [`report.pdf`](report.pdf) ·
> Part 2 code with all output: [`hw5_regression.ipynb`](hw5_regression.ipynb) (script version:
> [`hw5_regression.py`](hw5_regression.py)).

**Contents:** [Part 1. Analytical problems](#part-1-analytical-problems) ·
[1. Pooled t-test](#1-two-sample-t-test-pooled) · [2. Welch's t-test](#2-welchs-t-test-unequal-variances) ·
[3. Two proportions](#3-comparing-two-proportions) · [4. OLS by hand](#4-ols-estimation-by-hand) ·
[Part 2. Coding problem](#part-2-coding-problem-california-test-scores)

---

## Part 1. Analytical Problems

### 1. Two-Sample t-Test (Pooled)

Design A: $n_1=60,\\ \\bar x_1=42,\\ s_1=10$. Design B: $n_2=60,\\ \\bar x_2=48,\\ s_2=12$.

**a)** Rule of thumb: pooling is reasonable when the larger standard deviation is less than twice the
smaller (variance ratio below about 4). Here $s_2/s_1 = 12/10 = 1.20 < 2$ (variance ratio $1.44$), with equal
sample sizes, so the equal-variance assumption is reasonable.

**b)** $H_0:\\ \\mu_B - \\mu_A \\le 0$ (equivalently $\\mu_B=\\mu_A$) versus $H_1:\\ \\mu_B - \\mu_A > 0$.

**c)**

$$s_p=\\sqrt{{\\frac{{(n_1-1)s_1^2+(n_2-1)s_2^2}}{{n_1+n_2-2}}}}=\\sqrt{{\\frac{{59(100)+59(144)}}{{118}}}}=\\sqrt{{122}}={f(P['1_sp'])}\\ \\text{{minutes}}$$

**d)**

$$SE=s_p\\sqrt{{\\tfrac{{1}}{{n_1}}+\\tfrac{{1}}{{n_2}}}}={f(P['1_se'])},\\qquad t=\\frac{{\\bar x_2-\\bar x_1}}{{SE}}=\\frac{{48-42}}{{{f(P['1_se'])}}}={f(P['1_t'])},\\qquad df=118$$

**e)** One-sided critical value $t_{{0.05,118}}={f(P['1_crit'])}$. Since $t={f(P['1_t'])}>{f(P['1_crit'])}$
(one-sided $p={f(P['1_p'],4)}$), **reject $H_0$** at $\\alpha=0.05$.

**f)** Users of Design B watched on average 6 more minutes than users of Design A. A difference this
large would be very unlikely ($p\\approx{f(P['1_p'])}$) if the two designs produced the same mean engagement. The data
support the claim that Design B increases engagement. If users were randomly assigned to designs, the
difference can be attributed to the design itself.

### 2. Welch's t-Test (Unequal Variances)

High income: $n_1=25,\\ \\bar x_1=2.1\\%,\\ s_1=0.8\\%$. Low income: $n_2=35,\\ \\bar x_2=5.2\\%,\\ s_2=2.4\\%$.

**a)** $s_2^2/s_1^2 = 5.76/0.64 = 9.0$. The larger standard deviation is three times the smaller (variance
ratio far above 4), and the sample sizes differ, so equal variances are not plausible. Use **Welch's t-test**,
which does not pool the variances.

**b)** $H_0:\\ \\mu_1=\\mu_2$ versus $H_1:\\ \\mu_1\\ne\\mu_2$.

**c)**

$$\\frac{{s_1^2}}{{n_1}}=\\frac{{0.64}}{{25}}={f(P['2_a'],4)},\\qquad \\frac{{s_2^2}}{{n_2}}=\\frac{{5.76}}{{35}}={f(P['2_b'],5)}$$

$$SE=\\sqrt{{{f(P['2_a'],4)}+{f(P['2_b'],5)}}}={f(P['2_se'],4)},\\qquad t=\\frac{{2.1-5.2}}{{{f(P['2_se'],4)}}}={f(P['2_t'])}$$

**d)** Welch–Satterthwaite degrees of freedom:

$$df=\\frac{{\\left(\\frac{{s_1^2}}{{n_1}}+\\frac{{s_2^2}}{{n_2}}\\right)^2}}{{\\frac{{(s_1^2/n_1)^2}}{{n_1-1}}+\\frac{{(s_2^2/n_2)^2}}{{n_2-1}}}}=\\frac{{{f(P['2_num'],6)}}}{{{f(P['2_den1'],7)}+{f(P['2_den2'],7)}}}={f(P['2_df'],1)}$$

**e)** Two-sided $p = 2P(T_{{{f(P['2_df'],1)}}}>{f(abs(P['2_t']))})\\approx {p2}$ (critical value
$t_{{0.025,{f(P['2_df'],1)}}}={f(P['2_crit'])}$). Since $p<0.05$, **reject $H_0$**.

**f)** Low-income countries grew significantly faster, by about 3.1 percentage points per year on average
(95% CI: {f(P['2_cilo'],1)} to {f(P['2_cihi'],1)} points). This is consistent with convergence, in which poorer economies grow
faster as they catch up. Their growth is also much more volatile ($s=2.4\\%$ vs. $0.8\\%$). The test compares
averages only and does not explain why the means differ.

### 3. Comparing Two Proportions

Version A: $n_1=2000$, 160 conversions, $\\hat p_1=0.08$. Version B: $n_2=2000$, 200 conversions, $\\hat p_2=0.10$.

**a)** $H_0:\\ p_B-p_A\\le 0$ (equivalently $p_B=p_A$) versus $H_1:\\ p_B-p_A>0$.

**b)** $\\hat p=\\dfrac{{160+200}}{{2000+2000}}={f(P['3_p'],2)}$

**c)** $SE=\\sqrt{{\\hat p(1-\\hat p)\\left(\\tfrac{{1}}{{n_1}}+\\tfrac{{1}}{{n_2}}\\right)}}=\\sqrt{{0.09(0.91)(0.001)}}={f(P['3_se'],5)}$

**d)** $z=\\dfrac{{0.10-0.08}}{{{f(P['3_se'],5)}}}={f(P['3_z'],2)}$

**e)** One-tailed $p$-value $=P(Z>{f(P['3_z'],2)})={f(P['3_pv'],4)}$.

**f)** Since $p={f(P['3_pv'],4)}<0.05$ ($z={f(P['3_z'],2)}>1.645$), **reject $H_0$**: Version B converts at a
significantly higher rate, 10% vs. 8%, a 2-point or 25% relative lift. **Recommendation:** roll out Version B.
Check that the gain covers any implementation cost, and keep monitoring conversions after launch, because the
low end of the plausible effect is small.

### 4. OLS Estimation by Hand

| Student | $X_i$ | $Y_i$ | $X_i-\\bar X$ | $Y_i-\\bar Y$ | $(X_i-\\bar X)(Y_i-\\bar Y)$ | $(X_i-\\bar X)^2$ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
{rows4}
| **Sum** | 30 | 407 | 0 | 0 | **{sxy:.1f}** | **{sxx:g}** |

**a)** $\\bar X=30/5={xb:g}$ hours, $\\bar Y=407/5={yb:g}$ points.

**b)** $\\sum(X_i-\\bar X)(Y_i-\\bar Y)={sxy:g}$ and $\\sum(X_i-\\bar X)^2={sxx:g}$.

**c)** $\\hat\\beta_1={sxy:g}/{sxx:g}={b1:g}$

**d)** $\\hat\\beta_0=\\bar Y-\\hat\\beta_1\\bar X={yb:g}-{b1:g}({xb:g})={b0:g}$

$$\\widehat{{\\text{{Score}}}}={b0:g}+{b1:g}\\,\\text{{Hours}}$$

**e)**
- $\\hat\\beta_1={b1:g}$: each additional hour of study is associated with an exam score {b1:g} points higher on
  average. The relationship is positive. With five students and no controls this is an association, not a causal effect.
- $\\hat\\beta_0={b0:g}$ is the predicted score for zero hours of study. It is where the line meets the axis, but it
  is an extrapolation: no student studied fewer than 2 hours, so it is not a reliable prediction for students who don't study.

**f)** For the student who studied 6 hours: $\\hat Y={b0:g}+{b1:g}(6)={yhat6:.1f}$, and
$\\hat u=82-{yhat6:.1f}={82-yhat6:.1f}$. The student scored {82-yhat6:.1f} points above the score predicted for 6 hours of
study, so the line fits this student almost exactly. (Because $X=6=\\bar X$, the prediction equals $\\bar Y$.)

---

## Part 2. Coding Problem: California Test Scores

The data are generated exactly as in the assignment (`np.random.seed(42)`, $n=420$). No test score fell
outside $[600,720]$ ({int(r['clip_top'])} clipped at the top, {int(r['clip_bottom'])} at the bottom), so the clipping step
has no effect. Full code and printed output: [`hw5_regression.ipynb`](hw5_regression.ipynb).

### Part A. Exploratory Data Analysis

**A.1 Scatter plot**

![Scatter plot](figures/A1_scatter.png)

The cloud slopes **downward**: districts with more students per teacher tend to have lower test scores
(correlation {f(r['corr'])}). The relationship is moderate and noisy, with no visible curvature, so a
straight line is a reasonable description.

**A.2 Histograms**

![Histograms](figures/A2_histograms.png)

STR is roughly uniform between {f(r['min_str'],2)} and {f(r['max_str'],2)}, as simulated. Test scores are unimodal
and roughly symmetric, from {f(r['min_ts'],2)} to {f(r['max_ts'],2)}.

**A.3 Descriptive statistics**

| | Mean | Median | Std. dev. |
|---|:-:|:-:|:-:|
| STR | {f(r['mean_str'])} | {f(r['med_str'])} | {f(r['sd_str'])} |
| TestScore | {f(r['mean_ts'])} | {f(r['med_ts'])} | {f(r['sd_ts'])} |

### Part B. OLS Formulas Implemented in Python

$\\bar X={f(r['X_bar'])}$, $\\bar Y={f(r['Y_bar'])}$,
$\\hat\\beta_1=\\dfrac{{\\sum(X_i-\\bar X)(Y_i-\\bar Y)}}{{\\sum(X_i-\\bar X)^2}}={f(r['b1'])}$,
$\\hat\\beta_0=\\bar Y-\\hat\\beta_1\\bar X={f(r['b0'])}$

$$\\widehat{{\\text{{TestScore}}}}={f(r['b0'])}-{f(abs(r['b1']))}\\times\\text{{STR}}$$

### Part C. OLS Using statsmodels

| Quantity | Value |
|---|:-:|
| Intercept $\\hat\\beta_0$ | {f(r['b0'])} |
| Slope $\\hat\\beta_1$ | {f(r['b1'])} |
| SE($\\hat\\beta_1$) | {f(r['se_b1'])} |
| $t$-statistic | {f(r['t_b1'],2)} |
| $p$-value | ${pb1}$ |
| 95% CI for $\\beta_1$ | [{f(r['ci_lo'])}, {f(r['ci_hi'])}] |
| $R^2$ | {f(r['r2'])} |

**C.5** The statsmodels intercept and slope match the manual formulas from Part B up to floating-point
rounding (differences of order $10^{{-15}}$; checked with `np.isclose` in the code).

### Part D. Model Fit: RMSE and SER

$$\\text{{RMSE}}=\\sqrt{{\\tfrac{{1}}{{n}}\\textstyle\\sum \\hat u_i^2}}={f(r['RMSE'])},\\qquad \\text{{SER}}=\\sqrt{{\\tfrac{{1}}{{n-2}}\\textstyle\\sum \\hat u_i^2}}={f(r['SER'])}$$

**a.** A typical prediction error is about 18 test-score points. Actual district scores usually lie within roughly ±18
points of the regression line, and about 95% lie within ±36. That is almost as large as the standard deviation of test scores
itself ({f(r['sd_y'],2)}), so STR alone predicts individual districts poorly.

**b.** RMSE and SER differ only by the factor $\\sqrt{{n/(n-2)}}=\\sqrt{{420/418}}={f(r['ratio'],4)}$. With 420 observations,
subtracting two degrees of freedom barely changes the divisor.

### Part E. Interpretation

1. **Slope.** One more student per teacher is associated with a predicted average test score
   {f(abs(r['b1']))} points **lower**, about 2.2 points. (The true simulated slope is −2.0.)
2. **Statistical significance.** $t={f(r['t_b1'],2)}$ with $p={pb1}<0.05$, and the 95% CI
   [{f(r['ci_lo'])}, {f(r['ci_hi'])}] excludes 0. **Reject** $H_0:\\beta_1=0$: the slope is statistically significant. The
   conclusion is the same with heteroskedasticity-robust (HC1) standard errors (SE = {f(r['se_hc1'])}).
3. **R-squared.** $R^2={f(r['r2'])}$: STR explains about **{f(r['r2pct'],1)}%** of the variation in test scores across
   districts. The remaining {f(r['unexpl'],1)}% is due to other factors.
4. **Practical interpretation.** $\\Delta\\hat Y=\\hat\\beta_1\\times(20-22)={f(r['delta'],2)}$ points (95% CI
   {f(r['delta_lo'],2)} to {f(r['delta_hi'],2)}). This is about {f(r['delta_sd'],2)} standard deviations of test scores: a modest
   but not trivial improvement. Whether it is worth it depends on what the extra teachers would cost.
5. **Important caution.** **No**, this regression alone does not show that smaller classes *cause* higher scores. In
   real data, STR is correlated with family income, school funding, teacher quality and student background, all of
   which also affect scores. Leaving them out biases $\\hat\\beta_1$, so the regression measures an association. (In this
   simulation STR is drawn independently of the noise, so OLS recovers the true effect, but observational data
   offer no such guarantee.) A causal claim needs controls or an experiment that randomly assigns class sizes.

### Part F. Visualization of the Regression Line

![Regression line](figures/F_regression_line.png)

**Yes.** The fitted line runs through the middle of the cloud and captures the downward trend, and it is very
close to the true line $700-2.0\\,\\text{{STR}}$. The large vertical scatter around it corresponds to the low $R^2$.

### Part G. Residual Analysis

**Plot 1: Residuals vs. fitted values**

![Residuals vs fitted](figures/G1_resid_fitted.png)

The residuals are scattered randomly around zero, with no trend, curvature or funnel shape. Their
spread is similar for low and high fitted values (SD {f(r['lowhalf'],2)} vs. {f(r['highhalf'],2)}), and a Breusch–Pagan test does
not reject constant variance ($p={f(r['bp_p'])}$), so there is **no evidence that the variance changes** with the fitted
values. A quadratic term in STR has $p={f(r['p_quad'])}$. Because the true model is linear, this is a chance result
of the kind expected in about 1 test in 20, and it is too small to see in the plot.

**Plot 2: Histogram of residuals**

![Residual histogram](figures/G2_resid_hist.png)

The distribution is unimodal and **roughly symmetric** (skewness {f(r['skew'])}, excess kurtosis {f(r['kurt'])}) and is
close to the normal curve. There are no unusual extreme observations: the largest residual is {f(r['max_abs_std'],2)} SERs from
zero, and only {int(r['n_beyond3'])} observation lies beyond 3 SERs.

### Final Questions

1. **$R^2$ vs. RMSE/SER.** $R^2$ is unit-free and *relative*: it gives the share of the variation in test scores
   that the model explains ({f(r['r2pct'],1)}%), but not how large the prediction errors are. RMSE/SER is *absolute*, in
   test-score points: it gives the typical size of a prediction error (about 18 points), but not how much of the total
   variation the model accounts for.
2. **Summary.** The estimated regression is $\\widehat{{\\text{{TestScore}}}}={f(r['b0'])}-{f(abs(r['b1']))}\\,\\text{{STR}}$: each
   additional student per teacher is associated with about 2.2 points lower test scores, and the effect is highly
   significant and close to the true value of −2. Model fit is weak: STR explains only {f(r['r2pct'],1)}% of the variation,
   and predictions miss by about 18 points. The residuals look well behaved (random, constant spread, roughly
   normal). The key limitation is that, in real data, omitted variables such as family income and school resources
   mean the slope should not be read as the causal effect of class size.

---

### Files

| File | Contents |
|---|---|
| [`report.pdf`](report.pdf) | The same write-up typeset as a PDF |
| [`hw5_regression.ipynb`](hw5_regression.ipynb) | Part 2 code, executed, with all printed output and plots |
| [`hw5_regression.py`](hw5_regression.py) | Same code as a script (the notebook is built from it) |
| [`output.txt`](output.txt) | Console output of the script |
| [`part1_check.py`](part1_check.py) | Numerical check of every Part 1 answer |
| [`build_readme.py`](build_readme.py) | Generates this README from the computed results |

Reproduce: `python hw5_regression.py && python part1_check.py && python build_readme.py`
"""
(ROOT / "README.md").write_text(md)
print("README.md written")
