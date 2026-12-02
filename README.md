# Homework 5 — Two-Sample Tests, Proportions, and Simple Linear Regression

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

Design A: $n_1=60,\ \bar x_1=42,\ s_1=10$. Design B: $n_2=60,\ \bar x_2=48,\ s_2=12$.

**a)** Rule of thumb: pooling is reasonable when the larger standard deviation is less than twice the
smaller (variance ratio below about 4). Here $s_2/s_1 = 12/10 = 1.20 < 2$ (variance ratio $1.44$), with equal
sample sizes, so the equal-variance assumption is reasonable.

**b)** $H_0:\ \mu_B - \mu_A \le 0$ (equivalently $\mu_B=\mu_A$) versus $H_1:\ \mu_B - \mu_A > 0$.

**c)**

$$s_p=\sqrt{\frac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2}}=\sqrt{\frac{59(100)+59(144)}{118}}=\sqrt{122}=11.045\ \text{minutes}$$

**d)**

$$SE=s_p\sqrt{\tfrac{1}{n_1}+\tfrac{1}{n_2}}=2.017,\qquad t=\frac{\bar x_2-\bar x_1}{SE}=\frac{48-42}{2.017}=2.975,\qquad df=118$$

**e)** One-sided critical value $t_{0.05,118}=1.658$. Since $t=2.975>1.658$
(one-sided $p=0.0018$), **reject $H_0$** at $\alpha=0.05$.

**f)** Users of Design B watched on average 6 more minutes than users of Design A. A difference this
large would be very unlikely ($p\approx0.002$) if the two designs produced the same mean engagement. The data
support the claim that Design B increases engagement. If users were randomly assigned to designs, the
difference can be attributed to the design itself.

### 2. Welch's t-Test (Unequal Variances)

High income: $n_1=25,\ \bar x_1=2.1\%,\ s_1=0.8\%$. Low income: $n_2=35,\ \bar x_2=5.2\%,\ s_2=2.4\%$.

**a)** $s_2^2/s_1^2 = 5.76/0.64 = 9.0$. The larger standard deviation is three times the smaller (variance
ratio far above 4), and the sample sizes differ, so equal variances are not plausible. Use **Welch's t-test**,
which does not pool the variances.

**b)** $H_0:\ \mu_1=\mu_2$ versus $H_1:\ \mu_1\ne\mu_2$.

**c)**

$$\frac{s_1^2}{n_1}=\frac{0.64}{25}=0.0256,\qquad \frac{s_2^2}{n_2}=\frac{5.76}{35}=0.16457$$

$$SE=\sqrt{0.0256+0.16457}=0.4361,\qquad t=\frac{2.1-5.2}{0.4361}=-7.109$$

**d)** Welch–Satterthwaite degrees of freedom:

$$df=\frac{\left(\frac{s_1^2}{n_1}+\frac{s_2^2}{n_2}\right)^2}{\frac{(s_1^2/n_1)^2}{n_1-1}+\frac{(s_2^2/n_2)^2}{n_2-1}}=\frac{0.036165}{0.0000273+0.0007966}=43.9$$

**e)** Two-sided $p = 2P(T_{43.9}>7.109)\approx 8.0\times 10^{-9}$ (critical value
$t_{0.025,43.9}=2.016$). Since $p<0.05$, **reject $H_0$**.

**f)** Low-income countries grew significantly faster, by about 3.1 percentage points per year on average
(95% CI: 2.2 to 4.0 points). This is consistent with convergence, in which poorer economies grow
faster as they catch up. Their growth is also much more volatile ($s=2.4\%$ vs. $0.8\%$). The test compares
averages only and does not explain why the means differ.

### 3. Comparing Two Proportions

Version A: $n_1=2000$, 160 conversions, $\hat p_1=0.08$. Version B: $n_2=2000$, 200 conversions, $\hat p_2=0.10$.

**a)** $H_0:\ p_B-p_A\le 0$ (equivalently $p_B=p_A$) versus $H_1:\ p_B-p_A>0$.

**b)** $\hat p=\dfrac{160+200}{2000+2000}=0.09$

**c)** $SE=\sqrt{\hat p(1-\hat p)\left(\tfrac{1}{n_1}+\tfrac{1}{n_2}\right)}=\sqrt{0.09(0.91)(0.001)}=0.00905$

**d)** $z=\dfrac{0.10-0.08}{0.00905}=2.21$

**e)** One-tailed $p$-value $=P(Z>2.21)=0.0136$.

**f)** Since $p=0.0136<0.05$ ($z=2.21>1.645$), **reject $H_0$**: Version B converts at a
significantly higher rate, 10% vs. 8%, a 2-point or 25% relative lift. **Recommendation:** roll out Version B.
Check that the gain covers any implementation cost, and keep monitoring conversions after launch, because the
low end of the plausible effect is small.

### 4. OLS Estimation by Hand

| Student | $X_i$ | $Y_i$ | $X_i-\bar X$ | $Y_i-\bar Y$ | $(X_i-\bar X)(Y_i-\bar Y)$ | $(X_i-\bar X)^2$ |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | 2 | 65 | -4 | -16.4 | 65.6 | 16 |
| 2 | 4 | 75 | -2 | -6.4 | 12.8 | 4 |
| 3 | 6 | 82 | 0 | 0.6 | 0.0 | 0 |
| 4 | 8 | 90 | 2 | 8.6 | 17.2 | 4 |
| 5 | 10 | 95 | 4 | 13.6 | 54.4 | 16 |
| **Sum** | 30 | 407 | 0 | 0 | **150.0** | **40** |

**a)** $\bar X=30/5=6$ hours, $\bar Y=407/5=81.4$ points.

**b)** $\sum(X_i-\bar X)(Y_i-\bar Y)=150$ and $\sum(X_i-\bar X)^2=40$.

**c)** $\hat\beta_1=150/40=3.75$

**d)** $\hat\beta_0=\bar Y-\hat\beta_1\bar X=81.4-3.75(6)=58.9$

$$\widehat{\text{Score}}=58.9+3.75\,\text{Hours}$$

**e)**
- $\hat\beta_1=3.75$: each additional hour of study is associated with an exam score 3.75 points higher on
  average. The relationship is positive. With five students and no controls this is an association, not a causal effect.
- $\hat\beta_0=58.9$ is the predicted score for zero hours of study. It is where the line meets the axis, but it
  is an extrapolation: no student studied fewer than 2 hours, so it is not a reliable prediction for students who don't study.

**f)** For the student who studied 6 hours: $\hat Y=58.9+3.75(6)=81.4$, and
$\hat u=82-81.4=0.6$. The student scored 0.6 points above the score predicted for 6 hours of
study, so the line fits this student almost exactly. (Because $X=6=\bar X$, the prediction equals $\bar Y$.)

---

## Part 2. Coding Problem: California Test Scores

The data are generated exactly as in the assignment (`np.random.seed(42)`, $n=420$). No test score fell
outside $[600,720]$ (0 clipped at the top, 0 at the bottom), so the clipping step
has no effect. Full code and printed output: [`hw5_regression.ipynb`](hw5_regression.ipynb).

### Part A. Exploratory Data Analysis

**A.1 Scatter plot**

![Scatter plot](figures/A1_scatter.png)

The cloud slopes **downward**: districts with more students per teacher tend to have lower test scores
(correlation -0.369). The relationship is moderate and noisy, with no visible curvature, so a
straight line is a reasonable description.

**A.2 Histograms**

![Histograms](figures/A2_histograms.png)

STR is roughly uniform between 14.06 and 24.90, as simulated. Test scores are unimodal
and roughly symmetric, from 610.93 to 707.44.

**A.3 Descriptive statistics**

| | Mean | Median | Std. dev. |
|---|:-:|:-:|:-:|
| STR | 19.462 | 19.629 | 3.236 |
| TestScore | 660.350 | 659.606 | 19.232 |

### Part B. OLS Formulas Implemented in Python

$\bar X=19.462$, $\bar Y=660.350$,
$\hat\beta_1=\dfrac{\sum(X_i-\bar X)(Y_i-\bar Y)}{\sum(X_i-\bar X)^2}=-2.195$,
$\hat\beta_0=\bar Y-\hat\beta_1\bar X=703.062$

$$\widehat{\text{TestScore}}=703.062-2.195\times\text{STR}$$

### Part C. OLS Using statsmodels

| Quantity | Value |
|---|:-:|
| Intercept $\hat\beta_0$ | 703.062 |
| Slope $\hat\beta_1$ | -2.195 |
| SE($\hat\beta_1$) | 0.270 |
| $t$-statistic | -8.12 |
| $p$-value | $5.1\times 10^{-15}$ |
| 95% CI for $\beta_1$ | [-2.726, -1.664] |
| $R^2$ | 0.136 |

**C.5** The statsmodels intercept and slope match the manual formulas from Part B up to floating-point
rounding (differences of order $10^{-15}$; checked with `np.isclose` in the code).

### Part D. Model Fit: RMSE and SER

$$\text{RMSE}=\sqrt{\tfrac{1}{n}\textstyle\sum \hat u_i^2}=17.851,\qquad \text{SER}=\sqrt{\tfrac{1}{n-2}\textstyle\sum \hat u_i^2}=17.893$$

**a.** A typical prediction error is about 18 test-score points. Actual district scores usually lie within roughly ±18
points of the regression line, and about 95% lie within ±36. That is almost as large as the standard deviation of test scores
itself (19.23), so STR alone predicts individual districts poorly.

**b.** RMSE and SER differ only by the factor $\sqrt{n/(n-2)}=\sqrt{420/418}=1.0024$. With 420 observations,
subtracting two degrees of freedom barely changes the divisor.

### Part E. Interpretation

1. **Slope.** One more student per teacher is associated with a predicted average test score
   2.195 points **lower**, about 2.2 points. (The true simulated slope is −2.0.)
2. **Statistical significance.** $t=-8.12$ with $p=5.1\times 10^{-15}<0.05$, and the 95% CI
   [-2.726, -1.664] excludes 0. **Reject** $H_0:\beta_1=0$: the slope is statistically significant. The
   conclusion is the same with heteroskedasticity-robust (HC1) standard errors (SE = 0.259).
3. **R-squared.** $R^2=0.136$: STR explains about **13.6%** of the variation in test scores across
   districts. The remaining 86.4% is due to other factors.
4. **Practical interpretation.** $\Delta\hat Y=\hat\beta_1\times(20-22)=4.39$ points (95% CI
   3.33 to 5.45). This is about 0.23 standard deviations of test scores: a modest
   but not trivial improvement. Whether it is worth it depends on what the extra teachers would cost.
5. **Important caution.** **No**, this regression alone does not show that smaller classes *cause* higher scores. In
   real data, STR is correlated with family income, school funding, teacher quality and student background, all of
   which also affect scores. Leaving them out biases $\hat\beta_1$, so the regression measures an association. (In this
   simulation STR is drawn independently of the noise, so OLS recovers the true effect, but observational data
   offer no such guarantee.) A causal claim needs controls or an experiment that randomly assigns class sizes.

### Part F. Visualization of the Regression Line

![Regression line](figures/F_regression_line.png)

**Yes.** The fitted line runs through the middle of the cloud and captures the downward trend, and it is very
close to the true line $700-2.0\,\text{STR}$. The large vertical scatter around it corresponds to the low $R^2$.

### Part G. Residual Analysis

**Plot 1: Residuals vs. fitted values**

![Residuals vs fitted](figures/G1_resid_fitted.png)

The residuals are scattered randomly around zero, with no trend, curvature or funnel shape. Their
spread is similar for low and high fitted values (SD 17.53 vs. 18.25), and a Breusch–Pagan test does
not reject constant variance ($p=0.899$), so there is **no evidence that the variance changes** with the fitted
values. A quadratic term in STR has $p=0.011$. Because the true model is linear, this is a chance result
of the kind expected in about 1 test in 20, and it is too small to see in the plot.

**Plot 2: Histogram of residuals**

![Residual histogram](figures/G2_resid_hist.png)

The distribution is unimodal and **roughly symmetric** (skewness 0.094, excess kurtosis -0.119) and is
close to the normal curve. There are no unusual extreme observations: the largest residual is 3.19 SERs from
zero, and only 1 observation lies beyond 3 SERs.

### Final Questions

1. **$R^2$ vs. RMSE/SER.** $R^2$ is unit-free and *relative*: it gives the share of the variation in test scores
   that the model explains (13.6%), but not how large the prediction errors are. RMSE/SER is *absolute*, in
   test-score points: it gives the typical size of a prediction error (about 18 points), but not how much of the total
   variation the model accounts for.
2. **Summary.** The estimated regression is $\widehat{\text{TestScore}}=703.062-2.195\,\text{STR}$: each
   additional student per teacher is associated with about 2.2 points lower test scores, and the effect is highly
   significant and close to the true value of −2. Model fit is weak: STR explains only 13.6% of the variation,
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
