# %% [markdown]
# # Homework 5 — Part 2: Linear Regression Analysis of California Test Scores
# Simulated data (seed 42, n = 420) following the assignment's data-generating code.
# Every number quoted in the written answers is printed by this script and also written
# to `results.json` / `macros.tex` so the PDF write-up contains no hand-typed results.

# %%
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

IN_NOTEBOOK = "__file__" not in globals()
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
done = plt.show if IN_NOTEBOOK else plt.close
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 10, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## Generate the data (code given in the assignment, unchanged)

# %%
np.random.seed(42)
n = 420
str_values = np.random.uniform(14, 25, n)
noise = np.random.normal(0, 18, n)
test_scores = 700 - 2.0 * str_values + noise
df = pd.DataFrame({"STR": str_values, "TestScore": test_scores})
df["TestScore"] = df["TestScore"].clip(600, 720)

print("California Test Score Data")
print("=" * 60)
print(f"Number of school districts: {len(df)}")
print("\nDescriptive Statistics:")
print(df.describe())
n_clipped_top = int((test_scores > 720).sum())
n_clipped_bottom = int((test_scores < 600).sum())
print(f"\nObservations clipped at 720: {n_clipped_top}; at 600: {n_clipped_bottom}")

# %% [markdown]
# ## PART A: Exploratory Data Analysis

# %%
print("\n" + "=" * 60)
print("PART A: Exploratory Data Analysis")
print("=" * 60)

# A.1 Scatter plot
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.scatter(df["STR"], df["TestScore"], s=10, color="0.35", alpha=0.7)
ax.set_xlabel("Student–teacher ratio (students per teacher)")
ax.set_ylabel("Test score")
ax.set_title("Test scores vs. student–teacher ratio, 420 districts")
plt.savefig(FIG / "A1_scatter.pdf"); plt.savefig(FIG / "A1_scatter.png", dpi=150); done()

corr = df["STR"].corr(df["TestScore"])
print(f"Correlation(STR, TestScore) = {corr:.3f}")

# A.2 Histograms
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
axes[0].hist(df["STR"], bins=20, color="0.6", edgecolor="black", linewidth=0.5)
axes[0].set_xlabel("Student–teacher ratio"); axes[0].set_ylabel("Number of districts")
axes[0].set_title("Distribution of STR")
axes[1].hist(df["TestScore"], bins=20, color="0.6", edgecolor="black", linewidth=0.5)
axes[1].set_xlabel("Test score"); axes[1].set_title("Distribution of test scores")
plt.tight_layout()
plt.savefig(FIG / "A2_histograms.pdf"); plt.savefig(FIG / "A2_histograms.png", dpi=150); done()

# A.3 Descriptive statistics
desc = pd.DataFrame({"Mean": df.mean(), "Median": df.median(), "Std. dev.": df.std(ddof=1)})
print(desc.round(3))

# %% [markdown]
# ## PART B: Implement the OLS formulas

# %%
print("\n" + "=" * 60)
print("PART B: Manual OLS Calculation in Python")
print("=" * 60)
X_i = df["STR"].to_numpy()
Y_i = df["TestScore"].to_numpy()
X_bar, Y_bar = X_i.mean(), Y_i.mean()
beta_1_hat = np.sum((X_i - X_bar) * (Y_i - Y_bar)) / np.sum((X_i - X_bar) ** 2)
beta_0_hat = Y_bar - beta_1_hat * X_bar
print(f"X_bar = {X_bar:.4f}, Y_bar = {Y_bar:.4f}")
print(f"beta_0_hat = {beta_0_hat:.4f}")
print(f"beta_1_hat = {beta_1_hat:.4f}")
print(f"TestScore_hat = {beta_0_hat:.2f} + ({beta_1_hat:.2f}) * STR")

# %% [markdown]
# ## PART C: OLS using statsmodels

# %%
print("\n" + "=" * 60)
print("PART C: OLS Regression Using statsmodels")
print("=" * 60)
X = sm.add_constant(df["STR"])
Y = df["TestScore"]
model = sm.OLS(Y, X).fit()
print(model.summary())

b0, b1 = model.params["const"], model.params["STR"]
se_b1 = model.bse["STR"]
t_b1 = model.tvalues["STR"]
p_b1 = model.pvalues["STR"]
ci_lo, ci_hi = model.conf_int(alpha=0.05).loc["STR"]
r2 = model.rsquared
print(f"Intercept beta_0_hat = {b0:.4f}")
print(f"Slope beta_1_hat     = {b1:.4f}")
print(f"SE(beta_1_hat)       = {se_b1:.4f}")
print(f"t-statistic          = {t_b1:.4f}")
print(f"p-value              = {p_b1:.3g}")
print(f"95% CI for beta_1    = [{ci_lo:.4f}, {ci_hi:.4f}]")
print(f"R-squared            = {r2:.4f}")

# C.5 Verify against Part B
assert np.isclose(b0, beta_0_hat) and np.isclose(b1, beta_1_hat)
print(f"Match with manual OLS: |diff b0| = {abs(b0 - beta_0_hat):.2e}, |diff b1| = {abs(b1 - beta_1_hat):.2e}")

# Robustness (not required): heteroskedasticity-robust SE
model_hc = sm.OLS(Y, X).fit(cov_type="HC1")
print(f"HC1 robust SE(beta_1) = {model_hc.bse['STR']:.4f}")

# %% [markdown]
# ## PART D: Model fit — RMSE and SER

# %%
print("\n" + "=" * 60)
print("PART D: Model Fit - RMSE and SER")
print("=" * 60)
fitted = model.fittedvalues
residuals = Y - fitted
MSE = np.sum(residuals ** 2) / n
RMSE = np.sqrt(MSE)
SER = np.sqrt(np.sum(residuals ** 2) / (n - 2))
print(f"RMSE = {RMSE:.4f}")
print(f"SER  = {SER:.4f}")
print(f"SER / RMSE = sqrt(n/(n-2)) = {SER / RMSE:.5f}")
print(f"Std. dev. of TestScore (for comparison) = {Y.std(ddof=1):.4f}")

# %% [markdown]
# ## PART E: Interpretation (numbers used in the answers)

# %%
print("\n" + "=" * 60)
print("PART E: Interpretation")
print("=" * 60)
delta_pred = b1 * (20 - 22)
delta_lo, delta_hi = sorted([ci_lo * -2, ci_hi * -2])
print(f"Predicted change when STR falls from 22 to 20: {delta_pred:.3f} points "
      f"(95% CI {delta_lo:.2f} to {delta_hi:.2f})")
print(f"As a share of the test-score SD: {delta_pred / Y.std(ddof=1):.3f}")

# %% [markdown]
# ## PART F: Regression line

# %%
print("\n" + "=" * 60)
print("PART F: Regression Visualization")
print("=" * 60)
grid = np.linspace(df["STR"].min(), df["STR"].max(), 100)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.scatter(df["STR"], df["TestScore"], s=10, color="0.55", alpha=0.7, label="Observed districts")
ax.plot(grid, b0 + b1 * grid, color="black", lw=1.8,
        label=f"OLS fit: $\\hat{{Y}}$ = {b0:.1f} − {abs(b1):.2f} STR")
ax.plot(grid, 700 - 2.0 * grid, color="black", lw=1, ls="--", label="True line: 700 − 2.0 STR")
ax.set_xlabel("Student–teacher ratio (students per teacher)")
ax.set_ylabel("Test score")
ax.set_title("Test scores and class size with fitted OLS regression line")
ax.legend(frameon=True, facecolor="white", edgecolor="0.7", framealpha=0.95, fontsize=8, loc="upper right")
plt.savefig(FIG / "F_regression_line.pdf"); plt.savefig(FIG / "F_regression_line.png", dpi=150); done()

# %% [markdown]
# ## PART G: Residual analysis

# %%
print("\n" + "=" * 60)
print("PART G: Residual Analysis")
print("=" * 60)
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.scatter(fitted, residuals, s=10, color="0.4", alpha=0.7)
ax.axhline(0, color="black", lw=1)
ax.set_xlabel("Fitted test score")
ax.set_ylabel("Residual")
ax.set_title("Residuals vs. fitted values")
plt.savefig(FIG / "G1_resid_fitted.pdf"); plt.savefig(FIG / "G1_resid_fitted.png", dpi=150); done()

fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.hist(residuals, bins=25, color="0.6", edgecolor="black", linewidth=0.5, density=True, label="Residuals")
u = np.linspace(residuals.min(), residuals.max(), 200)
ax.plot(u, stats.norm.pdf(u, 0, SER), color="black", lw=1.2, label=f"Normal(0, SER = {SER:.1f})")
ax.set_xlabel("Residual"); ax.set_ylabel("Density")
ax.set_title("Histogram of regression residuals")
ax.legend(frameon=False, fontsize=8)
plt.savefig(FIG / "G2_resid_hist.pdf"); plt.savefig(FIG / "G2_resid_hist.png", dpi=150); done()

skew = stats.skew(residuals)
kurt = stats.kurtosis(residuals)
max_abs_std = np.max(np.abs(residuals)) / SER
n_beyond3 = int((np.abs(residuals) > 3 * SER).sum())
# spread check: residual SD in low vs high halves of fitted values
lowhalf = residuals[fitted <= fitted.median()].std()
highhalf = residuals[fitted > fitted.median()].std()
bp_lm, bp_p, _, _ = sm.stats.diagnostic.het_breuschpagan(residuals, X)
# curvature check: add STR^2
model_q = sm.OLS(Y, sm.add_constant(pd.DataFrame({"STR": df["STR"], "STR2": df["STR"] ** 2}))).fit()
p_quad = model_q.pvalues["STR2"]
print(f"Skewness = {skew:.3f}, excess kurtosis = {kurt:.3f}")
print(f"Largest |residual| = {max_abs_std:.2f} SER; residuals beyond 3 SER: {n_beyond3}")
print(f"Residual SD, low-fitted half = {lowhalf:.2f}; high-fitted half = {highhalf:.2f}")
print(f"Breusch-Pagan LM = {bp_lm:.3f}, p = {bp_p:.3f}")
print(f"p-value on STR^2 in a quadratic fit = {p_quad:.3f}")

# %% [markdown]
# ## Export numbers for the write-up

# %%
res = dict(n=n, corr=corr, X_bar=X_bar, Y_bar=Y_bar, b0=b0, b1=b1, se_b1=se_b1, t_b1=t_b1, p_b1=p_b1,
           ci_lo=ci_lo, ci_hi=ci_hi, r2=r2, RMSE=RMSE, SER=SER, ratio=SER / RMSE,
           sd_y=Y.std(ddof=1), delta=delta_pred, delta_lo=delta_lo, delta_hi=delta_hi,
           delta_sd=delta_pred / Y.std(ddof=1), se_hc1=model_hc.bse["STR"],
           skew=skew, kurt=kurt, max_abs_std=max_abs_std, n_beyond3=n_beyond3,
           lowhalf=lowhalf, highhalf=highhalf, bp_p=bp_p, p_quad=p_quad,
           clip_top=n_clipped_top, clip_bottom=n_clipped_bottom,
           mean_str=df["STR"].mean(), med_str=df["STR"].median(), sd_str=df["STR"].std(),
           mean_ts=df["TestScore"].mean(), med_ts=df["TestScore"].median(), sd_ts=df["TestScore"].std(),
           min_str=df["STR"].min(), max_str=df["STR"].max(), min_ts=df["TestScore"].min(),
           max_ts=df["TestScore"].max(), r2pct=100 * r2, unexpl=100 * (1 - r2))
res = {k: float(v) for k, v in res.items()}
(ROOT / "results.json").write_text(json.dumps(res, indent=1))


def fmt(x, nd):
    return f"{x:.{nd}f}".replace("-", "\\ensuremath{-}")

spec = dict(corr=3, X_bar=3, Y_bar=3, b0=3, b1=3, se_b1=3, t_b1=2, ci_lo=3, ci_hi=3, r2=3, RMSE=3,
            SER=3, ratio=4, sd_y=2, delta=2, delta_lo=2, delta_hi=2, delta_sd=2, se_hc1=3, skew=3,
            kurt=3, max_abs_std=2, lowhalf=2, highhalf=2, bp_p=3, p_quad=3, mean_str=3, med_str=3,
            sd_str=3, mean_ts=3, med_ts=3, sd_ts=3, min_str=2, max_str=2, min_ts=2, max_ts=2,
            r2pct=1, unexpl=1)
def mname(k):
    k = k.replace("_", "")
    for d_, w_ in {"0": "zero", "1": "one", "2": "two", "3": "three"}.items():
        k = k.replace(d_, w_)
    return "r" + k

lines = [f"\\newcommand{{\\{mname(k)}}}{{{fmt(res[k], nd)}}}" for k, nd in spec.items()]
_m, _e = f"{res['p_b1']:.1e}".split("e")
lines.append(f"\\newcommand{{\\rpbone}}{{\\ensuremath{{{_m}\\times10^{{{int(_e)}}}}}}}")
for k in ["n_beyond3", "clip_top", "clip_bottom"]:
    lines.append(f"\\newcommand{{\\{mname(k)}}}{{{int(res[k])}}}")
(ROOT / "macros.tex").write_text("\n".join(lines) + "\n")
print("Wrote results.json and macros.tex")
