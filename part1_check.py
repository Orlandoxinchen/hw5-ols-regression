"""Numerical check of every Part 1 answer quoted in report.tex."""
import numpy as np
from scipy import stats

print("Problem 1: pooled two-sample t-test")
n1 = n2 = 60; x1, x2 = 42, 48; s1, s2 = 10, 12
print(f"  s_max/s_min = {s2/s1:.2f}; variance ratio = {(s2/s1)**2:.2f}")
sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
se = sp * np.sqrt(1 / n1 + 1 / n2)
t = (x2 - x1) / se
print(f"  s_p = {sp:.4f}; SE = {se:.4f}; t = {t:.4f}; df = {n1+n2-2}")
print(f"  t_crit(0.05, 118, one-sided) = {stats.t.ppf(0.95, 118):.4f}; p = {stats.t.sf(t, 118):.4f}")

print("Problem 2: Welch t-test")
n1, n2 = 25, 35; x1, x2 = 2.1, 5.2; s1, s2 = 0.8, 2.4
a, b = s1**2 / n1, s2**2 / n2
se = np.sqrt(a + b); t = (x1 - x2) / se
df = (a + b) ** 2 / (a**2 / (n1 - 1) + b**2 / (n2 - 1))
print(f"  variance ratio = {(s2/s1)**2:.2f}; s1^2/n1 = {a:.6f}; s2^2/n2 = {b:.6f}")
print(f"  SE = {se:.4f}; t = {t:.4f}; df = {df:.2f}; p = {2*stats.t.sf(abs(t), df):.2e}")
print(f"  t_crit(0.025, df) = {stats.t.ppf(0.975, df):.4f}")
ci = (x1 - x2) + np.array([-1, 1]) * stats.t.ppf(0.975, df) * se
print(f"  95% CI for mu1-mu2 = [{ci[0]:.3f}, {ci[1]:.3f}]")

print("Problem 3: two proportions")
p = (160 + 200) / 4000
se = np.sqrt(p * (1 - p) * (1 / 2000 + 1 / 2000))
z = (0.10 - 0.08) / se
print(f"  p_pool = {p:.4f}; SE = {se:.6f}; z = {z:.4f}; p-value = {stats.norm.sf(z):.4f}; z_crit = {stats.norm.ppf(0.95):.4f}")

print("Problem 4: OLS by hand")
X = np.array([2, 4, 6, 8, 10.]); Y = np.array([65, 75, 82, 90, 95.])
xb, yb = X.mean(), Y.mean()
sxy = ((X - xb) * (Y - yb)).sum(); sxx = ((X - xb) ** 2).sum()
b1 = sxy / sxx; b0 = yb - b1 * xb
yhat6 = b0 + b1 * 6
print(f"  xbar = {xb}, ybar = {yb}; Sxy = {sxy:.1f}; Sxx = {sxx:.1f}; b1 = {b1:.4f}; b0 = {b0:.4f}")
print(f"  Yhat(6) = {yhat6:.2f}; residual = {82 - yhat6:.2f}")
print(f"  check with numpy.polyfit: {np.polyfit(X, Y, 1)}")
