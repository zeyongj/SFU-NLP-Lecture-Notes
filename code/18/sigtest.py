# Significance-testing utilities for comparing two NLP systems on one test set.
import math, numpy as np

def mcnemar(a_ok, b_ok, exact=False):
    """a_ok, b_ok: boolean arrays (is each prediction correct). Returns (stat, p)."""
    n01 = int(np.sum(~a_ok & b_ok))          # A wrong, B right
    n10 = int(np.sum(a_ok & ~b_ok))          # A right, B wrong
    n = n01 + n10
    if exact:                                # two-sided binomial test, Bin(n, 1/2)
        k = min(n01, n10)
        p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        return (n01, n10), min(1.0, p)
    stat = (abs(n01 - n10) - 1) ** 2 / n     # chi-square, 1 dof, continuity-corrected
    return stat, math.erfc(math.sqrt(stat / 2))   # P(chi2_1 > stat)

def paired_bootstrap(a_ok, b_ok, B=10000, rng=None):
    """Resample test items with replacement; return 95% CI of acc(B)-acc(A) and
    the one-sided p-value estimate P(delta* <= 0)."""
    rng = rng or np.random.default_rng(0)
    d = b_ok.astype(float) - a_ok.astype(float)          # per-item difference
    idx = rng.integers(0, len(d), size=(B, len(d)))
    deltas = d[idx].mean(1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return d.mean(), (lo, hi), float(np.mean(deltas <= 0))

def permutation_test(a_ok, b_ok, R=10000, rng=None):
    """Paired (sign-flip) permutation test: randomly swap A and B per item."""
    rng = rng or np.random.default_rng(1)
    d = b_ok.astype(float) - a_ok.astype(float)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(R, len(d)))
    null = np.abs((signs * d).mean(1))
    return (1 + np.sum(null >= obs)) / (R + 1)          # add-one keeps p > 0

# ---- Simulated test set: 1000 items, B is truly 2 points better than A.
rng = np.random.default_rng(42)
n = 1000
difficulty = rng.normal(size=n)                          # shared item difficulty
a_ok = rng.random(n) < 1 / (1 + np.exp(difficulty - 1.0))
b_ok = rng.random(n) < 1 / (1 + np.exp(difficulty - 1.12))
print("acc A = %.3f, acc B = %.3f" % (a_ok.mean(), b_ok.mean()))
stat, p = mcnemar(a_ok, b_ok)
print("McNemar chi2 = %.3f, p = %.4f" % (stat, p))
(n01, n10), p_ex = mcnemar(a_ok, b_ok, exact=True)
print("exact McNemar: n01=%d n10=%d p = %.4f" % (n01, n10, p_ex))
delta, (lo, hi), p_boot = paired_bootstrap(a_ok, b_ok)
print("bootstrap: delta = %.3f, 95%% CI = [%.3f, %.3f], p ~ %.4f" % (delta, lo, hi, p_boot))
print("permutation p = %.4f" % permutation_test(a_ok, b_ok))

# ---- The worked example from the beginner part: n01=30, n10=15.
s = (abs(30 - 15) - 1) ** 2 / 45
print("example: chi2 = %.2f, p = %.4f" % (s, math.erfc(math.sqrt(s / 2))))

# ---- Seeds: each training run adds run-to-run noise (std 1.0 points).
for k in [1, 3, 10]:
    runsA = 80.0 + rng.normal(0, 1.0, k)                 # true mean 80.0
    runsB = 80.5 + rng.normal(0, 1.0, k)                 # true mean 80.5
    sd = lambda x: x.std(ddof=1) if len(x) > 1 else float("nan")
    print("%2d seeds: A = %.2f +- %.2f, B = %.2f +- %.2f" % (k, runsA.mean(), sd(runsA),
                                                           runsB.mean(), sd(runsB)))
