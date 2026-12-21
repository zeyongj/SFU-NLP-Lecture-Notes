import numpy as np

rng = np.random.default_rng(0)
n = 500
# Toy test set: per-example correctness (1/0) of two systems on the SAME items.
# A shared "easiness" score makes the two systems' errors strongly correlated.
easy = rng.random(n)
a = (easy > 0.30).astype(int)                     # system A
b = (easy > 0.34).astype(int)                     # system B, slightly worse
flip = rng.random(n) < 0.05                       # plus a little independent noise
b[flip] = 1 - b[flip]
acc_a, acc_b = a.mean(), b.mean()
se_a = np.sqrt(acc_a * (1 - acc_a) / n)
print(f"acc A = {acc_a:.3f} (SE {se_a:.3f}),  acc B = {b.mean():.3f},  diff = {acc_a - acc_b:+.3f}")

# 1) Percentile bootstrap CI for the accuracy difference (resample items, keep pairs).
B = 10000
idx = rng.integers(0, n, size=(B, n))
diffs = a[idx].mean(1) - b[idx].mean(1)
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"95% bootstrap CI of diff: [{lo:+.3f}, {hi:+.3f}]")

# 2) Paired permutation (sign-flip) test: under H0 the labels A/B are exchangeable per item.
d = a - b
obs = d.mean()
flips = rng.choice([-1, 1], size=(B, n))
null = (flips * d).mean(1)
p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (B + 1)
print(f"items where systems disagree: {int(np.sum(d != 0))}, paired permutation p = {p:.4f}")

# 3) Naive UNPAIRED view for contrast: SE of difference if A and B were independent samples.
se_unpaired = np.sqrt(acc_a * (1 - acc_a) / n + acc_b * (1 - acc_b) / n)
se_paired = d.std(ddof=1) / np.sqrt(n)
print(f"SE of diff: unpaired {se_unpaired:.4f} vs paired {se_paired:.4f}")

# 4) n-gram overlap contamination check (word 8-grams, as in common practice; n=8 here).
def ngrams(text, k=8):
    w = text.lower().split()
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)}

train_corpus = ("the quick brown fox jumps over the lazy dog near the river bank today . "
                "in 1969 the first humans walked on the surface of the moon and returned safely . "
                "photosynthesis converts light energy into chemical energy stored in glucose molecules .")
test_items = [
    "question : in 1969 the first humans walked on the surface of the moon , who were they ?",
    "question : what process converts light energy into chemical energy in plants ?",
    "question : why is the sky blue on a clear afternoon in summer ?",
]
train_grams = ngrams(train_corpus)
for t in test_items:
    g = ngrams(t)
    hit = len(g & train_grams)
    flag = "CONTAMINATED" if hit > 0 else "clean"
    print(f"{hit:2d}/{len(g):2d} test 8-grams seen in training -> {flag}")
