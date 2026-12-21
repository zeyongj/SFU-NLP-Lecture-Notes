# Zipf's and Heaps' laws, and plug-in n-gram entropies, measured on a
# "built-in" corpus: the docstrings of a fixed list of stdlib modules.
import importlib, inspect, math, re, sys
from collections import Counter
import numpy as np

MODULES = ["os", "re", "json", "string", "random", "statistics", "itertools",
           "functools", "collections", "typing", "argparse", "subprocess",
           "threading", "logging", "datetime", "decimal", "fractions",
           "pathlib", "shutil", "textwrap", "inspect", "difflib", "heapq",
           "bisect", "csv", "zipfile", "tarfile", "socket", "unittest",
           "email.message", "http.client", "urllib.request", "pydoc", "ast"]

def docstrings():
    for name in MODULES:
        mod = importlib.import_module(name)
        yield inspect.getdoc(mod) or ""
        for _, obj in sorted(vars(mod).items()):
            if (inspect.isfunction(obj) or inspect.isclass(obj)) and \
               getattr(obj, "__module__", None) == mod.__name__:
                yield inspect.getdoc(obj) or ""

text = "\n".join(docstrings()).lower()
tokens = re.findall(r"[a-z]+", text)
N = len(tokens)
freq = Counter(tokens)
V = len(freq)
print("python %d.%d: %d tokens, %d types" % (sys.version_info[:2] + (N, V)))
print("top 10:", [w for w, _ in freq.most_common(10)])

# Zipf: least-squares fit of log f = log C - s log r on ranks 1..1000
f = np.array(sorted(freq.values(), reverse=True), dtype=float)
r = np.arange(1, len(f) + 1)
k = min(1000, len(f))
slope, icept = np.polyfit(np.log(r[:k]), np.log(f[:k]), 1)
print("Zipf exponent s = %.3f" % -slope)
top100 = f[:100].sum() / N
print("top-100 types cover %.1f%% of tokens" % (100 * top100))
hapax = sum(1 for c in freq.values() if c == 1)
print("hapax legomena: %d types (%.1f%% of types)" % (hapax, 100 * hapax / V))

# Heaps: V(n) = K n^beta, fit on 20 log-spaced prefixes
seen, growth = set(), []
checkpoints = set(np.unique(np.logspace(2, math.log10(N), 20).astype(int)))
for i, w in enumerate(tokens, 1):
    seen.add(w)
    if i in checkpoints:
        growth.append((i, len(seen)))
n_arr, v_arr = np.array(growth, dtype=float).T
beta, logK = np.polyfit(np.log(n_arr), np.log(v_arr), 1)
print("Heaps: K = %.2f, beta = %.3f" % (math.exp(logK), beta))

# Plug-in conditional entropies F_0..F_3 (bits per word)
def cond_entropy(n):
    if n == 0:
        return math.log2(V)
    grams = Counter(tuple(tokens[i:i + n]) for i in range(N - n + 1))
    ctx = Counter()
    for g, c in grams.items():
        ctx[g[:-1]] += c
    tot = sum(grams.values())
    return -sum(c / tot * math.log2(c / ctx[g[:-1]]) for g, c in grams.items())

for n in range(4):
    print("F_%d = %.2f bits/word" % (n, cond_entropy(n)))
