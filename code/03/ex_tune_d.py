# Interpolated Kneser-Ney bigram LM vs. add-one, with held-out perplexity.
import math
from collections import Counter, defaultdict

train = """the cat sat on the mat
the dog sat on the rug
a cat ate the fish
the dog ate a bone
my cat likes the mat
a dog likes the park
the cat saw a dog
the dog saw the cat in the park
my dog sat in the park
a cat sat on my rug""".split("\n")
test = """the cat sat in the park
a dog ate the fish
my cat saw the bone
the bird sat on the mat""".split("\n")   # 'bird' never seen in training

def pad(s):
    return ["<s>"] + s.split() + ["</s>"]

vocab = sorted({w for s in train for w in pad(s)} - {"<s>"}) + ["<unk>"]
V = len(vocab)
def norm(w):
    return w if w in vocab or w == "<s>" else "<unk>"

big = Counter((u, v) for s in train for u, v in zip(pad(s), pad(s)[1:]))
ctx = Counter()                      # c(u) as a context
follow = Counter()                   # N1+(u .)
cont = Counter()                     # N1+(. w)
for (u, w), c in big.items():
    ctx[u] += c; follow[u] += 1; cont[w] += 1
n_types = len(big)                   # N1+(. .)
n1 = sum(1 for c in big.values() if c == 1)
n2 = sum(1 for c in big.values() if c == 2)
D = n1 / (n1 + 2 * n2)               # Ney et al. estimate of the discount

def p_cont(w):
    # lowest level: discounted continuation counts, interpolated with uniform
    return max(cont[w] - D, 0) / n_types + D * len(cont) / n_types / V

def p_kn(w, u):
    if ctx[u] == 0:
        return p_cont(w)
    return max(big[(u, w)] - D, 0) / ctx[u] + D * follow[u] / ctx[u] * p_cont(w)

def p_add1(w, u):
    return (big[(u, w)] + 1) / (ctx[u] + V)

def perplexity(p, sents):
    logp, M = 0.0, 0
    for s in sents:
        toks = [norm(w) for w in pad(s)]
        for u, w in zip(toks, toks[1:]):
            logp += math.log2(p(w, u)); M += 1
    return 2 ** (-logp / M), M

print("V = %d, bigram types = %d, n1 = %d, n2 = %d, D = %.3f" % (V, n_types, n1, n2, D))
for u in ["the", "cat", "<s>"]:
    print("sum_w P_KN(w|%s) = %.6f" % (u, sum(p_kn(w, u) for w in vocab)))
for w in ["mat", "park", "dog"]:
    print("P_KN(%s|the) = %.4f   P_add1(%s|the) = %.4f" % (w, p_kn(w, "the"), w, p_add1(w, "the")))
for name, p in [("add-one", p_add1), ("interp. KN", p_kn)]:
    ppl, M = perplexity(p, test)
    print("%-10s test perplexity = %.2f  (M = %d predicted tokens)" % (name, ppl, M))
dev, test_final = test[:2], test[2:]
best = None
for D in [i / 10 for i in range(1, 11)]:
    ppl, _ = perplexity(p_kn, dev)
    if best is None or ppl < best[0]:
        best = (ppl, D)
D = best[1]
print("chosen D = %.1f, test ppl = %.2f" % (D, perplexity(p_kn, test_final)[0]))
