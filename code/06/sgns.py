# Skip-gram with negative sampling (SGNS) on a tiny synthetic corpus.
import math, random
from collections import Counter
import torch
random.seed(0); torch.manual_seed(0); torch.set_num_threads(1)

# 1) toy corpus: three topics that share the function words "the" and "a"
groups = {"animal": ["cat", "dog", "horse", "cow"],
          "fruit": ["apple", "banana", "mango", "grape"],
          "vehicle": ["car", "bus", "truck", "train"]}
verbs = {"animal": ["eats", "runs", "sleeps"], "fruit": ["is", "tastes", "grows"],
         "vehicle": ["drives", "stops", "parks"]}
tails = {"animal": ["grass", "farm"], "fruit": ["sweet", "fresh"], "vehicle": ["road", "fast"]}
sents = []
for _ in range(3000):
    g = random.choice(list(groups))
    sents.append(["the", random.choice(groups[g]), random.choice(verbs[g]), "a", random.choice(tails[g])])
words = sorted({w for s in sents for w in s}); idx = {w: i for i, w in enumerate(words)}
V, window, K, dim = len(words), 2, 5, 16

# 2) (center, context) pairs and the unigram^0.75 noise distribution
pairs = [(idx[s[i]], idx[s[j]]) for s in sents for i in range(len(s))
         for j in range(max(0, i - window), min(len(s), i + window + 1)) if j != i]
pairs = torch.tensor(pairs)
freq = Counter(w for s in sents for w in s)
noise = torch.tensor([freq[w] ** 0.75 for w in words]); noise /= noise.sum()

# 3) model: U = center vectors, Vc = context vectors
U = torch.nn.Parameter(0.1 * torch.randn(V, dim))
Vc = torch.nn.Parameter(0.1 * torch.randn(V, dim))
opt = torch.optim.Adam([U, Vc], lr=0.01)
for epoch in range(30):
    perm = torch.randperm(len(pairs)); total = 0.0
    for b in range(0, len(pairs), 512):
        t, c = pairs[perm[b:b + 512]].T
        neg = torch.multinomial(noise, len(t) * K, replacement=True).view(len(t), K)
        pos_score = (U[t] * Vc[c]).sum(1)                       # u_t . v_c
        neg_score = (Vc[neg] * U[t].unsqueeze(1)).sum(2)              # u_t . v_neg
        loss = -(torch.nn.functional.logsigmoid(pos_score)
                 + torch.nn.functional.logsigmoid(-neg_score).sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); total += loss.item() * len(t)
    if epoch % 10 == 0 or epoch == 29:
        print("epoch %2d  loss %.4f" % (epoch, total / len(pairs)))

# 4) nearest neighbours by cosine similarity of the center vectors
E = torch.nn.functional.normalize(U.detach(), dim=1)
for q in ["cat", "apple", "bus", "eats"]:
    sims = E @ E[idx[q]]; sims[idx[q]] = -2
    top = sims.topk(3).indices.tolist()
    print(q, "->", [(words[i], round(sims[i].item(), 2)) for i in top])

# 5) Levy-Goldberg check: at the optimum u_w . v_c = log(#(w,c) / (K * #(w) * Pn(c))),
#    i.e. PMI(w, c) - log K when Pn is the plain unigram distribution
cnt = Counter(map(tuple, pairs.tolist())); cw = Counter(pairs[:, 0].tolist())
xs, ys = [], []
for (w, c), n in cnt.items():
    if n >= 20:
        xs.append(math.log(n / (K * cw[w] * noise[c].item())))
        ys.append((U[w] @ Vc[c]).item())
xs, ys = torch.tensor(xs), torch.tensor(ys)
r = torch.corrcoef(torch.stack([xs, ys]))[0, 1].item()
print("pairs: %d  Pearson r = %.3f  mean |dot - target| = %.3f"
      % (len(xs), r, (xs - ys).abs().mean().item()))
