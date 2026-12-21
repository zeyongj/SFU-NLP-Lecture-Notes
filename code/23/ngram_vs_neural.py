import math, random, collections, torch, torch.nn as nn, torch.nn.functional as F

random.seed(0); torch.manual_seed(0); torch.set_num_threads(1)
SG, PL = ["dog", "cat", "bird"], ["dogs", "cats", "birds"]
VSG, VPL = ["runs", "sleeps", "sings"], ["run", "sleep", "sing"]

def sentence():
    # Subject-verb agreement; an optional "near the N" phrase puts a distractor
    # noun between subject and verb, so the deciding word can be 4 tokens back.
    plural = random.random() < 0.5
    w = ["the"] + (["big"] if random.random() < 0.3 else []) + [random.choice(PL if plural else SG)]
    if random.random() < 0.5:
        w += ["near", "the", random.choice(SG + PL)]
    return w + [random.choice(VPL if plural else VSG), "."]

def corpus(n):
    return [t for _ in range(n) for t in sentence()]

train, dev, test = corpus(3000), corpus(300), corpus(500)
vocab = sorted(set(train)); idx = {w: i for i, w in enumerate(vocab)}; V = len(vocab)

# ---- interpolated trigram (maximum-likelihood counts + linear interpolation) ----
c1 = collections.Counter(train)
c2 = collections.Counter(zip(train, train[1:]))
c3 = collections.Counter(zip(train, train[1:], train[2:]))
LAM = (0.6, 0.3, 0.1)
def p_tri(a, b, w):
    lam = LAM
    p3 = c3[(a, b, w)] / c2[(a, b)] if c2[(a, b)] else 0.0
    p2 = c2[(b, w)] / c1[b] if c1[b] else 0.0
    p1 = c1[w] / len(train)
    return lam[0] * p3 + lam[1] * p2 + lam[2] * p1
def p_bi(b, w, k=0.1):   # add-k bigram
    return (c2[(b, w)] + k) / (c1[b] + k * V)

def ppl_ngram(seq, order):
    nll = 0.0
    for i in range(2, len(seq)):
        p = p_tri(seq[i-2], seq[i-1], seq[i]) if order == 3 else p_bi(seq[i-1], seq[i])
        nll -= math.log(p)
    return math.exp(nll / (len(seq) - 2))

# tune the interpolation weights on the dev set (grid search)
grid = [(a / 10, round(1 - a / 10 - u, 3), u) for a in range(1, 10) for u in (0.001, 0.01, 0.05)]
best = None
for g in grid:
    LAM = g
    d = ppl_ngram(dev, 3)
    if best is None or d < best[0]: best = (d, g)
LAM = best[1]
print("tuned trigram lambdas (tri, bi, uni):", LAM)

# ---- tiny GRU language model ----
class GRULM(nn.Module):
    def __init__(self, V, d=32, h=64):
        super().__init__()
        self.emb, self.rnn, self.out = nn.Embedding(V, d), nn.GRU(d, h, batch_first=True), nn.Linear(h, V)
    def forward(self, x, h0=None):
        y, h = self.rnn(self.emb(x), h0)
        return self.out(y), h

def ids(seq): return torch.tensor([idx[w] for w in seq])
tr, te = ids(train), ids(test)
model = GRULM(V); opt = torch.optim.Adam(model.parameters(), lr=1e-2)
T, B = 32, 32
n_chunks = (len(tr) - 1) // T
X = tr[:n_chunks * T].view(n_chunks, T); Y = tr[1:n_chunks * T + 1].view(n_chunks, T)
for epoch in range(6):
    perm = torch.randperm(n_chunks)
    for i in range(0, n_chunks, B):
        j = perm[i:i + B]
        logits, _ = model(X[j])
        loss = F.cross_entropy(logits.reshape(-1, V), Y[j].reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    print("epoch %d  last-batch train cross-entropy %.3f nats" % (epoch + 1, loss.item()))

@torch.no_grad()
def ppl_gru(seq):
    logits, _ = model(seq[:-1].unsqueeze(0))          # one long pass, state carried
    nll = F.cross_entropy(logits[0, 1:], seq[2:])      # score tokens 2.. like the n-grams
    return math.exp(nll.item())

# true entropy rate of the generator, worked out by hand (nats per token)
h03 = -(0.3 * math.log(0.3) + 0.7 * math.log(0.7))
H = (h03 + math.log(6) + math.log(2) + math.log(3) + 0.5 * math.log(6)) / 5.8
print("oracle perplexity of the generator: %.3f" % math.exp(H))
print("vocab %d, train tokens %d, test tokens %d" % (V, len(train), len(test)))
print("held-out perplexity: bigram(add-0.1) %.3f | trigram(interp) %.3f | GRU %.3f"
      % (ppl_ngram(test, 2), ppl_ngram(test, 3), ppl_gru(te)))
