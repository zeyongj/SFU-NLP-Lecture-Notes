import math, random
from collections import Counter
import torch, torch.nn.functional as F

random.seed(0); torch.manual_seed(0); torch.set_num_threads(1)
# Toy world: 40 "concepts", each with a document word and a query synonym.
pairs = [("car", "automobile"), ("buy", "purchase"), ("big", "large"), ("doctor", "physician"),
         ("film", "movie"), ("fast", "quick"), ("child", "kid"), ("start", "begin"),
         ("help", "assist"), ("house", "home"), ("job", "work"), ("shop", "store"),
         ("road", "street"), ("smart", "clever"), ("sick", "ill"), ("rich", "wealthy"),
         ("cash", "money"), ("trip", "journey"), ("idea", "notion"), ("error", "mistake")]
pairs += [("topic%d" % i, "subject%d" % i) for i in range(20)]
filler = ["the", "a", "of", "and", "to", "in", "is", "for", "on", "with"]

def make_doc():
    cs = random.sample(range(len(pairs)), 3)
    return cs, [pairs[c][0] for c in cs] + random.sample(filler, 4)
def make_query(cs):  # two concepts of the doc; each word is a synonym with prob 0.7
    return [pairs[c][1] if random.random() < 0.7 else pairs[c][0] for c in random.sample(cs, 2)]

train = [make_doc() for _ in range(2000)]
docs = [make_doc() for _ in range(200)]                 # held-out search corpus
tests = [(make_query(cs), i) for i, (cs, _) in enumerate(docs)]

class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.N, self.avg = len(corpus), sum(map(len, corpus)) / len(corpus)
        self.df = Counter(t for d in corpus for t in set(d))
        self.tfs, self.lens, self.k1, self.b = [Counter(d) for d in corpus], [len(d) for d in corpus], k1, b
    def idf(self, t):
        return math.log(1 + (self.N - self.df[t] + 0.5) / (self.df[t] + 0.5))
    def __call__(self, q):
        out = torch.zeros(self.N)
        for j, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[j] / self.avg)
            out[j] = sum(self.idf(t) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if tf[t])
        return out

def mrr(score_fn):   # mean reciprocal rank of the gold doc; ties get the average rank
    rr = []
    for q, gold in tests:
        s = score_fn(q)
        higher, ties = int((s > s[gold]).sum()), int((s == s[gold]).sum())
        rr.append(1.0 / (higher + (ties + 1) / 2))
    return sum(rr) / len(rr)

vocab = {w: i for i, w in enumerate(sorted({w for p in pairs for w in p} | set(filler)))}
ids = lambda ws: torch.tensor([vocab[w] for w in ws])
class Encoder(torch.nn.Module):          # bag-of-words encoder, shared by query and doc
    def __init__(self, V, d=32):
        super().__init__(); self.emb = torch.nn.EmbeddingBag(V, d, mode="mean")
        self.proj = torch.nn.Linear(d, d)
    def forward(self, batch):            # batch: list of word lists
        flat = torch.cat([ids(x) for x in batch])
        offs = torch.tensor([0] + [len(x) for x in batch[:-1]]).cumsum(0)
        return F.normalize(self.proj(self.emb(flat, offs)), dim=-1)

enc, tau, B = Encoder(len(vocab)), 0.05, 64
opt = torch.optim.Adam(enc.parameters(), lr=1e-2)
for step in range(300):
    batch = random.sample(train, B)
    q = enc([make_query(cs) for cs, _ in batch]); d = enc([w for _, w in batch])
    logits = q @ d.T / tau                       # row i: positive at column i
    loss = F.cross_entropy(logits, torch.arange(B))  # in-batch InfoNCE
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0 or step == 299:
        print("step %3d  InfoNCE loss %.3f" % (step, loss.item()))

with torch.no_grad():
    D = enc([w for _, w in docs])
    dense = lambda q: (enc([q]) @ D.T)[0]
    bm25 = BM25([w for _, w in docs])
    miss = sum(not set(q) & set(docs[g][1]) for q, g in tests) / len(tests)
    print("queries sharing no word with their gold doc: %.2f" % miss)
    print("MRR  BM25   = %.3f" % mrr(bm25))
    print("MRR  dense  = %.3f" % mrr(dense))
    print("MRR  hybrid = %.3f" % mrr(lambda q: dense(q) + 0.1 * bm25(q)))
