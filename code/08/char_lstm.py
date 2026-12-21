# A character-level LSTM language model written from scratch (no nn.LSTM),
# trained with truncated BPTT and gradient clipping on a tiny built-in text.
import math, torch, torch.nn as nn
torch.manual_seed(0); torch.set_num_threads(1)
text = ("the cat sat on the mat. the dog sat on the log. "
        "the cat saw the dog and the dog saw the cat. ") * 8
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
V, E, H, T, Bsz = len(chars), 16, 64, 32, 16   # vocab, emb, hidden, seq len, batch

class LSTMLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, E)
        self.W = nn.Linear(E + H, 4 * H)        # all four gates in one matmul
        self.out = nn.Linear(H, V)
        with torch.no_grad():
            self.W.bias[H:2 * H].fill_(1.0)     # forget-gate bias = 1
    def forward(self, x, state=None):           # x: (B, T) integer ids
        Bn = x.shape[0]
        h, c = state if state is not None else (torch.zeros(Bn, H), torch.zeros(Bn, H))
        logits = []
        for t in range(x.shape[1]):
            z = self.W(torch.cat([self.emb(x[:, t]), h], dim=1))
            i, f, o, g = z.chunk(4, dim=1)
            i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
            c = f * c + i * g                   # additive cell update
            h = o * torch.tanh(c)
            logits.append(self.out(h))
        return torch.stack(logits, 1), (h, c)

model = LSTMLM()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
lossf = nn.CrossEntropyLoss()
print("vocab %d  params %d  uniform loss %.3f" % (V, sum(p.numel() for p in model.parameters()), math.log(V)))
for step in range(301):
    ix = torch.randint(0, len(data) - T - 1, (Bsz,))
    x = torch.stack([data[i:i + T] for i in ix]); y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    logits, _ = model(x)
    loss = lossf(logits.reshape(-1, V), y.reshape(-1))
    opt.zero_grad(); loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # clip to norm 1
    opt.step()
    if step % 50 == 0:
        print("step %3d  loss %.3f  grad-norm before clip %.2f" % (step, loss.item(), gnorm.item()))

@torch.no_grad()
def sample(prefix, n=60, temp=0.5):
    x = torch.tensor([[stoi[c] for c in prefix]])
    logits, st = model(x); out = prefix
    for _ in range(n):
        p = torch.softmax(logits[0, -1] / temp, dim=0)
        nxt = torch.multinomial(p, 1).item(); out += chars[nxt]
        logits, st = model(torch.tensor([[nxt]]), st)
    return out
print("sample:", repr(sample("the ")))
