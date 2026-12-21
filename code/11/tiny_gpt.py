import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)   # small model: one thread is fastest
text = ("the cat sat on the mat. the dog sat on the log. "
        "a cat and a dog met on the mat. the dog ran to the log and the cat ran too. ") * 40
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
V, n_ctx, d, h, L = len(chars), 32, 64, 4, 2

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        n = x.size(1)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)   # True = blocked
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.ffn(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(n_ctx, d)          # learned positions, as in GPT-2
        self.blocks = nn.Sequential(*[Block() for _ in range(L)])
        self.ln_f = nn.LayerNorm(d)
        nn.init.normal_(self.tok.weight, std=0.02)   # GPT-2 style small init
        nn.init.normal_(self.pos.weight, std=0.02)
    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        x = self.ln_f(self.blocks(x))
        return x @ self.tok.weight.T               # tied output embedding

def batch(bs=32):
    i = torch.randint(len(data) - n_ctx - 1, (bs,))
    x = torch.stack([data[j:j + n_ctx] for j in i])
    y = torch.stack([data[j + 1:j + n_ctx + 1] for j in i])   # shift by one
    return x, y

@torch.no_grad()
def sample(model, prompt, steps=60):
    idx = torch.tensor([[stoi[c] for c in prompt]])
    for _ in range(steps):
        logits = model(idx[:, -n_ctx:])[:, -1]
        nxt = torch.multinomial(F.softmax(logits / 0.8, -1), 1)
        idx = torch.cat([idx, nxt], 1)
    return "".join(chars[i] for i in idx[0].tolist())

model = TinyGPT()
N = sum(p.numel() for p in model.parameters())
print(f"vocab={V} params={N} uniform-guess loss=ln(V)={math.log(V):.3f}")
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
t0 = time.time()
for step in range(301):
    x, y = batch()
    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.3f}", flush=True)
tokens_seen = 301 * 32 * n_ctx
print(f"time {time.time() - t0:.1f}s, tokens seen {tokens_seen}, "
      f"approx train FLOPs 6ND = {6 * N * tokens_seen:.2e}")
model.eval()
print("sample:", repr(sample(model, "the ")))
