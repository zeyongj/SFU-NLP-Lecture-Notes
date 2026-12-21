import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

def rope(x, pos, base=10000.0):
    """Rotate pairs (x[2i], x[2i+1]) by angle pos * base^(-2i/d). x: (..., T, d)."""
    d = x.shape[-1]
    inv_freq = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)   # (d/2,)
    ang = pos.to(torch.float64)[:, None] * inv_freq[None, :]                # (T, d/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g

class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)
    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

# Test 1: after RoPE, q . k depends only on the offset m - n.
d = 64
q = torch.randn(d, dtype=torch.float64)
k = torch.randn(d, dtype=torch.float64)
def score(m, n):
    qm = rope(q[None, :], torch.tensor([m]))[0]
    kn = rope(k[None, :], torch.tensor([n]))[0]
    return (qm @ kn).item()
for m, n in [(5, 2), (103, 100), (1003, 1000)]:
    print("m=%4d n=%4d  m-n=%d  score=%.10f" % (m, n, m - n, score(m, n)))
print("offset 3 vs offset 4:", round(score(7, 4), 6), round(score(8, 4), 6))
x = torch.randn(10, d, dtype=torch.float64)
print("RoPE keeps norms:", torch.allclose(rope(x, torch.arange(10)).norm(dim=-1), x.norm(dim=-1)))

# Test 2: long-range decay of the score for q = k = all-ones vector.
ones = torch.ones(d, dtype=torch.float64)
for dist in [0, 1, 4, 16, 64, 256]:
    s = (rope(ones[None], torch.tensor([dist]))[0] @ ones).item()
    print("distance %3d  score(ones, ones) = %7.3f" % (dist, s))

# Test 3: RMSNorm output has root-mean-square 1 (gain g = 1).
h = 5.0 * torch.randn(4, d)
print("RMS after RMSNorm:", RMSNorm(d)(h).pow(2).mean(-1).sqrt().detach().numpy().round(4))

# Test 4: SwiGLU with hidden = 8d/3 has the same parameter count as a 4d ReLU MLP.
d_model = 96
swiglu = SwiGLU(d_model, 8 * d_model // 3)
relu_mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model, bias=False), nn.ReLU(),
                         nn.Linear(4 * d_model, d_model, bias=False))
count = lambda m: sum(p.numel() for p in m.parameters())
print("params SwiGLU(8d/3) =", count(swiglu), " ReLU MLP(4d) =", count(relu_mlp))
print("SwiGLU output shape:", tuple(swiglu(torch.randn(2, 5, d_model)).shape))
