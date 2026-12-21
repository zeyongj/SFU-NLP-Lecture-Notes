import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

class CausalSelfAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        assert d % h == 0
        self.h, self.dk = h, d // h
        self.qkv = nn.Linear(d, 3 * d)    # W_Q, W_K, W_V in one matrix
        self.out = nn.Linear(d, d)        # W_O

    def forward(self, x):                 # x: (B, n, d)
        B, n, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        # (B, n, d) -> (B, h, n, dk)
        q, k, v = [t.view(B, n, self.h, self.dk).transpose(1, 2) for t in (q, k, v)]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)   # (B, h, n, n)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))        # hide the future
        att = F.softmax(scores, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, n, d)          # concat heads
        return self.out(y)

class DecoderBlock(nn.Module):
    def __init__(self, d, h, ff_mult=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, h)
        self.ffn = nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(),
                                 nn.Linear(ff_mult * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))    # pre-norm residual 1
        x = x + self.ffn(self.ln2(x))     # pre-norm residual 2
        return x

if __name__ == "__main__":
    B, n, d, h = 2, 6, 32, 4
    block = DecoderBlock(d, h).eval()
    x = torch.randn(B, n, d)
    y = block(x)
    print("input shape :", tuple(x.shape))
    print("output shape:", tuple(y.shape))
    n_params = sum(p.numel() for p in block.parameters())
    print("parameters  :", n_params, "(formula 12d^2+13d =", 12 * d * d + 13 * d, ")")

    # Causality test 1: change only the last token; outputs at positions < n-1 must not move.
    x2 = x.clone()
    x2[:, -1] = torch.randn(B, d)
    y2 = block(x2)
    diff_past = (y2[:, :-1] - y[:, :-1]).abs().max().item()
    diff_last = (y2[:, -1] - y[:, -1]).abs().max().item()
    print("max change at positions 0..n-2:", f"{diff_past:.2e}")
    print("max change at position n-1    :", f"{diff_last:.2e}")

    # Causality test 2: Jacobian d y_t / d x_s must be zero for s > t.
    xg = x[:1].clone().requires_grad_(True)
    J = torch.zeros(n, n)
    for t in range(n):
        g, = torch.autograd.grad(block(xg)[0, t].sum(), xg)
        J[t] = g[0].abs().sum(-1)
    print("dependency pattern (1 = output t depends on input s):")
    print((J > 1e-12).int())
    assert diff_past < 1e-6 and torch.all(torch.triu(J, 1) == 0)
    print("causal mask test passed")
