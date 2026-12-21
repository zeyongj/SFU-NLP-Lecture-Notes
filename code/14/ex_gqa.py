import torch
import torch.nn.functional as F
torch.manual_seed(0)
def gqa(q, k, v):
    # q: (B, Hq, T, dh); k, v: (B, Hkv, T, dh) with Hq % Hkv == 0
    rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(rep, dim=1)      # each KV head serves `rep` query heads
    v = v.repeat_interleave(rep, dim=1)
    att = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    T = q.shape[2]
    mask = torch.ones(T, T, dtype=torch.bool).triu(1)
    att = att.masked_fill(mask, float("-inf")).softmax(-1)
    return att @ v
B,H,T,dh=2,8,5,16
q=torch.randn(B,H,T,dh); k=torch.randn(B,H,T,dh); v=torch.randn(B,H,T,dh)
ref=F.scaled_dot_product_attention(q,k,v,is_causal=True)
print((gqa(q,k,v)-ref).abs().max().item())
k2=torch.randn(B,2,T,dh); v2=torch.randn(B,2,T,dh)
print(gqa(q,k2,v2).shape)
