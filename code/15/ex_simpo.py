import torch
import torch.nn.functional as F
torch.manual_seed(0)
def seq_logp(logits, labels, mask):
    # logits: (B, T, V); labels, mask: (B, T); mask = 1 on response tokens
    lp = torch.gather(F.log_softmax(logits, -1), 2, labels[..., None])[..., 0]
    return (lp * mask).sum(-1), mask.sum(-1)
def dpo_loss(pw, pl, rw, rl, beta=0.1):
    return -F.logsigmoid(beta * ((pw - rw) - (pl - rl))).mean()
def simpo_loss(pw, nw, pl, nl, beta=2.0, gamma=1.0):
    return -F.logsigmoid(beta * (pw / nw - pl / nl) - gamma).mean()
B,T,V=3,6,11
lw=torch.randn(B,T,V,requires_grad=True); ll=torch.randn(B,T,V,requires_grad=True)
yw=torch.randint(V,(B,T)); yl=torch.randint(V,(B,T)); mw=torch.ones(B,T); ml=torch.ones(B,T); ml[:,4:]=0
pw,nw=seq_logp(lw,yw,mw); pl,nl=seq_logp(ll,yl,ml)
L=simpo_loss(pw,nw,pl,nl); L.backward(); print(L.item(), nl)
print(dpo_loss(pw.detach(),pl.detach(),pw.detach(),pl.detach()).item())
