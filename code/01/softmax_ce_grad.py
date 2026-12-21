# Softmax + cross-entropy: manual gradient vs. torch.autograd, plus
# numerically stable log-sum-exp and the identity KL = CE - H.
import torch

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

def logsumexp_naive(z):
    return torch.log(torch.exp(z).sum(dim=-1))

def logsumexp_stable(z):
    m = z.max(dim=-1, keepdim=True).values        # shift by the max
    return m.squeeze(-1) + torch.log(torch.exp(z - m).sum(dim=-1))

def log_softmax(z):
    return z - logsumexp_stable(z).unsqueeze(-1)

def ce_loss(W, b, X, y):
    # mean negative log-likelihood of a softmax-regression model
    z = X @ W.T + b                               # (B, C) logits
    return -log_softmax(z)[torch.arange(len(y)), y].mean()

def manual_grads(W, b, X, y):
    B, C = X.shape[0], W.shape[0]
    p = torch.exp(log_softmax(X @ W.T + b))       # probabilities
    Y = torch.nn.functional.one_hot(y, C).to(p.dtype)
    G = (p - Y) / B                               # dL/dz = (p - y) / B
    return G.T @ X, G.sum(dim=0), G @ W           # dL/dW, dL/db, dL/dX

B, D, C = 8, 5, 4
X = torch.randn(B, D, requires_grad=True)
W = torch.randn(C, D, requires_grad=True)
b = torch.randn(C, requires_grad=True)
y = torch.randint(0, C, (B,))

loss = ce_loss(W, b, X, y)
loss.backward()
gW, gb, gX = manual_grads(W.detach(), b.detach(), X.detach(), y)
print("loss            = %.6f" % loss.item())
print("max |dW diff|   = %.2e" % (gW - W.grad).abs().max().item())
print("max |db diff|   = %.2e" % (gb - b.grad).abs().max().item())
print("max |dX diff|   = %.2e" % (gX - X.grad).abs().max().item())

# finite-difference check of the whole function (central differences)
ok = torch.autograd.gradcheck(lambda W_, b_: ce_loss(W_, b_, X.detach(), y),
                              (W.detach().clone().requires_grad_(),
                               b.detach().clone().requires_grad_()))
print("gradcheck passed:", ok)

# softmax Jacobian: diag(p) - p p^T, checked against autograd
z = torch.tensor([2.0, 1.0, 0.0])
p = torch.softmax(z, dim=0)
J_manual = torch.diag(p) - torch.outer(p, p)
J_auto = torch.autograd.functional.jacobian(lambda t: torch.softmax(t, 0), z)
print("softmax(2,1,0)  =", [round(v, 4) for v in p.tolist()])
print("max |J diff|    = %.2e" % (J_manual - J_auto).abs().max().item())
print("row sums of J   =", [round(v, 12) + 0.0 for v in J_manual.sum(1).tolist()])

# log-sum-exp: naive overflows, stable does not (float32 to make it visible)
big = torch.tensor([1000.0, 1000.0], dtype=torch.float32)
print("naive LSE       =", logsumexp_naive(big).item())
print("stable LSE      = %.6f (1000 + ln 2 = %.6f)"
      % (logsumexp_stable(big).item(), 1000 + torch.log(torch.tensor(2.0)).item()))

# KL(p||q) = H(p,q) - H(p) >= 0, in bits
pp = torch.tensor([0.5, 0.5]); qq = torch.tensor([0.25, 0.75])
H = -(pp * torch.log2(pp)).sum(); CE = -(pp * torch.log2(qq)).sum()
KL = (pp * torch.log2(pp / qq)).sum()
print("H=%.5f CE=%.5f KL=%.5f CE-H=%.5f" % (H, CE, KL, CE - H))
