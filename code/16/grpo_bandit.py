# REINFORCE vs. leave-one-out baseline vs. GRPO-style group normalization
# on a toy "answer a question" bandit with a verifiable 0/1 reward.
import torch

torch.manual_seed(0)
torch.set_num_threads(1)                       # tiny tensors: avoid thread overhead
Q, K, G = 16, 8, 8          # questions, candidate answers per question, samples per question
correct = torch.randint(0, K, (Q,))            # index of the right answer (the "verifier")
init = 1.5 * torch.randn(Q, K)                 # random initial logits -> varied difficulty

def reward(q, a, c):           # verifiable reward: 1 if right, plus a constant c
    return (a == correct[q]).float() + c   # (c = e.g. a format bonus every answer gets)

def estimate_grad(theta, method, c=0.0):
    """One stochastic policy-gradient estimate (gradient of J, to be ascended)."""
    theta = theta.detach().requires_grad_(True)
    logp_all = torch.log_softmax(theta, dim=1)                     # (Q, K)
    a = torch.multinomial(logp_all.exp().detach(), G, replacement=True)  # (Q, G)
    r = reward(torch.arange(Q)[:, None], a, c)                      # (Q, G)
    if method == "reinforce":
        adv = r
    elif method == "rloo":                                         # leave-one-out baseline
        adv = r - (r.sum(1, keepdim=True) - r) / (G - 1)
    elif method == "grpo":                                         # (r - mean) / (std + eps)
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
    logp = logp_all.gather(1, a)                                   # log pi(a_i | q)
    obj = (adv.detach() * logp).mean(1).sum()                      # average over the group
    obj.backward()
    return theta.grad.clone(), r.mean().item()

def exact_grad(theta):
    theta = theta.detach().requires_grad_(True)
    p = torch.softmax(theta, 1)
    J = p[torch.arange(Q), correct].sum()                          # expected reward, summed
    J.backward()
    return theta.grad.clone()

# 1) Estimator quality at the initial policy (many independent draws).
g_true = exact_grad(init).flatten()
print("expected accuracy at init: %.3f" % torch.softmax(init, 1)[torch.arange(Q), correct].mean())
for c in [0.0, 1.0]:
  for m in ["reinforce", "rloo", "grpo"]:
    gs = torch.stack([estimate_grad(init, m, c)[0].flatten() for _ in range(2000)])
    bias = (gs.mean(0) - g_true).norm() / g_true.norm()
    var = gs.var(0).sum()                                          # trace of covariance
    cos = torch.nn.functional.cosine_similarity(gs, g_true[None], dim=1).mean()
    print("c=%.0f %-9s rel.bias=%.3f total var=%.4f mean cos=%.3f" % (c, m, bias, var, cos))

# 2) Learning curves with plain gradient ascent, same lr and sample budget.
for c, m in [(0.0, "reinforce"), (1.0, "reinforce"), (1.0, "rloo"), (1.0, "grpo")]:
    torch.manual_seed(1)
    theta, lr, curve = init.clone(), 0.5, []
    for step in range(301):
        if step % 50 == 0:
            acc = torch.softmax(theta, 1)[torch.arange(Q), correct].mean().item()
            curve.append("%.2f" % acc)
        g, _ = estimate_grad(theta, m, c)
        theta = theta + lr * g
    print("c=%.0f %-9s acc at steps 0,50,...,300: %s" % (c, m, " ".join(curve)))
