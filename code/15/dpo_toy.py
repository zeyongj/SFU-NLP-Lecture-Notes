import torch
import torch.nn.functional as F

torch.manual_seed(0)
K, beta = 4, 0.5                                   # 4 candidate responses to one prompt
r_true = torch.tensor([2.0, 1.0, 0.0, -1.0])       # hidden "human" reward (unknown to learner)
ref_logits = torch.tensor([0.0, 0.5, 1.0, 0.5])    # reference (SFT) policy prefers response 2
logp_ref = F.log_softmax(ref_logits, -1)

# Preference data: all ordered pairs (i, j), weighted by the Bradley-Terry
# probability that a labeler prefers i over j. This is the expected DPO loss.
pairs = [(i, j) for i in range(K) for j in range(K) if i != j]
w = torch.tensor([torch.sigmoid(r_true[i] - r_true[j]).item() for i, j in pairs])
win = torch.tensor([i for i, _ in pairs]); lose = torch.tensor([j for _, j in pairs])

def dpo_loss(logits):
    logp = F.log_softmax(logits, -1)
    h = logp - logp_ref                            # log pi / pi_ref per response
    margin = beta * (h[win] - h[lose])
    return -(w * F.logsigmoid(margin)).sum() / w.sum()

logits = ref_logits.clone().requires_grad_(True)   # policy starts at the reference
opt = torch.optim.Adam([logits], lr=0.05)
for step in range(2001):
    loss = dpo_loss(logits)
    if step in (0, 50, 200, 500, 2000):
        p = F.softmax(logits, -1).detach()
        print("step %4d  loss %.4f  pi =" % (step, loss.item()), p.numpy().round(3))
    opt.zero_grad(); loss.backward(); opt.step()

# Theory: the optimum is pi* proportional to pi_ref * exp(r / beta).
pi_star = F.softmax(logp_ref + r_true / beta, -1)
print("closed-form pi* =", pi_star.numpy().round(3))
implied = beta * (F.log_softmax(logits, -1) - logp_ref).detach()
print("implied reward (centered):", (implied - implied.mean()).numpy().round(3))
print("true reward    (centered):", (r_true - r_true.mean()).numpy().round(3))
