# 2-layer MLP on XOR: manual backprop, checked against autograd, then trained.
import torch
torch.manual_seed(0); torch.set_num_threads(1)
X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])
d_in, d_h, n = 2, 4, X.shape[0]

def init(fan_in, fan_out):
    # Xavier/Glorot uniform: U(-a, a), a = sqrt(6 / (fan_in + fan_out))
    a = (6.0 / (fan_in + fan_out)) ** 0.5
    return (torch.rand(fan_in, fan_out) * 2 - 1) * a

W1, b1 = init(d_in, d_h), torch.zeros(d_h)
W2, b2 = init(d_h, 1), torch.zeros(1)

def forward(W1, b1, W2, b2):
    z1 = X @ W1 + b1          # (n, d_h)
    h = torch.tanh(z1)        # hidden layer
    z2 = h @ W2 + b2          # (n, 1) logits
    p = torch.sigmoid(z2)
    loss = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()
    return z1, h, p, loss

def manual_grads(W1, b1, W2, b2):
    z1, h, p, loss = forward(W1, b1, W2, b2)
    dz2 = (p - y) / n                 # dL/dz2: error, averaged over batch
    dW2 = h.T @ dz2                   # (d_h, 1)
    db2 = dz2.sum(0)
    dh = dz2 @ W2.T                   # (n, d_h)
    dz1 = dh * (1 - h ** 2)           # tanh'(z) = 1 - tanh(z)^2
    dW1 = X.T @ dz1
    db1 = dz1.sum(0)
    return loss, [dW1, db1, dW2, db2]

# 1) gradient check against autograd at the initial point
params = [t.clone().requires_grad_(True) for t in (W1, b1, W2, b2)]
_, _, _, loss_ag = forward(*params)
loss_ag.backward()
_, g_manual = manual_grads(W1, b1, W2, b2)
err = max((g - p.grad).abs().max().item() for g, p in zip(g_manual, params))
print("max |manual - autograd| = %.2e" % err)

# 2) train with the manual gradients (full-batch gradient descent)
lr = 1.0
for step in range(2001):
    loss, (dW1, db1, dW2, db2) = manual_grads(W1, b1, W2, b2)
    W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
    if step % 500 == 0:
        print("step %4d  loss %.4f" % (step, loss.item()))
_, _, p, _ = forward(W1, b1, W2, b2)
print("predictions:", [round(v, 3) for v in p.squeeze(1).tolist()])
