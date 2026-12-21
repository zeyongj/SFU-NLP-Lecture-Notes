import torch
import torch.nn as nn

torch.manual_seed(0)

class LoRALinear(nn.Module):
    """Wrap a frozen nn.Linear: y = x W^T + b + (alpha/r) * x A^T B^T."""
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)              # freeze W and b
        d_out, d_in = base.weight.shape
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.randn(r, d_in) / d_in ** 0.5)  # random init
        self.B = nn.Parameter(torch.zeros(d_out, r))               # zero init
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if not self.merged:
            y = y + self.scale * (x @ self.A.t()) @ self.B.t()
        return y

    @torch.no_grad()
    def merge(self):
        # fold the low-rank update into W: no extra cost at inference
        self.base.weight += self.scale * self.B @ self.A
        self.merged = True

# Toy task: a "pretrained" layer W0; the new task needs W0 + a rank-2 change.
d_in, d_out, n = 64, 32, 512
base = nn.Linear(d_in, d_out)
W_task = base.weight.detach() + 0.5 * torch.randn(d_out, 2) @ torch.randn(2, d_in) / 8
X = torch.randn(n, d_in)
Y = X @ W_task.t() + base.bias.detach()

model = LoRALinear(base, r=4, alpha=8.0)
trainable = [name for name, p in model.named_parameters() if p.requires_grad]
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all = sum(p.numel() for p in model.parameters())
print("trainable tensors:", trainable)
print("trainable params: %d of %d (%.1f%%)" % (n_train, n_all, 100 * n_train / n_all))

W_before = model.base.weight.detach().clone()
opt = torch.optim.Adam([model.A, model.B], lr=1e-2)
for step in range(301):
    loss = ((model(X) - Y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 25, 50, 100, 300):
        print("step %3d  mse %.2e" % (step, loss.item()))

print("frozen W unchanged during training:", torch.equal(W_before, model.base.weight))
delta = (model.scale * model.B @ model.A).detach()
print("singular values of learned update:", [round(s, 3) for s in torch.linalg.svdvals(delta)[:5].tolist()])

x_test = torch.randn(8, d_in)
with torch.no_grad():
    y_unmerged = model(x_test)
    model.merge()
    y_merged = model(x_test)
print("max |merged - unmerged| = %.2e" % (y_merged - y_unmerged).abs().max().item())
