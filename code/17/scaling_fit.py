# Fit scaling laws to synthetic data and compute a Chinchilla-style optimum.
import math, torch
torch.manual_seed(0)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)              # the fit is ill-conditioned: use fp64

# ---- Part 1: a pure power law L = (Nc / N)^alpha is a straight line in log-log space.
N = torch.logspace(7, 10, 12)                       # 1e7 .. 1e10 parameters
alpha_true, Nc = 0.076, 8.8e13
L = (Nc / N) ** alpha_true * torch.exp(0.01 * torch.randn(12))   # 1% multiplicative noise
X = torch.stack([torch.ones(12), N.log()], 1)       # log L = alpha*log Nc - alpha*log N
w = torch.linalg.lstsq(X, L.log()[:, None]).solution.squeeze()
print("part 1: fitted alpha = %.4f (true %.3f)" % (-w[1], alpha_true))

# ---- Part 2: fit L(N, D) = E + A/N^a + B/D^b on a grid of small runs.
TRUE = dict(E=1.69, A=406.4, B=410.7, a=0.34, b=0.28)   # synthetic ground truth
def law(N, D, E, A, B, a, b):
    return E + A / N ** a + B / D ** b
Ns = torch.logspace(7, 9, 6)                        # 10M .. 1B params
Ds = torch.logspace(9, 11, 6)                       # 1B .. 100B tokens
NN, DD = torch.meshgrid(Ns, Ds, indexing="ij")
NN, DD = NN.flatten(), DD.flatten()
obs = law(NN, DD, **TRUE) * torch.exp(0.005 * torch.randn(NN.numel()))

# parameters in log form so they stay positive; several starts, keep the best.
def fit(init):
    p = torch.tensor(init, requires_grad=True)
    opt = torch.optim.LBFGS([p], lr=1, max_iter=1000, tolerance_grad=1e-12,
                            tolerance_change=1e-15, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.huber_loss(law(NN, DD, *p.exp()).log(), obs.log(), delta=1e-3)
        loss.backward()
        return loss
    opt.step(closure)
    return closure().item(), p.detach()
starts = [[e, la, lb, math.log(x), math.log(y)] for e in (0.0, 0.5) for la in (3.0, 6.0)
          for lb in (3.0, 6.0) for x in (0.2, 0.5) for y in (0.2, 0.5)]
best_loss, p = min((fit(s0) for s0 in starts), key=lambda t: t[0])
E, A, B, a, b = [v.item() for v in p.exp()]
print("part 2: fit E=%.3f A=%.1f B=%.1f a=%.3f b=%.3f" % (E, A, B, a, b))

# ---- Part 3: compute-optimal N, D for a budget C, with C = 6 N D.
def optimum(C, E, A, B, a, b):                      # closed form from Lagrange multipliers
    G = (a * A / (b * B)) ** (1 / (a + b))
    N_opt = G * (C / 6) ** (b / (a + b))
    return N_opt, C / (6 * N_opt)
for C in [1e21, 1e23, 1e25]:
    n_tr, d_tr = optimum(C, **TRUE)
    n_cf, d_cf = optimum(C, E, A, B, a, b)
    grid = torch.logspace(7, 13, 20001, dtype=torch.float64)   # brute-force check
    Lg = law(grid, C / (6 * grid), E, A, B, a, b)
    n_bf = grid[Lg.argmin()].item()
    print("C=%.0e: N*=%.2e D*=%.2e D/N=%.1f | grid N*=%.2e | true N*=%.2e D/N=%.1f"
          % (C, n_cf, d_cf, d_cf / n_cf, n_bf, n_tr, d_tr / n_tr))
