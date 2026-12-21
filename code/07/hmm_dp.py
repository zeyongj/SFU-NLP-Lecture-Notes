# Viterbi, forward and backward for a small HMM, checked by brute force,
# plus a few Baum-Welch (EM) iterations. All in log space.
import itertools, math, torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
K, V = 3, 4                        # 3 hidden states, 4 observation symbols
pi = torch.tensor([0.5, 0.3, 0.2])
A = torch.tensor([[0.6, 0.3, 0.1],  # A[i, j] = P(s_t = j | s_{t-1} = i)
                  [0.2, 0.5, 0.3],
                  [0.3, 0.2, 0.5]])
B = torch.tensor([[0.5, 0.3, 0.1, 0.1],  # B[j, o] = P(o | s = j)
                  [0.1, 0.2, 0.4, 0.3],
                  [0.2, 0.2, 0.2, 0.4]])
obs = [0, 2, 3, 1, 2, 0]           # observation sequence, n = 6

def viterbi(lpi, lA, lB, obs):
    n = len(obs)
    M = lpi + lB[:, obs[0]]                    # M[j] = best log score ending in j
    back = []
    for t in range(1, n):
        cand = M[:, None] + lA                 # cand[k, j] = M[k] + log A[k, j]
        M, arg = cand.max(dim=0)               # best predecessor k for each j
        M = M + lB[:, obs[t]]
        back.append(arg)
    best = [int(M.argmax())]
    for arg in reversed(back):                 # follow back-pointers
        best.append(int(arg[best[-1]]))
    return M.max().item(), best[::-1]

def forward(lpi, lA, lB, obs):
    la = [lpi + lB[:, obs[0]]]                 # alpha_1(j) in log space
    for t in range(1, len(obs)):
        la.append(torch.logsumexp(la[-1][:, None] + lA, dim=0) + lB[:, obs[t]])
    return torch.stack(la)                     # shape (n, K)

def backward(lA, lB, obs):
    lb = [torch.zeros(K)]                      # beta_n(i) = 1
    for t in range(len(obs) - 1, 0, -1):
        lb.append(torch.logsumexp(lA + lB[:, obs[t]] + lb[-1], dim=1))
    return torch.stack(lb[::-1])

def brute(pi, A, B, obs):
    total, best, arg = 0.0, -1.0, None
    for S in itertools.product(range(K), repeat=len(obs)):
        p = pi[S[0]] * B[S[0], obs[0]]
        for t in range(1, len(obs)):
            p = p * A[S[t-1], S[t]] * B[S[t], obs[t]]
        total += p.item()
        if p.item() > best: best, arg = p.item(), list(S)
    return total, best, arg

lpi, lA, lB = pi.log(), A.log(), B.log()
vs, vpath = viterbi(lpi, lA, lB, obs)
la = forward(lpi, lA, lB, obs); lb = backward(lA, lB, obs)
total, best, bpath = brute(pi, A, B, obs)
print("brute force: P(O) = %.6e  best = %.6e  path = %s" % (total, best, bpath))
print("forward    : P(O) = %.6e" % math.exp(torch.logsumexp(la[-1], 0)))
print("backward   : P(O) = %.6e" % math.exp(torch.logsumexp(lpi + lB[:, obs[0]] + lb[0], 0)))
print("viterbi    : best = %.6e  path = %s" % (math.exp(vs), vpath))
print("alpha*beta check, every t:", torch.allclose(torch.logsumexp(la + lb, 1), torch.logsumexp(la[-1], 0).expand(len(obs))))

# Baum-Welch: start from random parameters, fit to a few sequences
data = [obs, [1, 1, 0, 2, 3, 3], [0, 0, 1, 2, 2, 3, 0]]
P = lambda x: x / x.sum(-1, keepdim=True)
lpi, lA, lB = P(torch.rand(K)).log(), P(torch.rand(K, K)).log(), P(torch.rand(K, V)).log()
for it in range(6):
    Npi, NA, NB, LL = torch.zeros(K), torch.zeros(K, K), torch.zeros(K, V), 0.0
    for o in data:
        la, lb = forward(lpi, lA, lB, o), backward(lA, lB, o)
        lZ = torch.logsumexp(la[-1], 0); LL += lZ.item()
        gamma = (la + lb - lZ).exp()                          # (n, K)
        for t in range(1, len(o)):                            # xi_t(i, j)
            NA += (la[t-1][:, None] + lA + lB[:, o[t]] + lb[t] - lZ).exp()
        Npi += gamma[0]
        for t, sym in enumerate(o): NB[:, sym] += gamma[t]
    print("EM iter %d  log-likelihood %.4f" % (it, LL))
    lpi, lA, lB = P(Npi).log(), P(NA).log(), P(NB).log()      # M-step
