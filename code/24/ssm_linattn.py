import math, torch, torch.nn.functional as F

torch.manual_seed(0); torch.set_default_dtype(torch.float64)

# ---------- (a) S4-style diagonal SSM: ZOH discretization, recurrence vs convolution ----------
N, L, dt = 4, 64, 0.1
A = -torch.rand(N) - 0.5                  # continuous diagonal A, stable (negative real)
Bc, C = torch.randn(N), torch.randn(N)
Ab = torch.exp(dt * A)                    # A_bar = exp(dt A)
Bb = (Ab - 1.0) / A * Bc                  # B_bar = A^{-1}(exp(dt A) - I) B  (diagonal case)
x = torch.randn(L)

h, y_rec = torch.zeros(N), []
for t in range(L):                        # recurrent mode: O(L N), constant memory
    h = Ab * h + Bb * x[t]
    y_rec.append((C * h).sum())
y_rec = torch.stack(y_rec)

K = torch.stack([(C * Ab ** k * Bb).sum() for k in range(L)])   # kernel K_k = C A_bar^k B_bar
y_conv = torch.stack([(K[:t + 1].flip(0) * x[:t + 1]).sum() for t in range(L)])
n_fft = 2 * L                                                    # zero-pad: linear, not circular
y_fft = torch.fft.irfft(torch.fft.rfft(K, n_fft) * torch.fft.rfft(x, n_fft), n_fft)[:L]
print("(a) max|rec - conv| = %.2e, max|rec - fft| = %.2e"
      % ((y_rec - y_conv).abs().max(), (y_rec - y_fft).abs().max()))

# sanity check of ZOH: integrate dh/dt = A h + B x with tiny Euler steps, x held constant
h_ode, sub = torch.zeros(N), 10000
for t in range(5):
    for _ in range(sub):
        h_ode = h_ode + (dt / sub) * (A * h_ode + Bc * x[t])
print("    ZOH vs fine ODE integration after 5 steps: %.2e"
      % ((C * h_ode).sum() - y_rec[4]).abs())

# ---------- (b) selective scan h_t = a_t * h_{t-1} + b_t as a parallel prefix scan ----------
a, b = torch.rand(L, N), torch.randn(L, N)          # input-dependent a_t, b_t (as in Mamba)
h, h_seq = torch.zeros(N), []
for t in range(L):
    h = a[t] * h + b[t]; h_seq.append(h)
h_seq = torch.stack(h_seq)
# Hillis-Steele scan with the associative operator (a1,b1)o(a2,b2) = (a1*a2, a2*b1 + b2)
P, Q, step = a.clone(), b.clone(), 1
while step < L:                                     # log2(L) rounds, each fully parallel
    P_prev = torch.cat([torch.ones(step, N), P[:-step]])
    Q_prev = torch.cat([torch.zeros(step, N), Q[:-step]])
    P, Q = P_prev * P, P * Q_prev + Q
    step *= 2
print("(b) max|sequential - parallel scan| = %.2e  (%d rounds for L=%d)"
      % ((h_seq - Q).abs().max(), math.ceil(math.log2(L)), L))

# ---------- (c) causal linear attention: parallel form vs recurrent (RNN) form ----------
T, d, dv = 32, 8, 6
q, k, v = torch.randn(T, d), torch.randn(T, d), torch.randn(T, dv)
phi = lambda z: F.elu(z) + 1.0                      # positive feature map (Katharopoulos et al.)
Aq = phi(q) @ phi(k).t()                            # (T, T)
Aq = Aq * torch.tril(torch.ones(T, T))              # causal mask
out_par = (Aq @ v) / Aq.sum(1, keepdim=True)        # O(T^2 d)
S, z, out_rec = torch.zeros(d, dv), torch.zeros(d), []
for t in range(T):                                  # O(T d dv), state size d*dv
    S = S + torch.outer(phi(k[t]), v[t]); z = z + phi(k[t])
    out_rec.append(phi(q[t]) @ S / (phi(q[t]) @ z))
print("(c) max|parallel - recurrent| = %.2e" % (out_par - torch.stack(out_rec)).abs().max())

# ---------- (d) symmetric absmax int8 quantization ----------
w = torch.randn(4096)
s = w.abs().max() / 127                             # scale
w_hat = torch.clamp(torch.round(w / s), -127, 127) * s
print("(d) scale %.4f, max err %.4f <= s/2 = %.4f, RMS err %.4f vs s/sqrt(12) = %.4f"
      % (s, (w - w_hat).abs().max(), s / 2, (w - w_hat).pow(2).mean().sqrt(), s / math.sqrt(12)))
w[0] = 40.0                                         # one outlier blows up the scale
s2 = w.abs().max() / 127
w_hat2 = torch.clamp(torch.round(w / s2), -127, 127) * s2
print("    with one outlier: scale %.4f, RMS err %.4f" % (s2, (w - w_hat2).pow(2).mean().sqrt()))
