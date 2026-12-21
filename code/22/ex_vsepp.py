import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0); torch.set_num_threads(1)
# Synthetic "world": a hidden concept z (8-dim) is seen by two noisy sensors.
D_Z, D_IMG, D_TXT, D_EMB, N_TR, N_TE = 8, 32, 24, 16, 2000, 500
A_img, A_txt = torch.randn(D_Z, D_IMG), torch.randn(D_Z, D_TXT)

def make_pairs(n):
    z = torch.randn(n, D_Z)
    img = torch.tanh(z @ A_img) + 0.3 * torch.randn(n, D_IMG)   # "image features"
    txt = torch.tanh(z @ A_txt) + 0.3 * torch.randn(n, D_TXT)   # "caption features"
    return z, img, txt

z_tr, img_tr, txt_tr = make_pairs(N_TR)
z_te, img_te, txt_te = make_pairs(N_TE)

def mlp(d_in):
    return nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, D_EMB))

f_img, f_txt = mlp(D_IMG), mlp(D_TXT)
log_scale = nn.Parameter(torch.tensor(2.659))   # log(1/0.07), as in CLIP

def embed(img, txt):
    return F.normalize(f_img(img), dim=-1), F.normalize(f_txt(txt), dim=-1)

def clip_loss(u, v):
    logits = log_scale.exp() * u @ v.t()        # (B, B) cosine sims / temperature
    target = torch.arange(u.shape[0])           # positives on the diagonal
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))

def vsepp_loss(u, v, margin=0.2):
    s = u @ v.t()
    pos = s.diag()
    neg = s - 1e9 * torch.eye(len(s))
    l_i2t = (margin - pos + neg.max(dim=1).values).clamp(min=0)
    l_t2i = (margin - pos + neg.max(dim=0).values).clamp(min=0)
    return (l_i2t + l_t2i).mean()

@torch.no_grad()
def recall_at_1(img, txt):
    u, v = embed(img, txt)
    pred = (u @ v.t()).argmax(dim=1)            # image -> text retrieval
    return (pred == torch.arange(len(img))).float().mean().item()

@torch.no_grad()
def zero_shot(img, z, n_cls=4):
    # classes = sign pattern of the first two latent coordinates
    labels = (z[:, 0] > 0).long() * 2 + (z[:, 1] > 0).long()
    protos = torch.zeros(n_cls, D_Z)
    for c in range(n_cls):                      # one "prompt" per class:
        protos[c, 0] = 1.0 if c >= 2 else -1.0  # a caption of the class centre
        protos[c, 1] = 1.0 if c % 2 == 1 else -1.0
    prompt_txt = torch.tanh(protos @ A_txt)
    u, v = embed(img, prompt_txt)
    return ((u @ v.t()).argmax(1) == labels).float().mean().item()

print("before: recall@1 = %.3f (chance %.3f), zero-shot acc = %.3f"
      % (recall_at_1(img_te, txt_te), 1 / N_TE, zero_shot(img_te, z_te)))
opt = torch.optim.Adam(list(f_img.parameters()) + list(f_txt.parameters()) + [log_scale], lr=3e-3)
B = 256
for epoch in range(60):
    perm = torch.randperm(N_TR)
    for i in range(0, N_TR, B):
        idx = perm[i:i + B]
        loss = vsepp_loss(*embed(img_tr[idx], txt_tr[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            log_scale.clamp_(max=4.6052)        # cap 1/T at 100, as in CLIP
    if epoch % 10 == 9:
        print('  r@1', recall_at_1(img_te, txt_te))
    if epoch % 20 == 19:
        print("epoch %d  loss %.3f  1/T %.1f" % (epoch + 1, loss.item(), log_scale.exp().item()))
print("after:  recall@1 = %.3f, zero-shot acc = %.3f"
      % (recall_at_1(img_te, txt_te), zero_shot(img_te, z_te)))
