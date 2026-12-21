import sys, math, runpy, torch, torch.nn as nn, torch.nn.functional as F
sys.argv=['x']
g = runpy.run_path('/home/user/adv-code/23/ngram_vs_neural.py')
tr, te, V = g['tr'], g['te'], g['V']
for n in (3, 4):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Embedding(V, 16), nn.Flatten(), nn.Linear(16 * n, 64), nn.Tanh(), nn.Linear(64, V))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    X = torch.stack([tr[i:i + n] for i in range(len(tr) - n)]); Y = tr[n:]
    for ep in range(5):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            j = perm[i:i+128]; loss = F.cross_entropy(model(X[j]), Y[j]); opt.zero_grad(); loss.backward(); opt.step()
    Xt = torch.stack([te[i:i + n] for i in range(len(te) - n)]); Yt = te[n:]
    with torch.no_grad(): print(n, math.exp(F.cross_entropy(model(Xt), Yt).item()))
