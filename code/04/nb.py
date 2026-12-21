# Multinomial Naive Bayes with add-alpha smoothing, plus P/R/F1 (macro and micro).
import math
import torch
torch.set_num_threads(1)

def build_vocab(docs):
    vocab = sorted({w for d in docs for w in d.split()})
    return {w: i for i, w in enumerate(vocab)}

def featurize(docs, vocab):
    X = torch.zeros(len(docs), len(vocab))
    for i, d in enumerate(docs):
        for w in d.split():
            if w in vocab:              # unseen test words are ignored
                X[i, vocab[w]] += 1
    return X

def train_nb(X, y, n_classes, alpha=1.0):
    log_prior = torch.zeros(n_classes)
    log_lik = torch.zeros(n_classes, X.shape[1])
    for c in range(n_classes):
        Xc = X[y == c]
        log_prior[c] = math.log(Xc.shape[0] / X.shape[0])
        counts = Xc.sum(0) + alpha                      # count(w,c) + alpha
        log_lik[c] = torch.log(counts / counts.sum())   # / (N_c + alpha*|V|)
    return log_prior, log_lik

def predict(X, log_prior, log_lik):
    scores = X @ log_lik.T + log_prior   # NB is linear in log space
    return scores.argmax(1), scores

def prf(y_true, y_pred, n_classes):
    tp = torch.zeros(n_classes); fp = torch.zeros(n_classes); fn = torch.zeros(n_classes)
    for c in range(n_classes):
        tp[c] = ((y_pred == c) & (y_true == c)).sum()
        fp[c] = ((y_pred == c) & (y_true != c)).sum()
        fn[c] = ((y_pred != c) & (y_true == c)).sum()
    p = tp / (tp + fp).clamp(min=1); r = tp / (tp + fn).clamp(min=1)
    f1 = torch.where(p + r > 0, 2 * p * r / (p + r), torch.zeros_like(p))
    P, R = tp.sum() / (tp + fp).sum(), tp.sum() / (tp + fn).sum()
    return p, r, f1, f1.mean().item(), (2 * P * R / (P + R)).item()

# Part 1: the 4-review example from the beginner part (pos=0, neg=1)
docs = ["good great good", "great good", "boring awful", "boring good"]
y = torch.tensor([0, 0, 1, 0])
V = build_vocab(docs)
lp, ll = train_nb(featurize(docs, V), y, 2)
_, s = predict(featurize(["boring awful good"], V), lp, ll)
print("unnormalized P(c,d):", [round(math.exp(v), 4) for v in s[0].tolist()])

# Part 2: a 3-class toy task (0=sports, 1=tech, 2=food)
train = [("goal match team win", 0), ("team coach match", 0), ("player goal score", 0),
         ("win team season", 0), ("code python bug", 1), ("chip phone code", 1),
         ("python model data", 1), ("soup noodle spicy", 2)]
test = [("team goal", 0), ("match score win", 0), ("coach player", 0), ("season win", 0),
        ("phone chip data", 1), ("python code", 1), ("model bug team", 1),
        ("spicy noodle", 2), ("soup data", 2), ("noodle team", 2)]
V = build_vocab([d for d, _ in train])
Xtr = featurize([d for d, _ in train], V); ytr = torch.tensor([c for _, c in train])
Xte = featurize([d for d, _ in test], V); yte = torch.tensor([c for _, c in test])
lp, ll = train_nb(Xtr, ytr, 3, alpha=1.0)
pred, _ = predict(Xte, lp, ll)
print("gold:", yte.tolist()); print("pred:", pred.tolist())
p, r, f1, macro, micro = prf(yte, pred, 3)
print("per-class P:", [round(v, 3) for v in p.tolist()])
print("per-class R:", [round(v, 3) for v in r.tolist()])
print("per-class F1:", [round(v, 3) for v in f1.tolist()])
print("macro-F1 = %.3f  micro-F1 = %.3f  accuracy = %.3f"
      % (macro, micro, (pred == yte).float().mean().item()))
