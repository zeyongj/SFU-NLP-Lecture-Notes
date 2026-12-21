import torch

# ---- Part 1: probabilistic CKY (max) and the inside algorithm (sum) ----
NT = ["S", "NP", "VP", "PP", "V", "DT", "NN", "P"]
ix = {x: i for i, x in enumerate(NT)}
binary = [("S", "NP", "VP", 1.0), ("VP", "V", "NP", 0.6), ("VP", "VP", "PP", 0.4),
          ("NP", "DT", "NN", 0.5), ("NP", "NP", "PP", 0.3), ("PP", "P", "NP", 1.0)]
lexical = {"I": [("NP", 0.2)], "saw": [("V", 1.0)], "the": [("DT", 1.0)],
           "man": [("NN", 0.5)], "telescope": [("NN", 0.5)], "with": [("P", 1.0)]}
R = torch.zeros(len(NT), len(NT), len(NT), dtype=torch.float64)  # R[X,Y,Z]=q(X->Y Z)
for x, y, z, p in binary:
    R[ix[x], ix[y], ix[z]] = p

def chart_parse(words, mode):
    n, N = len(words), len(NT)
    C = torch.zeros(n, n, N, dtype=torch.float64)   # C[i,j,X] for span i..j (inclusive)
    back = {}
    for i, w in enumerate(words):
        for x, p in lexical[w]:
            C[i, i, ix[x]] = p
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            # scores[k,X,Y,Z] = q(X->YZ) * C[i,k,Y] * C[k+1,j,Z]
            ks = torch.arange(i, j)
            left, right = C[i, ks], C[ks + 1, j]            # (K,N) each
            scores = R[None] * left[:, None, :, None] * right[:, None, None, :]
            if mode == "sum":
                C[i, j] = scores.sum(dim=(0, 2, 3))
            else:
                flat = scores.permute(1, 0, 2, 3).reshape(N, -1)
                best, arg = flat.max(dim=1)
                C[i, j] = best
                for X in range(N):
                    if best[X] > 0:
                        k, Y, Z = torch.unravel_index(arg[X], (len(ks), N, N))
                        back[i, j, X] = (i + int(k), int(Y), int(Z))
    return C, back

def tree(back, words, i, j, X):
    if i == j:
        return "(%s %s)" % (NT[X], words[i])
    k, Y, Z = back[i, j, X]
    return "(%s %s %s)" % (NT[X], tree(back, words, i, k, Y), tree(back, words, k + 1, j, Z))

words = "I saw the man with the telescope".split()
Cmax, back = chart_parse(words, "max")
Csum, _ = chart_parse(words, "sum")
best, total = Cmax[0, -1, ix["S"]].item(), Csum[0, -1, ix["S"]].item()
print("Viterbi parse:", tree(back, words, 0, len(words) - 1, ix["S"]))
print("P(best tree) = %.5f   P(sentence) = %.5f   share = %.4f" % (best, total, best / total))

# ---- Part 2: arc-standard transitions driven by the static oracle ----
def oracle_parse(heads):            # heads[d] = head of word d (1-based), heads[0] unused
    n = len(heads) - 1
    stack, buf, arcs, ops = [0], list(range(1, n + 1)), set(), []
    def done(h):                     # all gold dependents of h already attached?
        return all((h, d) in arcs for d in range(1, n + 1) if heads[d] == h)
    while buf or len(stack) > 1:
        if len(stack) >= 2 and stack[-2] != 0 and heads[stack[-2]] == stack[-1]:
            arcs.add((stack[-1], stack[-2])); del stack[-2]; ops.append("LA")
        elif len(stack) >= 2 and heads[stack[-1]] == stack[-2] and done(stack[-1]):
            arcs.add((stack[-2], stack[-1])); stack.pop(); ops.append("RA")
        elif buf:
            stack.append(buf.pop(0)); ops.append("SH")
        else:
            raise ValueError("oracle stuck: tree is not projective")
    return ops, arcs

gold = [None, 2, 0, 4, 2, 7, 7, 2]  # I saw the man with the telescope (PP on verb)
ops, arcs = oracle_parse(gold)
print("transitions:", " ".join(ops), "| steps =", len(ops))
print("recovers gold tree:", arcs == {(gold[d], d) for d in range(1, len(gold))})
try:
    oracle_parse([None, 3, 0, 2, 1])  # arcs 0->2 and 1->4 cross
except ValueError as e:
    print("non-projective input ->", e)
