# Beam search (with length normalization), top-p sampling and sentence BLEU
# on a tiny hand-made next-token model. Beam results are checked by brute force.
import math, random, collections, torch
random.seed(0); torch.manual_seed(0)
EOS = "</s>"
NEXT = {"<s>": {"the": 0.40, "a": 0.35, EOS: 0.25},   # P(next | last token)
        "the": {"cat": 0.40, "dog": 0.30, EOS: 0.30},
        "a":   {"cat": 0.90, EOS: 0.10},
        "cat": {EOS: 0.60, "sat": 0.40},
        "dog": {EOS: 0.60, "sat": 0.40},
        "sat": {EOS: 1.00}}

def beam_search(k=3, alpha=0.0, max_len=6):
    beams, done = [(0.0, ["<s>"])], []
    for _ in range(max_len):
        cand = [(lp + math.log(p), seq + [w]) for lp, seq in beams
                for w, p in NEXT[seq[-1]].items()]
        cand.sort(key=lambda c: -c[0])
        beams = []
        for lp, seq in cand[:k]:                      # keep the k best prefixes
            (done if seq[-1] == EOS else beams).append((lp, seq))
        if not beams: break
    norm = lambda c: c[0] / (len(c[1]) - 1) ** alpha  # length = tokens after <s>
    return max(done, key=norm)

def all_complete(seq=("<s>",), lp=0.0):               # exhaustive enumeration
    if seq[-1] == EOS: yield lp, list(seq); return
    for w, p in NEXT[seq[-1]].items():
        yield from all_complete(seq + (w,), lp + math.log(p))

def greedy():
    seq, lp = ["<s>"], 0.0
    while seq[-1] != EOS:
        w, p = max(NEXT[seq[-1]].items(), key=lambda kv: kv[1])
        seq.append(w); lp += math.log(p)
    return lp, seq

show = lambda name, c: print("%-22s %-28s logP=%.3f  P=%.3f" % (name, " ".join(c[1][1:]), c[0], math.exp(c[0])))
show("greedy", greedy())
show("beam k=3, alpha=0", beam_search(alpha=0.0))
show("beam k=3, alpha=1", beam_search(alpha=1.0))
allc = list(all_complete())
show("exhaustive, raw", max(allc, key=lambda c: c[0]))
show("exhaustive, per-token", max(allc, key=lambda c: c[0] / (len(c[1]) - 1)))

def top_p_filter(probs, p):                            # nucleus: smallest set with mass >= p
    sp, idx = torch.sort(probs, descending=True)
    keep = torch.cumsum(sp, 0) - sp < p                 # keep while mass BEFORE it < p
    out = torch.zeros_like(probs); out[idx[keep]] = sp[keep]
    return out / out.sum()
words = list(NEXT["<s>"]); probs = torch.tensor(list(NEXT["<s>"].values()))
q = top_p_filter(probs, 0.7)
draws = collections.Counter(words[i] for i in torch.multinomial(q, 10000, replacement=True).tolist())
print("top-p=0.7 dist:", dict(zip(words, [round(x, 4) for x in q.tolist()])), " 10000 draws:", dict(draws))
for tau in (0.5, 1.0, 2.0):
    print("tau=%.1f softmax([2,1,0]/tau) =" % tau, [round(x, 3) for x in torch.softmax(torch.tensor([2., 1., 0.]) / tau, 0).tolist()])

def ngrams(toks, n): return collections.Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
def bleu(cand, refs, N=4):
    c, rs = cand.split(), [r.split() for r in refs]
    logp = 0.0
    for n in range(1, N + 1):
        cn = ngrams(c, n)
        maxref = collections.Counter()
        for r in rs:
            for g, v in ngrams(r, n).items(): maxref[g] = max(maxref[g], v)
        clipped = sum(min(v, maxref[g]) for g, v in cn.items())
        if clipped == 0: return 0.0
        logp += math.log(clipped / sum(cn.values())) / N
    r = min((abs(len(x) - len(c)), len(x)) for x in rs)[1]   # closest ref length
    bp = 1.0 if len(c) > r else math.exp(1 - r / len(c))
    return bp * math.exp(logp)
ref = "the cat is sitting on the red mat"
print("BLEU-4 =", round(bleu("the cat is on the red mat", [ref]), 5),
      " by hand:", round(math.exp(-1 / 7) * 0.125 ** 0.25, 5))
print("BLEU-2 (chapter example) =", round(bleu("wo xihuan Python", ["wo xihuan yong Python biancheng"], N=2), 4))
print("clipped unigram precision of 'the the the the the the the':",
      min(7, ngrams(ref.split(), 1)[("the",)]), "/ 7")
