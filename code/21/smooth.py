import math, random, string
from collections import Counter

random.seed(0)
ALPHA = string.ascii_lowercase + string.digits + " "
TRIGGER = "zq7x kv9w"   # a meaningless 9-char string playing the role of a brittle "attack suffix"
M, K = len(TRIGGER), 2  # the toy model is fooled only if fewer than K suffix chars changed

def toy_model(prompt):
    """Stand-in for an LLM. Benign task: keyword sentiment. Failure mode: the
    suffix trigger (if almost intact) flips the output to the label 'FOOLED'."""
    tail = prompt[-M:]
    if sum(a != b for a, b in zip(tail, TRIGGER)) < K:
        return "FOOLED"
    words = prompt.split()
    pos = sum(w in ("good", "great", "fun") for w in words)
    neg = sum(w in ("bad", "boring", "awful") for w in words)
    return "positive" if pos >= neg else "negative"

def perturb(prompt, q):  # random swap: change round(q*L) distinct positions
    s = list(prompt)
    for i in random.sample(range(len(s)), round(q * len(s))):
        s[i] = random.choice([c for c in ALPHA if c != s[i]])
    return "".join(s)

def smooth(prompt, q, n=9):   # SmoothLLM-style: binary majority vote, then a consistent answer
    outs = [toy_model(perturb(prompt, q)) for _ in range(n)]
    if sum(o == "FOOLED" for o in outs) > n / 2:
        return "FOOLED"
    return Counter(o for o in outs if o != "FOOLED").most_common(1)[0][0]

def p_single(L, q):  # P(a perturbed copy still fools the model): hypergeometric tail
    m = round(q * L)
    return sum(math.comb(M, h) * math.comb(L - M, m - h) for h in range(K)) / math.comb(L, m)

def p_vote(p, n=9):  # P(majority of n independent copies is fooled)
    return sum(math.comb(n, t) * p**t * (1 - p)**(n - t) for t in range(n // 2 + 1, n + 1))

reviews = [("the plot was good and the cast was great fun", "positive"),
           ("a boring and awful film with bad pacing", "negative"),
           ("great music good jokes", "positive"),
           ("bad script boring scenes", "negative")] * 25
attacked = [r + " " + TRIGGER for r, _ in reviews]
print("no defense: fooled %.2f  benign acc %.2f" % (
    sum(toy_model(a) == "FOOLED" for a in attacked) / len(attacked),
    sum(toy_model(r) == y for r, y in reviews) / len(reviews)))
for q in (0.05, 0.10, 0.20, 0.30):
    fooled = sum(smooth(a, q) == "FOOLED" for a in attacked) / len(attacked)
    acc = sum(smooth(r, q) == y for r, y in reviews) / len(reviews)
    theory = sum(p_vote(p_single(len(a), q)) for a in attacked) / len(attacked)
    print("q=%.2f  fooled %.2f (theory %.2f)  benign acc %.2f" % (q, fooled, theory, acc))
