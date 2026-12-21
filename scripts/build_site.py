"""Build the interactive web page (index.html) from the repository's data.

Reads graph/concepts.json, the chapter sources (for lecture links), and the
compiled PDFs (for page numbers), then fills site/template.html.

Usage:
  python3 scripts/build_site.py                 # writes index.html (GitHub Pages, PDFs next to it)
  python3 scripts/build_site.py --base URL OUT  # PDF links point at URL (e.g. the GitHub file view)

Needs: graphviz (neato) for the layout, and the pypdf package.
"""
import json, re, subprocess, sys
from pathlib import Path

import pypdf

ROOT = Path(__file__).resolve().parent.parent
args = sys.argv[1:]
base, out, anchors = "", ROOT / "index.html", True
if args and args[0] == "--base":
    base, out, anchors = args[1], Path(args[2]), False

data = json.loads((ROOT / "graph/concepts.json").read_text(encoding="utf-8"))

# ---------- where each concept is taught ----------
# Concepts added with the Advanced parts come from graph/suggestions/NN.json (chapter NN, Advanced).
ADV = {}
for f in sorted((ROOT / "graph/suggestions").glob("*.json")):
    ch = int(f.stem[:2])
    for n in json.loads(f.read_text(encoding="utf-8"))["nodes"]:
        ADV[n[0]] = ch
ADV.pop("clip", None)           # chapter 8's "clip" was renamed gradclip; CLIP is chapter 22
ADV["gradclip"] = 8
MAIN = {
    "prob": 1, "bayes": 1, "vec": 1, "matrix": 1, "deriv": 1, "gd": 1, "entropy": 1, "mle": 1,
    "token": 10, "lm": 3, "chain": 3, "markov": 3, "ngram": 3, "smooth": 3, "ppl": 3,
    "nb": 4, "prf": 4, "logreg": 5, "softmax": 5, "reg": 5, "ffnn": 5, "backprop": 5,
    "onehot": 6, "distrib": 6, "ppmi": 6, "w2v": 6, "glove": 6, "embbias": 6, "ctxemb": 6,
    "tagging": 7, "hmm": 7, "viterbi": 7, "crf": 7, "rnn": 8, "vanish": 8, "lstm": 8,
    "seq2seq": 9, "decode": 9, "bleu": 9, "attn": 9,
    "selfattn": 10, "mha": 10, "posenc": 10, "transformer": 10, "bpe": 10,
    "pretrain": 11, "bert": 11, "gpt": 11, "t5": 11, "openmodel": 11,
    "bench": 12, "prompt": 13, "cot": 13, "peft": 13, "lora": 13, "adapter": 13, "distill": 13, "quant": 13,
    "modern": 14, "rope": 14, "moe": 14, "gqa": 14,
    "sft": 15, "rm": 15, "rlhf": 15, "dpo": 15, "rlvr": 16, "grpo": 16, "reasoning": 16, "prm": 16,
    "scaling": 17, "chinchilla": 17, "data": 17, "tts": 17, "analysis": 18,
    "cfg": 19, "cky": 19, "dep": 19, "shiftreduce": 19,
    "bm25": 20, "dense": 20, "contrast": 20, "ann": 20, "rag": 20, "agent": 20,
    "jailbreak": 21, "formal": 21, "grounding": 22, "clip": 22, "vlm": 22, "t2i": 22,
    "vla": 24, "interp": 24, "ssm": 24, "hyena": 24, "linattn": 24, "longctx": 24,
    "tokenfree": 24, "selfevolve": 24, "selfverify": 24,
}

# ---------- page numbers from the PDF outlines ----------
def outline(pdf):
    r = pypdf.PdfReader(str(ROOT / pdf))
    items = []
    def walk(o, d=0):
        for it in o:
            if isinstance(it, list):
                walk(it, d + 1)
            else:
                items.append((d, r.get_destination_page_number(it) + 1, it.title))
    walk(r.outline)
    return items

def chapter_pages(pdf, adv_prefix):
    chs, n = {}, 0
    for d, p, t in outline(pdf):
        if d == 1:
            n += 1
            chs[n] = {"title": t, "page": p}
        elif d == 2 and t.startswith(adv_prefix) and n in chs:
            chs[n]["adv"] = p
    return chs

zh = chapter_pages("nlp-lecture-notes.pdf", "进阶")
en = chapter_pages("nlp-lecture-notes-en.pdf", "Advanced")

def sources(path):
    s = path.read_text(encoding="utf-8")
    return [[t, u] for t, u in re.findall(r"\\source\{([^}]*)\}\{([^}]*)\}", s)]

chapters = []
for n in range(1, 25):
    fz = next((ROOT / "chapters").glob(f"{n:02d}-*.tex"))
    fe = ROOT / "en/chapters" / fz.name
    chapters.append({
        "n": n, "zh": zh[n]["title"], "en": en[n]["title"],
        "pz": zh[n]["page"], "pe": en[n]["page"], "az": zh[n].get("adv"), "ae": en[n].get("adv"),
        "sz": sources(fz), "se": sources(fe),
    })
extra = [{"zh": zh[n]["title"], "en": en[n]["title"], "pz": zh[n]["page"], "pe": en[n]["page"]} for n in range(25, 29)]

def primer_pages(pdf):
    r = pypdf.PdfReader(str(ROOT / pdf))
    return [[it.title, r.get_destination_page_number(it) + 1] for it in r.outline if not isinstance(it, list)][1:]

pz, pe = primer_pages("math-primer-zh.pdf"), primer_pages("math-primer-en.pdf")
# booklet chapter -> main-book chapters whose Advanced parts use it (same table as the booklet preface)
USES = {0: [1, 2, 3, 7, 8, 9, 15, 19, 21, 23, 24], 1: [1, 6, 10, 14, 20, 22], 2: [1, 5, 8, 10, 13, 14, 22, 24],
        3: [6, 8, 13, 14, 19, 24], 4: [1, 3, 4, 5, 8, 17, 21, 23, 24], 5: [1, 5, 8, 10, 13, 14, 15, 16, 22],
        6: [1, 3, 4, 5, 6, 7, 8, 13, 15, 17, 22], 7: [3, 4, 5, 7, 9, 10, 12, 13, 16, 18, 20, 21],
        8: [1, 2, 3, 6, 7, 11, 15, 16, 22, 23], 9: [3, 4, 12, 13, 17, 18, 21], 10: [9, 13, 16, 17, 20, 21]}
primer = [{"n": i, "zh": pz[i][0], "en": pe[i][0], "pz": pz[i][1], "pe": pe[i][1], "uses": USES[i]} for i in range(11)]

# ---------- layout with graphviz neato ----------
lines = ['graph G {', 'graph [overlap=prism, splines=false, sep="+6"];',
         'node [shape=box, fontsize=12, fontname="DejaVu Sans", margin="0.08,0.04"];']
for nid, z, e, g in data["nodes"]:
    lines.append(f'  {nid} [label="{e}"];')
for a, b, _ in data["edges"]:
    lines.append(f"  {a} -- {b};")
lines.append("}")
lay = json.loads(subprocess.run(["neato", "-Tjson"], input="\n".join(lines), capture_output=True,
                                text=True, check=True).stdout)
pos = {o["name"]: [round(float(v), 1) for v in o["pos"].split(",")] for o in lay["objects"]}

nodes = []
for nid, z, e, g in data["nodes"]:
    if nid in ADV:
        ch, part = ADV[nid], "adv"
    else:
        ch, part = MAIN[nid], "main"
    x, y = pos[nid]
    nodes.append([nid, z, e, g, x, -y, ch, part])
rel = data.get("relations_en", {})
edges = [[a, b, r, rel.get(r, r)] for a, b, r in data["edges"]]

site = {"groups": data["groups"], "nodes": nodes, "edges": edges, "chapters": chapters, "extra": extra,
        "primer": primer, "base": base, "anchors": anchors}
blob = json.dumps(site, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
html = (ROOT / "site/template.html").read_text(encoding="utf-8").replace("/*DATA*/null", blob)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(html, encoding="utf-8")
print(f"wrote {out} ({len(html)//1024} KB, {len(nodes)} concepts, {len(edges)} relations)")
