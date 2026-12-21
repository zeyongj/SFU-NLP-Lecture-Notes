"""Build the knowledge graph from graph/concepts.json.

Outputs in the graph directory:
  knowledge_graph.{dot,svg,pdf,graphml}   full graph
  part{1,2,3}.{dot,pdf,svg}               zoomed views used in the PDF notes
Usage: python3 scripts/build_graph.py [graph_dir]
"""
import json, subprocess, sys
from pathlib import Path
from xml.sax.saxutils import escape

gdir = Path(sys.argv[1] if len(sys.argv) > 1 else "graph")
data = json.loads((gdir / "concepts.json").read_text(encoding="utf-8"))
groups, nodes, edges = data["groups"], data["nodes"], data["edges"]
FONT = "Noto Sans CJK SC"
node_group = {n[0]: n[3] for n in nodes}

PARTS = {
    "part1": ("基础：数学、经典 NLP、表示学习、序列模型、句法", ["math", "classic", "repr", "seq", "struct"]),
    "part2": ("大模型：Transformer、预训练、使用、后训练、规模", ["tfm", "use", "post", "scale"]),
    "part3": ("应用与前沿：检索、多模态、评测与安全、CMPT 839 进阶", ["rag", "ground", "eval", "adv"]),
}

def dot_text(title, keep_groups=None, rankdir="LR"):
    keep = set(keep_groups) if keep_groups else set(groups)
    inside = {n[0] for n in nodes if n[3] in keep}
    # neighbours outside the subset are drawn as grey stubs so cross-links stay visible
    stubs = set()
    for a, b, _ in edges:
        if a in inside and b not in inside: stubs.add(b)
        if b in inside and a not in inside: stubs.add(a)
    out = ["digraph KG {",
           f'  graph [rankdir={rankdir}, splines=true, nodesep=0.22, ranksep=0.55, newrank=true, '
           f'fontname="{FONT}", fontsize=20, label="{title}", labelloc=t];',
           f'  node [shape=box, style="rounded,filled", fontname="{FONT}", fontsize=12, penwidth=0.8, margin="0.08,0.04"];',
           f'  edge [fontname="{FONT}", fontsize=9, color="#555555", arrowsize=0.6];']
    for g, meta in groups.items():
        if g not in keep: continue
        out.append(f'  subgraph cluster_{g} {{ label="{meta["zh"]}"; style="rounded,dashed"; color="#999999"; fontsize=15;')
        for nid, zh, en, grp in nodes:
            if grp == g:
                out.append(f'    {nid} [label="{zh}\\n{en}", fillcolor="{meta["color"]}"];')
        out.append("  }")
    for nid, zh, en, grp in nodes:
        if nid in stubs:
            out.append(f'  {nid} [label="{zh}", fillcolor="white", color="#BBBBBB", fontcolor="#777777", style="rounded,dashed,filled", fontsize=10];')
    for a, b, rel in edges:
        if a in inside or b in inside:
            style = "" if (a in inside and b in inside) else ', style=dashed, color="#AAAAAA"'
            out.append(f'  {a} -> {b} [label="{rel}"{style}];')
    out.append("}")
    return "\n".join(out)

def graphml_text():
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
             '  <key id="zh" for="node" attr.name="label_zh" attr.type="string"/>',
             '  <key id="en" for="node" attr.name="label_en" attr.type="string"/>',
             '  <key id="group" for="node" attr.name="group" attr.type="string"/>',
             '  <key id="rel" for="edge" attr.name="relation" attr.type="string"/>',
             '  <graph id="KG" edgedefault="directed">']
    for nid, zh, en, grp in nodes:
        lines.append(f'    <node id="{nid}"><data key="zh">{escape(zh)}</data>'
                     f'<data key="en">{escape(en)}</data><data key="group">{grp}</data></node>')
    for i, (a, b, rel) in enumerate(edges):
        lines.append(f'    <edge id="e{i}" source="{a}" target="{b}"><data key="rel">{escape(rel)}</data></edge>')
    lines += ['  </graph>', '</graphml>']
    return "\n".join(lines)

def render(stem, text):
    p = gdir / f"{stem}.dot"
    p.write_text(text, encoding="utf-8")
    for fmt in ("svg", "pdf"):
        subprocess.run(["dot", f"-T{fmt}", str(p), "-o", str(gdir / f"{stem}.{fmt}")], check=True)

render("knowledge_graph", dot_text("NLP 知识图谱：CMPT 413/713 + CMPT 839 (Spring 2026)"))
for stem, (title, gs) in PARTS.items():
    render(stem, dot_text(title, gs, rankdir="TB"))
(gdir / "knowledge_graph.graphml").write_text(graphml_text(), encoding="utf-8")
print(f"{len(nodes)} nodes, {len(edges)} edges written to {gdir}")
