**English** | [中文](README.zh-CN.md)

# NLP from Scratch: Beginner Notes and a Knowledge Graph for Two SFU NLP Courses

Beginner-friendly notes for two SFU courses taught by Angel Xuan Chang in Spring 2026, plus a concept knowledge graph. The English and Chinese editions have the same content.

- **CMPT 413/713 Natural Language Processing**: [schedule](https://angelxuanchang.github.io/nlp-class/schedule.html)
- **CMPT 839 Advanced NLP and Understanding**: [course page](https://angelxuanchang.github.io/cmpt839/sp2026) (no slides were published; the notes follow the syllabus readings)

📄 **English PDF: [`nlp-lecture-notes-en.pdf`](nlp-lecture-notes-en.pdf)** (331 pages, source in [`en/`](en/))

📄 **Chinese PDF: [`nlp-lecture-notes.pdf`](nlp-lecture-notes.pdf)** (335 pages)

📘 **Math Booklet: [`math-primer-en.pdf`](math-primer-en.pdf)** (165 pages) 

📘 **Chinese [`math-primer-zh.pdf`](math-primer-zh.pdf)** (167 pages)

## Contents

| Part | Chapters |
| --- | --- |
| Getting ready | 1 The math toolbox (probability, vectors, gradient descent, cross-entropy, ...) |
| CMPT 413/713 | 2 Introduction · 3 Language models · 4 Naive Bayes and evaluation · 5 Logistic regression and neural networks · 6 Word vectors · 7 HMMs and Viterbi · 8 RNN/LSTM/GRU · 9 Seq2seq, decoding and attention · 10 Transformers · 11 Pretraining · 12 Benchmarks · 13 Prompting and PEFT · 14 Modern LLM architectures · 15 Post-training · 16 Reasoning and RL · 17 Scaling laws and data · 18 Research methods · 19 Parsing · 20 Retrieval, RAG and agents · 21 Guest lectures (AI for math, jailbreaks) · 22 Grounding and multimodality · 23 Wrap-up |
| CMPT 839 | 24 A guided tour of the syllabus papers (modern LLMs, PEFT, post-training, efficient LLMs, reasoning, state-space models, ...) |
| Overview | 25 What the three "mentors" think · 26 The knowledge graph |
| Appendices | A Glossary (English–Chinese) · B Source links and coverage |

How it is written: the reader is assumed to be just out of high school; intuition comes before formulas; math is taught where it is needed; every chapter has small "Work it out" examples and a summary.

### From beginner to mastery: the Advanced parts

Chapters 1–24 each end with an "Advanced" section for readers with linear algebra, calculus and probability:

- **Derivations**: the formulas the beginner part only states, worked out step by step
- **Complexity**: time and memory costs
- **PyTorch implementations**: short runnable programs; every number quoted comes from an actual run (code in [`code/`](code/), by chapter number)
- **Paper readings**: 3 must-read papers per chapter
- **Exercises with solutions**: 6 per chapter, mixing derivations, calculations and coding

You can skip every Advanced part on a first reading.

The "What the three mentors think" boxes are composite commentary based on the published research and public views of Christopher Manning, Geoffrey Hinton and Yann LeCun. **They are not their own words.**

### The companion Math Booklet

All the math the Advanced parts use, starting from the high-school level. Source in [`math-primer/`](math-primer/).

| Ch. | Topics |
| --- | --- |
| 0 | Notation, sums and discrete math (logs, log-sum-exp, binomial coefficients, Catalan numbers, induction, big-O, dynamic programming) |
| 1 | Vectors (dot product, norms, cosine similarity, projection, high-dimensional geometry and 1/√d_k) |
| 2 | Matrices (products and shapes, inverses, outer products, trace, rank and low-rank factorization, tensors, masks) |
| 3 | Eigenvalues, SVD and rotations (spectral radius, positive definite matrices, SVD, rotations and RoPE, the matrix exponential) |
| 4 | Single-variable calculus (derivatives, chain rule, convexity, Taylor approximation, integrals, zero-order-hold discretization) |
| 5 | Multivariable and matrix calculus (gradients, Jacobians, backpropagation, the softmax Jacobian, Hessians, gradient checking) |
| 6 | Optimization (gradient descent, SGD, Adam/AdamW, learning-rate schedules, gradient clipping, Lagrange multipliers, regularization) |
| 7 | Probability basics (Bayes' rule, common distributions, expectation and variance, LLN and CLT, Dirichlet priors) |
| 8 | Information theory (entropy, cross-entropy, KL, mutual information and PMI, perplexity, KL in RLHF/DPO/GRPO) |
| 9 | Statistical inference (MLE/MAP, confidence intervals, hypothesis tests, McNemar, bootstrap, multiple comparisons, Hoeffding) |
| 10 | Monte Carlo estimation and sampling (Monte Carlo, pass@k, the score function, baselines, importance sampling, top-k/top-p) |

Each chapter opens with a "Where the notes use this" table. The preface has two cross-reference tables: which main-book chapters use each booklet chapter, and which booklet chapters to read before the Advanced part of a given main-book chapter.

## Interactive map

[`index.html`](index.html) is a web page for browsing the notes: a draggable, zoomable knowledge graph where clicking a concept shows the chapter that teaches it (with a link to that PDF page) and its relations, a chapter list with page links and the original lecture links, and the Math Booklet lookup tables, in English and Chinese. It is generated by `scripts/build_site.py` from `site/template.html`, the graph data and the PDFs (`make site`).

## Knowledge graph

`graph/concepts.json` is the single source of truth (137 concepts, 192 labelled relations); everything else is generated by a script:

- `graph/knowledge_graph_en.svg` / `.pdf`: the full graph (the SVG can be zoomed in a browser)
- `graph/part1_en–part3_en.svg` / `.pdf`: zoomed views of the three parts
- `graph/knowledge_graph.graphml`: for Gephi, yEd, Cytoscape or NetworkX
- `graph/*.dot`: Graphviz sources
- Files without `_en` have Chinese labels, e.g. `graph/knowledge_graph.svg`

## Running the code

```bash
pip install torch numpy
python3 code/15/dpo_toy.py     # e.g. the toy DPO experiment from Chapter 15
```

All scripts run on CPU in a few seconds to about twenty seconds. Files whose names start with `ex_` are code snippets from the exercise solutions.

## Building

You need TeX Live (XeLaTeX, ctex), Graphviz and Python 3. Noto CJK fonts are recommended; without them ctex picks a system Chinese font.

```bash
make            # build the knowledge graph, the notes and the Math Booklet in both languages
make pdf-en     # English notes only (source in en/)
make pdf-zh     # Chinese notes only
make primer     # Math Booklet only (both languages)
make graph      # regenerate the knowledge graph only
make clean
```

## License

This repository is dual-licensed (see [`LICENSE`](LICENSE)):

- **Notes, LaTeX sources, PDFs and the knowledge graph:** [CC BY-NC-SA 4.0](LICENSES/CC-BY-NC-SA-4.0.txt). You may share and adapt them with attribution, for non-commercial purposes, and adaptations must use the same license.
- **Code in [`code/`](code/) and the build tooling (`scripts/`, `Makefile`):** [MIT](LICENSES/MIT.txt).

Copyright © 2026 Zeyong Jin.

### About the course materials

These are **personal study notes** based on the course materials of SFU CMPT 413/713 (Natural Language Processing) and CMPT 839 (Advanced NLP and Understanding), Spring 2026, taught by Angel Xuan Chang. **They are not official course materials.** The course materials, including the lecture slides, remain the copyright of their original authors and are not covered by the licenses above. This repository contains only reorganized, rewritten notes, not the original slides or lecture text; each chapter ends with links to the original materials.

Notes compiled by Zeyong Jin (Leo), with Claude helping to read the materials and write; the English edition was translated from the Chinese one. Issues reporting errors are welcome.
