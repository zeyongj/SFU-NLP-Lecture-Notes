# 从零读懂 NLP：SFU 两门 NLP 课程的入门笔记与知识图谱

Beginner-friendly notes for two SFU courses taught by Angel Xuan Chang in Spring 2026, plus a concept knowledge graph. Available in **Chinese** and **English** editions with identical content.

- **CMPT 413/713 Natural Language Processing** — [schedule](https://angelxuanchang.github.io/nlp-class/schedule.html)
- **CMPT 839 Advanced NLP and Understanding** — [course page](https://angelxuanchang.github.io/cmpt839/sp2026) (no slides published; notes follow the syllabus readings)

📄 **中文版 PDF：[`nlp-lecture-notes.pdf`](nlp-lecture-notes.pdf)**（335 页）
📄 **English edition PDF: [`nlp-lecture-notes-en.pdf`](nlp-lecture-notes-en.pdf)** (331 pages, source in [`en/`](en/))

## 内容

| 部分 | 章节 |
| --- | --- |
| 准备工作 | 1 数学工具箱（概率、向量、梯度下降、交叉熵……） |
| CMPT 413/713 | 2 导论 · 3 语言模型 · 4 朴素贝叶斯与评测 · 5 逻辑回归与神经网络 · 6 词向量 · 7 HMM 与维特比 · 8 RNN/LSTM/GRU · 9 Seq2seq、解码与注意力 · 10 Transformer · 11 预训练 · 12 基准测试 · 13 提示与 PEFT · 14 现代 LLM 架构 · 15 后训练 · 16 推理与强化学习 · 17 规模定律与数据 · 18 研究方法 · 19 句法分析 · 20 检索、RAG 与智能体 · 21 嘉宾讲座（数学 AI、越狱） · 22 接地与多模态 · 23 总结 |
| CMPT 839 | 24 按课程大纲的论文导读（现代 LLM、PEFT、后训练、高效 LLM、推理、状态空间模型……） |
| 总览 | 25 三位“导师”的总评 · 26 知识图谱 |
| 附录 | A 术语表（中英对照） · B 原始材料链接与覆盖情况 |

英文版章节与中文版一一对应（The English edition has the same chapters, in the same order）。

写作原则：读者设定为刚高中毕业；先讲直觉、再讲公式；数学现用现教；每章有“动手算一算”的小例子和小结。

### 从入门到精通：每章的进阶部分

第 1–24 章在入门讲解之后各有一节“进阶”（English: “Advanced”），面向具备线性代数、微积分和概率基础的读者：

- **完整推导**：正文只给结论的公式一步步推出来
- **复杂度分析**：时间与内存开销
- **PyTorch 实现**：可直接运行的小程序，文中数字来自实际运行（代码在 [`code/`](code/)，按章节编号存放）
- **论文精读**：每章 3 篇必读论文
- **习题与答案**：每章 6 道，含推导、计算和编程

第一遍可以跳过所有进阶部分。

每章末尾的“三位导师怎么看”是根据 Christopher Manning、Geoffrey Hinton、Yann LeCun 公开发表的研究和公开观点写的综合点评，**不是他们本人的评论**。

## 知识图谱

`graph/concepts.json` 是唯一的数据源（137 个概念、192 条带标签的关系），其余文件由脚本生成：

- `graph/knowledge_graph.svg` / `.pdf`：全图（SVG 可在浏览器中放大）
- `graph/part1–3.svg` / `.pdf`：三个分区的放大图
- `graph/knowledge_graph.graphml`：可导入 Gephi、yEd、Cytoscape、NetworkX
- `graph/*.dot`：Graphviz 源文件
- 文件名带 `_en` 的是英文标签版本（English-labelled versions end in `_en`, e.g. `graph/knowledge_graph_en.svg`）

## 运行代码

```bash
pip install torch numpy
python3 code/15/dpo_toy.py     # 例如：第 15 章的 DPO 玩具实验
```

所有脚本只用 CPU，几秒到二十秒内跑完。文件名以 `ex_` 开头的是习题答案里的代码片段。

## 编译

需要 TeX Live（XeLaTeX、ctex）、Graphviz 和 Python 3。推荐安装 Noto CJK 字体，没有时 ctex 会自动选用系统中文字体。

```bash
make          # 生成知识图谱并编译中英文两版 PDF
make pdf-zh   # 只编译中文版
make pdf-en   # 只编译英文版（源文件在 en/）
make graph    # 只重新生成知识图谱
make clean
```

## 版权说明

课程讲义的版权属于原课程作者。本仓库只包含重新组织、改写后的笔记，不包含讲义原文或原始幻灯片；每章末尾都附有原始讲义链接。

笔记由 Zeyong Jin (Leo) 整理，Claude 协助阅读讲义与撰写；英文版由中文版翻译而来。如发现错误，欢迎提 issue。
