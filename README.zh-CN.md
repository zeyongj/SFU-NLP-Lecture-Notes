[English](README.md) | **中文**

# 从零读懂 NLP：SFU 两门 NLP 课程的入门笔记与知识图谱

为 SFU 2026 春季 Angel Xuan Chang 老师的两门课写的入门笔记，附概念知识图谱。中英文两版内容一致。

- **CMPT 413/713 自然语言处理**：[课程日程](https://angelxuanchang.github.io/nlp-class/schedule.html)
- **CMPT 839 高级自然语言处理与理解**：[课程网页](https://angelxuanchang.github.io/cmpt839/sp2026)（没有公开讲义，笔记按课程大纲里的阅读材料写成）

📄 **中文版 PDF：[`nlp-lecture-notes.pdf`](nlp-lecture-notes.pdf)**（335 页）

📄 **英文版 PDF：[`nlp-lecture-notes-en.pdf`](nlp-lecture-notes-en.pdf)**（331 页，源文件在 [`en/`](en/)）

📘 **数学小册子：[`math-primer-zh.pdf`](math-primer-zh.pdf)**（167 页）

📘 **英文版 [`math-primer-en.pdf`](math-primer-en.pdf)**（165 页）

## 内容

| 部分 | 章节 |
| --- | --- |
| 准备工作 | 1 数学工具箱（概率、向量、梯度下降、交叉熵……） |
| CMPT 413/713 | 2 导论 · 3 语言模型 · 4 朴素贝叶斯与评测 · 5 逻辑回归与神经网络 · 6 词向量 · 7 HMM 与维特比 · 8 RNN/LSTM/GRU · 9 Seq2seq、解码与注意力 · 10 Transformer · 11 预训练 · 12 基准测试 · 13 提示与 PEFT · 14 现代 LLM 架构 · 15 后训练 · 16 推理与强化学习 · 17 规模定律与数据 · 18 研究方法 · 19 句法分析 · 20 检索、RAG 与智能体 · 21 嘉宾讲座（数学 AI、越狱） · 22 接地与多模态 · 23 总结 |
| CMPT 839 | 24 按课程大纲的论文导读（现代 LLM、PEFT、后训练、高效 LLM、推理、状态空间模型……） |
| 总览 | 25 三位“导师”的总评 · 26 知识图谱 |
| 附录 | A 术语表（中英对照） · B 原始材料链接与覆盖情况 |

写作原则：读者设定为刚高中毕业；先讲直觉、再讲公式；数学现用现教；每章有“动手算一算”的小例子和小结。

### 从入门到精通：每章的进阶部分

第 1–24 章在入门讲解之后各有一节“进阶”，面向具备线性代数、微积分和概率基础的读者：

- **完整推导**：正文只给结论的公式一步步推出来
- **复杂度分析**：时间与内存开销
- **PyTorch 实现**：可直接运行的小程序，文中数字来自实际运行（代码在 [`code/`](code/)，按章节编号存放）
- **论文精读**：每章 3 篇必读论文
- **习题与答案**：每章 6 道，含推导、计算和编程

第一遍可以跳过所有进阶部分。

每章末尾的“三位导师怎么看”是根据 Christopher Manning、Geoffrey Hinton、Yann LeCun 公开发表的研究和公开观点写的综合点评，**不是他们本人的评论**。

### 配套数学小册子

进阶部分用到的全部数学，从高中水平讲起，源文件在 [`math-primer/`](math-primer/)：

| 章 | 内容 |
| --- | --- |
| 0 | 符号、求和与离散数学（对数、log-sum-exp、二项式系数、卡特兰数、归纳法、大 O、动态规划） |
| 1 | 向量（点积、范数、余弦相似度、投影、高维几何与 1/√d_k） |
| 2 | 矩阵（乘法与形状、逆、外积、迹、秩与低秩分解、张量、掩码） |
| 3 | 特征值、奇异值与旋转（谱半径、正定矩阵、SVD、旋转与 RoPE、矩阵指数） |
| 4 | 单变量微积分（导数、链式法则、凸性、泰勒近似、积分、零阶保持离散化） |
| 5 | 多元微积分与矩阵求导（梯度、雅可比、反向传播、softmax 雅可比、Hessian、梯度检查） |
| 6 | 优化（梯度下降、SGD、Adam/AdamW、学习率调度、梯度裁剪、拉格朗日乘子、正则化） |
| 7 | 概率论基础（贝叶斯、常见分布、期望与方差、大数定律与中心极限定理、Dirichlet 先验） |
| 8 | 信息论（熵、交叉熵、KL、互信息与 PMI、困惑度、RLHF/DPO/GRPO 中的 KL） |
| 9 | 统计推断（MLE/MAP、置信区间、假设检验、McNemar、bootstrap、多重比较、Hoeffding） |
| 10 | 随机估计与采样（蒙特卡洛、pass@k、得分函数、基线、重要性采样、top-k/top-p） |

每章开头有“在笔记中的用处”表，前言里有两张对照表：小册子每章被主书哪些章用到，以及读主书某章进阶部分前该先看哪几章。

## 交互网页

[`index.html`](index.html) 是浏览笔记用的网页：可以拖动缩放的知识图谱，点一个概念就能看到讲它的章节（带 PDF 页码链接）和相关概念；还有带页码和原始讲义链接的章节目录，以及数学小册子的对照表，中英文可切换。它由 `scripts/build_site.py` 根据 `site/template.html`、图谱数据和 PDF 生成（`make site`）。

## 知识图谱

`graph/concepts.json` 是唯一的数据源（137 个概念、192 条带标签的关系），其余文件由脚本生成：

- `graph/knowledge_graph.svg` / `.pdf`：全图（SVG 可在浏览器中放大）
- `graph/part1–3.svg` / `.pdf`：三个分区的放大图
- `graph/knowledge_graph.graphml`：可导入 Gephi、yEd、Cytoscape、NetworkX
- `graph/*.dot`：Graphviz 源文件
- 文件名带 `_en` 的是英文标签版本，例如 `graph/knowledge_graph_en.svg`

## 运行代码

```bash
pip install torch numpy
python3 code/15/dpo_toy.py     # 例如：第 15 章的 DPO 玩具实验
```

所有脚本只用 CPU，几秒到二十秒内跑完。文件名以 `ex_` 开头的是习题答案里的代码片段。

## 编译

需要 TeX Live（XeLaTeX、ctex）、Graphviz 和 Python 3。推荐安装 Noto CJK 字体，没有时 ctex 会自动选用系统中文字体。

```bash
make            # 生成知识图谱，编译笔记和数学小册子的中英文版
make pdf-zh     # 只编译中文版笔记
make pdf-en     # 只编译英文版笔记（源文件在 en/）
make primer     # 只编译数学小册子（中英文）
make graph      # 只重新生成知识图谱
make clean
```

## 授权协议

本仓库采用双授权（详见 [`LICENSE`](LICENSE)）：

- **笔记、LaTeX 源文件、PDF 和知识图谱：**[CC BY-NC-SA 4.0](LICENSES/CC-BY-NC-SA-4.0.txt)。可以转载和改编，但需要署名、不得用于商业目的，改编后的作品须使用相同协议。
- **[`code/`](code/) 下的代码以及构建工具（`scripts/`、`Makefile`）：**[MIT](LICENSES/MIT.txt)。

版权所有 © 2026 Zeyong Jin。

### 关于课程材料

本仓库是基于 SFU 2026 春季 CMPT 413/713（自然语言处理）和 CMPT 839（高级自然语言处理与理解，授课教师 Angel Xuan Chang）课程讲义的**个人学习笔记，不是官方课程材料**。课程讲义（包括幻灯片）的版权属于原作者，不在上述授权范围内。本仓库只包含重新组织、改写后的笔记，不包含讲义原文或原始幻灯片；每章末尾都附有原始讲义链接。

笔记由 Zeyong Jin (Leo) 整理，Claude 协助阅读讲义与撰写；英文版由中文版翻译而来。如发现错误，欢迎提 issue。
