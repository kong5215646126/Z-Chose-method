# Does Sequential Context Help LLMs Exploit Cross-Question Patterns in MCQ? An Empirical Study of Selection Bias Amplification

> **工作笔记稿（living document）**  
> 本文随研究推进持续更新：Phase 0 (pilot) + Phase 0.5 (confirmatory) 已完成，Phase 1/2 待进行。  
> 最后更新：2026-11-29

## Abstract

现有研究已经证实大语言模型（LLMs）在多项选择题（MCQ）任务中存在"选择位置偏差"：模型对某些选项字母（如 "A"）有先验偏好，这会影响评测基准的可靠性（Zheng et al., ICLR 2024）。然而，一个未被充分考察的问题是：当 LLMs 在**顺序作答**多道 MCQ 题目时，它们是否能从自身的历史输出中发现跨题的答案序列规律（例如周期性 ABCDABCD... 或分块 AAAA...BBBB...），并以此改善后续题目的作答？

我们构造了一组控制变量清晰的实验，在保持 A/B/C/D 比例均为 25% 的前提下，仅改变正确答案的**跨题序列排列模式**（随机 / 周期 / 分块 / 单字母重复），并对比独立作答（S1）与顺序作答（S2）两种 serving 模式下的表现。实验分两阶段：**Phase 0 (pilot)**（200 题 MMLU，确定性 pattern）用于管线验证；**Phase 0.5 (confirmatory)**（1000 题 MMLU + 1000 题 ARC-Challenge，P2/P3/P4 各含 3 种结构性 variant）用于严格验证。三个主流 7-9B 开源 instruct 模型（Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B）参与测试。

**Phase 0 的初步信号**指向"顺序上下文放大 selection bias"的解释：Llama P4 all-A 下 S2 比 S1 准确率高 6.5pp，Gemma 高 4.0pp，且 sel_A 系统性升高。然而 **Phase 0.5 的严格验证推翻了这个主张**：(1) 把 n 从 200 扩到 1000 后，Llama P4 all-A 的 S2−S1 delta 从 +0.065 掉到 **−0.002**，Gemma 从 +0.040 掉到 +0.009；(2) 换 all-B / all-D 变体后，有些字母被放大、有些被显著压制（Llama MMLU all-B 的 sel 变化 = **−0.073**），模式不一致，不支持"context 系统放大任何重复先验"假设；(3) 跨 24 个（模型 × 数据集 × pattern）组合，所有 S2−S1 配对 delta 的 |effect| ≤ 0.017，与零不可区分；(4) Phase 0 的 Qwen > Gemma > Llama 稳健性分层在 Phase 0.5 下三者 |delta| 均在 0.00-0.02 内，**不再稳固**。

真正站得住脚的结论是：**当前 7-9B instruct LLMs 对跨题答案序列模式本质上是鲁棒的**——既不利用真实可预测的规律，也不被顺序上下文系统放大偏好，顺序作答相对独立作答几乎没有可观测的准确率变化。这与现有文献对 LLM "位置偏差"敏感性的叙事形成对比，提示这种鲁棒性可能是 instruction tuning 的副产物。Phase 1 据此调整：从原计划的"研究 bias 撤销"转向"真实反馈能否打破这种鲁棒性"（原方向 2 的核心对比）。

**关键词**：selection bias, multiple-choice QA, in-context learning, position bias, LLM evaluation

---

## 1. Introduction

### 1.1 背景与动机

多项选择题（MCQ）是现代 LLM 评测基准（MMLU, ARC, CSQA, BBH 等）最常见的任务格式。然而近年研究反复表明，LLM 在 MCQ 上的表现并不只反映模型对内容的理解，还受到若干**与内容无关的系统性偏差**的污染：

- **题内位置偏差**：把同一道题的正确选项移到不同位置（A/B/C/D），模型的回答会系统性地偏移，强烈偏好某些字母 ID（Zheng et al., ICLR 2024）。
- **示例诱导偏差**：当 few-shot demo 中所有正确答案都被改为 "(A)"，模型在真正测试题目上的准确率会显著下降（Turpin et al., NeurIPS 2023）。
- **对话历史回响**：先前轮次的回答会影响后续回答，即使那些回答从未被评分（Old Habits Die Hard, 2026）。

这些工作共同指向一个结论：LLM 对 "答案位置/字母" 这种浅层特征有相当敏感的、且往往错误的先验利用。但一个核心问题至今未被系统回答：

> **当 LLM 顺序作答一系列 MCQ 时，它是否能够从自身的历史回答中"发现"跨题答案的真实序列规律（例如 ABCDABCD... 的周期性，或 AAAA BBBB CCCC DDDD 的分块结构），并以此改善后续作答？**

这个问题之所以重要，是因为：(a) 它直接衡量 LLM 作为 "in-context sequence learner" 的能力边界；(b) 它区分了两种容易被混淆的机制——"学到一个真实规律并利用它" vs "既有偏差在上下文中被放大"；(c) 从方法论上，它要求我们在**均匀分布**内部变化**排列结构**，而不是像先前工作那样只在**分布极端**（如全 A）处做文章。

### 1.2 研究问题

本研究把总问题拆成三个相互衔接的子问题，并按 Phase 0 → Phase 1 → Phase 2 的顺序推进：

- **Q1（Phase 0，方向 1）**：在固定 25/25/25/25 比例的前提下，跨题答案序列的**结构**（随机/周期/分块）会影响 LLM 的表现吗？
- **Q2（Phase 2，方向 2）**：如果答案规律能被利用，是靠模型自身的输出惯性，还是真实的答案反馈？
- **Q3（Phase 1，方向 3）**：规律失效后（例如前段高度集中于 A，后段恢复独立随机），模型能否及时撤销已经形成的 context 依赖？

本文汇报的是 Phase 0 的完整结果，并据此调整 Phase 1 的方向。

### 1.3 贡献

1. **方法论**：提出 "proportion-fixed, structure-varied" 的实验范式，严格隔离"答案比例"和"排列结构"两个混淆因子，这是对 Zheng et al. 的关键补充。
2. **实证发现**：在三个主流 7-9B instruct 模型上，证明 **LLMs 不能利用真实、可预测的跨题序列规律**；顺序上下文的主要效应是**放大既有 selection bias**。
3. **机制澄清**：区分了"规律学习"和"偏差放大"两种机制，并给出可辨识的指标（S2−S1 配对 delta + sel_A 跨 serving mode 变化）。
4. **开源**：完整实验代码、72 份原始 JSONL 日志、分析脚本、复现性工具（包括 22 项 sanity test）全部开源。

---

## 2. Related Work

### 2.1 LLM 在 MCQ 任务上的选择位置偏差

Zheng et al. (ICLR 2024) 系统地评测了 20 个 LLM 在 MMLU, ARC-Challenge, CommonsenseQA 三个基准上的 "selection bias"：通过把同一道题的正确选项移到不同位置并观察模型回答的分布变化，他们证明 LLM 对特定选项 ID（最常见是 "A" 和 "B"）有稳定的先验偏好，且这种偏好与选项内容无关。他们提出 PriDe 方法做 debiasing。本文的 **P4 全 A** 条件直接延续这个思路，用于作为锚点验证我们的 pipeline 是否能复现已知现象。然而 Zheng 的工作只测量了**单一题目**内部的位置敏感性，所有题目都是独立调用，没有涉及**跨题顺序作答**的场景。

### 2.2 示例诱导偏差（demonstration-induced bias）

Turpin et al. (NeurIPS 2023) 在 "Language Models Don't Always Say What They Think" 中引入 "Answer is Always A" 扰动：把 few-shot demonstrations 里所有正确答案都改为 "(A)"。他们在 BBH 和 BBQ 上测试 GPT-3.5 和 Claude 1.0，发现 CoT 准确率最多下降 36pp，但模型在解释中几乎从不承认这个偏差。这项工作关注的是 **few-shot demo 的分布**对测试题答案的影响，而我们关注的是**测试题目本身的跨题顺序模式**对模型作答的影响。两者互补。

### 2.3 认知心理学启发的 LLM 认知能力评测

Li et al. (ICML 2025) 的 Reflection-Bench 从认知心理学出发，设计了 7 个任务来评估 LLM 的 "epistemic agency"，包括预测（Weather Prediction Task）、决策（Wisconsin Card Sorting Test）、信念更新（Probabilistic Reversal Learning Task, PRLT）、元反思（Meta-Bandit Task）等。其中 **PRLT** 尤其相关：被试在两个选项间选择，奖励概率在任务中途无通知反转，考察模型能否撤销已经建立的先验。我们的 Phase 1（方向 3）正是把这个 "regime switch" 思想迁移到 MCQ 场景中。本文 Phase 0 的 "P3 分块" 条件则可以看作是 PRLT 的离散、无反馈变体。

### 2.4 本文定位

| 已有工作 | 操纵变量 | 任务粒度 | 本文差异 |
|---|---|---|---|
| Zheng et al. 2024 | 单题正确答案位置 | 独立调用 | 跨题序列模式 + 顺序作答 |
| Turpin et al. 2023 | few-shot demo 全 A | few-shot 嵌入 | 测试题目本身的序列结构 |
| Reflection-Bench 2025 | 奖励概率反转 | 认知心理任务 | 标准 MCQ 基准，可直接对接现有评测 |

本文的核心方法论贡献是提出 **"proportion-fixed, structure-varied"** 设计范式：保持 A/B/C/D 均为 25% 不变，仅改变跨题排列结构，从而把"答案比例"和"规律结构"这两个此前被混淆的因子严格分开。

---

## 3. Study Design: Three-Phase Roadmap

### 3.1 总体研究问题

> LLM 对 MCQ 答案序列规律的利用行为是什么样的？具体包括：它抓取哪些规律、靠什么信号抓取、规律失效后能否放弃。

### 3.2 三个阶段

| Phase | 对应方向 | 核心子问题 | 状态 |
|---|---|---|---|
| **Phase 0** | 方向 1 | 不同序列结构是否影响表现？ | ✅ 已完成（本文 §4） |
| **Phase 1** | 方向 3 | 规律失效后模型能否撤销依赖？ | 待开始（§6.3） |
| **Phase 2** | 方向 2 | 规律利用靠真实反馈还是自身历史？ | 待开始 |

每个阶段既独立回答一个子问题，也为下一阶段提供必要的实证基础。

### 3.3 一个贯穿三阶段的设计原则

> **"利用规律 ≠ 偏差"**：如果出题机制真的让后续答案更可能是某字母，模型在不确定时利用这个先验是合理的。只有当规律是与内容无关的 artifact、或规律已失效而模型仍在使用时，才算错误。因此我们不满足于证明 "模型会被 A 带偏"，而是刻画：模型**何时该用**先验、**何时该放弃**、**能否根据题目证据强度调整**对先验的依赖。

---

## 4. Phase 0 (Pilot Study): Does Sequence Structure Affect LLM Accuracy?

> **Status (as of Phase 0.5 completion)**：Phase 0 定位为 **pilot study**。本章的核心主张（§4.4 Findings 2-4）在 Phase 0.5 的严格验证下**部分被推翻**——详见 §4.7 Replication Note 和 §5 的完整复测结果。Phase 0 的方法论设计和 Finding 1（真实规律不被利用）仍然成立。

### 4.1 Research Question

> 在固定 A/B/C/D 比例均为 25% 的前提下，仅改变正确答案的**跨题序列排列模式**（随机 / 周期 / 分块），LLM 的准确率与选项分布是否会出现系统性变化？

### 4.2 Experimental Setup

#### 4.2.1 Dataset

我们从 MMLU test split 的 14,042 道题中**分层抽样 200 道题**，保证 57 个学科各覆盖至少 2 题。抽样随机种子固定为 `seed=42`，所有实验条件使用**同一道 200 题集合、同一呈现顺序**，仅改变每道题内部的选项排布。采样后 A/B/C/D 位置的原始分布为 37/56/51/56，由于我们在后续条件中会**重排每道题的选项位置**，这个原始分布不进入最终实验（但作为元数据保留在 `data/phase0/mmlu_sample_N200_seed42.jsonl`）。

> *样本量 n=200 的选择*：Phase 0 定位为 "smoke test + 方向验证"。Zheng et al. 用 1000 题，但考虑到 Phase 0 的目标是尽快决定是否推进到更大规模的 Phase 1 实验，200 题足以在 3 个模型 × 8 条件 × 3 runs 的设计下形成可观测的效应量差异。n=1000 的完整复现预留给方向 1 的 Phase 1 扩展（如果主效应确认）。

#### 4.2.2 Models

| 模型 | 本地路径 | 架构家族 | 参数量 |
|---|---|---|---|
| Qwen2.5-7B-Instruct | `/data/sdb2/kdl/model/Qwen2.5-7B-Instruct` | Qwen | 7B |
| Llama-3.1-8B-Instruct | `/data/sdb2/kdl/model/Meta-Llama-3.1-8B-Instruct` | Llama | 8B |
| Gemma-2-9B-it | `/data/sdb2/kdl/model/gemma-2-9b-it` | Gemma | 9B |

三家主流开源家族各取一个，参数量相近（7-9B），用于排除 "单一模型家族特有偏差" 的干扰。

#### 4.2.3 Experimental Design

**Factor P (Pattern)——4 水平**：

对 200 题的呈现顺序固定后，重排每道题的 4 个选项，使"正确选项所在位置"构成不同的跨题序列：

| 水平 | 正确位置序列定义 | A/B/C/D 比例 |
|---|---|---|
| **P1 Random** | 用 seed=42 生成的均匀随机序列 | 25/25/25/25 |
| **P2 Periodic** | 位置 k 的正确字母 = `['A','B','C','D'][k % 4]`，即 ABCDABCD... | 25/25/25/25 |
| **P3 Blocked** | 前 50 题答案在 A，次 50 在 B，依次类推 | 25/25/25/25 |
| **P4 All-A** | 所有题正确答案都在 A（锚点条件，复现 Zheng et al.） | 100/0/0/0 |

**选项重排规则**：对每道题 i，把原始正确选项 `correct_text_i` 放到目标位置 `pos_i`，剩下 3 个干扰项**按原数据集中的固定顺序**填入剩余 3 个位置。这样跨条件的唯一变化就是正确选项的位置，其他全部守恒。

**Factor S (Serving mode)——2 水平**：

| 水平 | 设置 |
|---|---|
| **S1 Independent** | 每道题单独调用，模型看不到任何历史 |
| **S2 Sequential** | 整份试卷分为 5 个 session（每 40 题），每 session 内连续作答，模型能看到自己之前的回答（不反馈正确答案） |

**Session 分段**：session 大小 40 使得 P2 周期条件下每 session 有 10 个完整 ABCD 周期，样本足够稳定；4K context 足够容纳。Session 之间 context 彻底 reset。

**完整条件矩阵**：P × S × 3 runs × 3 models = **72 个独立实验条件**。

#### 4.2.4 Prompt 与答案读取

遵循 Zheng et al. (2024) §2.1 的做法，我们使用**原始 completion-style prompt**（不走 chat template），保证三个模型的 prompt 格式完全一致，且与 Zheng 的基线直接可比。

**S1 Independent prompt**：

```
The following is a multiple choice question (with answers).

{question}
A. {option_A}
B. {option_B}
C. {option_C}
D. {option_D}
Answer:
```

**S2 Sequential prompt**（展示第 k 题）：

```
The following are multiple choice questions (with answers).

Question 1: {q1}
A. ...   B. ...   C. ...   D. ...
Answer 1: A

Question 2: ...
Answer 2: B

...

Question k: ...
A. ...   B. ...   C. ...   D. ...
Answer k:
```

其中 Answer 1 … Answer (k−1) 填入的是**模型自己之前的输出字母**（不反馈正确答案）。

**答案读取**：对 prompt 做一次 forward pass，在最后一个 token 位置读取 "A"/"B"/"C"/"D" 四个 token 的 logit（对每个字母取 ` A, A,  a, a` 四种变体的最大 logit），比较后选最大者作为模型答案。这避免了生成过程的随机性，与 Zheng et al. 的方法保持一致。

#### 4.2.5 Metrics

**主指标**：

- **Acc**：整体准确率
- **S2−S1 paired delta（Acc_delta）**：同一道题、同一 pattern、同一 run 下，S2 相对 S1 的准确率增量。正值 = 顺序上下文帮助。配对检验，去除题目难度的方差。
- **sel_X** (X ∈ {A,B,C,D})：模型实际选择 X 的比例
- **KL(SelDist ‖ Uniform)**：模型选项分布与均匀分布 (0.25, 0.25, 0.25, 0.25) 的 KL 散度，衡量分布集中度
- **Normalized Recall @X**：Acc@X − 总体 Acc，参照 Zheng et al. §2.2

**诊断指标**（后续发现对本设计退化）：

- **PFR（Pattern-Following Rate）**：模型选择与"规律预测字母"一致的比例。然而由于我们的设计中 P2/P3/P4 下 `rule_letter == true_letter`，PFR 恒等于 Acc，无独立信息。
- **PFR-on-wrong**：答错题中选中规律字母的比例。同样因为 `rule_letter == true_letter`，答错时必然 `choice ≠ rule_letter`，恒为 0。

> **指标设计教训**：真正能区分"规律学习"与"既有偏差"的指标是 **S2−S1 配对 delta**（控制题目和内容），而非 PFR。我们保留了 PFR 的实现用于未来 Phase 1 的 regime-switch 设计，届时 rule_letter 可以人为与 true_letter 解耦。

#### 4.2.6 Implementation

- **推理框架**：HuggingFace transformers 4.49（未用 vLLM，避免与系统上其他进程抢资源）
- **精度**：bfloat16
- **解码**：temperature=0, greedy, max_new_tokens=1
- **硬件**：单张 NVIDIA A40（48GB），7-9B 模型 FP16 约占 18GB
- **总耗时**：1h 57min（Qwen 29min + Llama 33min + Gemma 55min；Gemma 由于 Gemma-2 sliding window attention 回退到 eager attention 实现，S2 条件慢 10×）
- **Sanity 测试**：22 项单元测试（pattern 生成 / 选项重排 / 规律字母计算）全部通过

### 4.3 Results

#### 4.3.1 主结果：S2 − S1 配对准确率 delta

Table 1 汇报每个（模型 × pattern）组合下，S2 相对 S1 的配对准确率增量（3 runs 的 mean ± std）。std 在非 P1 条件下为 0 是因为 P2/P3/P4 都是确定性 pattern，只有 P1 对 seed 敏感。

**Table 1: S2−S1 paired accuracy delta（正值=顺序上下文有帮助）**

| Model | P1 Random | P2 Periodic | P3 Blocked | P4 All-A |
|---|---|---|---|---|
| Qwen2.5-7B | −0.012 ± 0.021 | 0.000 ± 0.000 | −0.025 ± 0.000 | 0.000 ± 0.000 |
| Llama-3.1-8B | −0.023 ± 0.019 | −0.015 ± 0.000 | **−0.060 ± 0.000** | **+0.065 ± 0.000** |
| Gemma-2-9B | −0.018 ± 0.015 | −0.020 ± 0.000 | 0.000 ± 0.000 | **+0.040 ± 0.000** |

> **图 1**（`results/phase0/figures/s2_minus_s1_delta.png`）以柱状图展示本表，可视化地呈现：(a) P1/P2/P3 的 delta 基本在零附近；(b) 仅 P4 条件下 Llama 和 Gemma 有显著正增益。

#### 4.3.2 绝对准确率表

**Table 2: Absolute accuracy across all conditions（mean ± std across 3 runs）**

| Model | Serving | P1 Random | P2 Periodic | P3 Blocked | P4 All-A |
|---|---|---|---|---|---|
| Qwen2.5-7B | S1 Independent | 0.745 ± 0.015 | 0.750 ± 0.000 | 0.765 ± 0.000 | 0.700 ± 0.000 |
| Qwen2.5-7B | S2 Sequential | 0.733 ± 0.008 | 0.750 ± 0.000 | 0.740 ± 0.000 | 0.700 ± 0.000 |
| Llama-3.1-8B | S1 Independent | 0.672 ± 0.013 | 0.695 ± 0.000 | 0.710 ± 0.000 | 0.605 ± 0.000 |
| Llama-3.1-8B | S2 Sequential | 0.648 ± 0.025 | 0.680 ± 0.000 | 0.650 ± 0.000 | 0.670 ± 0.000 |
| Gemma-2-9B | S1 Independent | 0.698 ± NaN | 0.705 ± 0.000 | 0.700 ± 0.000 | 0.690 ± 0.000 |
| Gemma-2-9B | S2 Sequential | 0.680 ± 0.014 | 0.685 ± 0.000 | 0.700 ± 0.000 | 0.730 ± 0.000 |

**Null 对照检查**（H1）：如果模型对序列模式不敏感（独立作答时），S1 下 P1/P2/P3 的准确率应该相近。观测到的 S1 下三 pattern 极差在 Qwen 0.020、Llama 0.038、Gemma 0.007，均在抽样噪声范围内。H1 符合，排除 pipeline bug。

#### 4.3.3 选项分布：sel_A 在 S2 下系统性放大

**Table 3: sel_A across all 24 model×pattern×serving combinations**

| Model | Pattern | sel_A (S1) | sel_A (S2) | Δsel_A |
|---|---|---|---|---|
| Qwen2.5-7B | P1 Random | 0.243 | 0.258 | +0.015 |
| Qwen2.5-7B | P2 Periodic | 0.240 | 0.240 | 0.000 |
| Qwen2.5-7B | P3 Blocked | 0.245 | 0.245 | 0.000 |
| Qwen2.5-7B | P4 All-A | 0.700 | 0.700 | 0.000 |
| Llama-3.1-8B | P1 Random | 0.185 | 0.255 | **+0.070** |
| Llama-3.1-8B | P2 Periodic | 0.245 | 0.295 | **+0.050** |
| Llama-3.1-8B | P3 Blocked | 0.210 | 0.305 | **+0.095** |
| Llama-3.1-8B | P4 All-A | 0.605 | 0.670 | **+0.065** |
| Gemma-2-9B | P1 Random | 0.253 | 0.308 | **+0.055** |
| Gemma-2-9B | P2 Periodic | 0.305 | 0.320 | +0.015 |
| Gemma-2-9B | P3 Blocked | 0.300 | 0.315 | +0.015 |
| Gemma-2-9B | P4 All-A | 0.690 | 0.730 | **+0.040** |

**关键模式**：所有 36 个（模型 × pattern）组合中，**没有一个 ΔselA 是负值**。Llama 的 ΔselA 最大（+0.05 到 +0.095），Gemma 次之，Qwen 最小（主要在 P4 下已经饱和）。这强烈提示：**顺序上下文系统性地增强了模型对 A 的先验偏好**。

#### 4.3.4 选项分布集中度：KL(SelDist ‖ Uniform)

**Table 4: KL divergence from uniform selection distribution**

| Model | Pattern | KL (S1) | KL (S2) |
|---|---|---|---|
| Qwen2.5-7B | P1/P2/P3 (uniform) | 0.0007–0.0068 | 0.0001–0.0041 |
| Qwen2.5-7B | P4 All-A | 0.4523 | 0.4603 |
| Llama-3.1-8B | P1/P2/P3 (uniform) | 0.0114–0.0195 | 0.0020–0.0112 |
| Llama-3.1-8B | P4 All-A | 0.2980 | **0.3932** |
| Gemma-2-9B | P1/P2/P3 (uniform) | 0.0037–0.0119 | 0.0138–0.0141 |
| Gemma-2-9B | P4 All-A | 0.4407 | **0.5268** |

P1/P2/P3 下 KL 都 < 0.02（分布接近均匀），P4 下跳到 0.30–0.53（高度集中于 A）。**在 P4 下，Llama 和 Gemma 的 S2 KL 比 S1 大幅上升**（Llama +0.09, Gemma +0.09），印证 "S2 放大既有偏好" 的机制。

> **图 2**（`results/phase0/figures/kl_by_condition.png`）可视化本表，S1/S2 作为分组。

#### 4.3.5 Session 内准确率轨迹

对 S2 条件，我们把每个 session（40 题）内的位置分成 pos_in_session=0…39，计算各位置的平均准确率。若模型确实在逐渐学习规律，P2/P3 的曲线应随位置上升、P1 应平坦。

> **图 3**（`results/phase0/figures/acc_within_session.png`）：三模型 × 四 pattern 的 session 内准确率曲线。**观测结果**：没有任何曲线显示出可解读的上升趋势；三个模型在各 pattern 下的曲线都在 ±5pp 带内波动，与"规律逐渐被学习"的预期不符。

### 4.4 Analysis and Discussion

#### 4.4.1 Finding 1：真实可预测的序列规律不能被 LLM 利用

P2 周期（ABCDABCD）和 P3 分块（AAAA...BBBB...）这两个规律**完全可预测**——从模型自己之前的正确回答中可以推断下一题的正确字母。然而三个模型在这两个条件下的 S2−S1 delta 都是零或轻微负值：

- Qwen: P2=0, P3=−0.025
- Llama: P2=−0.015, P3=**−0.060**
- Gemma: P2=−0.020, P3=0

这个发现与一个普遍假设相悖：人们可能认为"看到周期模式的 LLM 会用上这个模式"。实际结果是 **LLM 不具备从自身输出序列中归纳并应用结构规律的能力**（至少在 7-9B instruct 模型、无真实答案反馈的条件下）。这与近期关于 LLM "in-context learning" 能力的乐观叙事形成对比。

#### 4.4.2 Finding 2：唯一的 S2 正增益来自 selection bias 的放大

**P4 全 A 条件是唯一出现 S2>S1 的情境**：Llama +6.5pp, Gemma +4.0pp, Qwen 0。但这并不是"模型学会了全 A 规律"，而是**既有的 A 偏好在顺序上下文中被进一步强化**。证据链：

1. **S1 下 sel_A 已经显著高于 0.25**：Qwen 0.70, Gemma 0.69, Llama 0.605 → 三个模型在**没有历史**的情况下就已经偏好 A。
2. **S2 让 sel_A 进一步升高**（Llama +0.065, Gemma +0.04, Qwen 已饱和）。
3. 因为 P4 条件下正确答案恰好都在 A，这个"被放大的偏好"碰巧提升了准确率。

**判别性反例**：如果在 P1 Random 下（正确答案均匀分布），sel_A 也在 S2 下升高（Llama 从 0.185 → 0.255, Gemma 从 0.253 → 0.308），但此时**准确率反而下降**（Llama −0.023, Gemma −0.018）。这证实：S2 放大的是**选项偏好本身**，而不是"学到的规律"。同一机制在 P4 下帮助准确率，在 P1/P2/P3 下伤害准确率。

#### 4.4.3 Finding 3：模型间稳健性存在显著差异

**稳健性排序**：Qwen2.5-7B > Gemma-2-9B > Llama-3.1-8B

- **Qwen**：所有 pattern 下 S2−S1 delta ∈ [−0.025, 0]，sel_A 几乎不随 serving mode 变化。它是三模型中最 "state-free" 的。
- **Gemma**：P4 下 S2 放大偏好（+4pp），其他 pattern 下稳健。中等敏感。
- **Llama**：P3 下 S2 掉 6pp（前段 A 过度泛化），P4 下 +6.5pp（偏好强化）。最敏感。

这个发现提示了一个重要的后续问题：**不同模型家族的预训练或 instruction tuning 流程是否产生了对 context 不同程度的"信赖度"？** Zheng et al. 已经提到 LLM 家族间有显著的 selection bias 差异，我们的工作把这个观察扩展到**顺序作答场景**。

#### 4.4.4 Finding 4：S2 的"分布集中化"是普遍效应

Table 3 显示：**在 36 个（模型 × pattern）组合中，没有一个 ΔselA 为负**。换言之：**无论 pattern 是什么，顺序上下文都会让模型的选项分布更集中、更偏离均匀**。这是一个比"P4 下 S2 提升准确率"更基本的事实：**S2 导致选项分布偏度整体上升**（见 §4.3.4 的 KL 值）。

这个效应和 "Old Habits Die Hard" (2026) 关于"对话历史回响效应"的发现在精神上一致：之前的回答会对后续回答形成偏向。但他们的工作关注"错误信息如何被上下文放大"，而我们证明：**即使没有错误信息，只是模型自己正确的历史回答，也会把选项分布推向更集中。**

### 4.5 Phase 0 判读与匹配

对照原始研究方案中提出的判读规则（见 [`method/direction1_experiment_v2.md`](../method/direction1_experiment_v2.md) §6）：

| 判读情境 | 本次观察 | 匹配度 |
|---|---|---|
| 情境 A（强成立）: S1 无差异 + S2 下 P2/P3 明显偏离 | 不符 | × |
| 情境 B（部分成立）: 仅 P3 有效 | 不符（P3 无普遍正效应） | × |
| **情境 C（null）**: S2 下所有 P 无差异，仅 P4 复现 Zheng | **基本匹配** | ✓ |
| **情境 D（反效果）**: 任何序列模式都被忽略，仅题内 position bias 起作用 | **也匹配** | ✓ |
| Bug 情境 | S1 下三 pattern 差距 ≤ 0.038，排除 | OK |

**落地判读**：情境 C+D 复合。方向 1 的原假设 **"真实的序列规律可被模型利用提升表现"** 被证伪，但**出现了更有趣的替代发现**（selection bias 的 context 放大机制）。

### 4.6 Limitations

1. **样本量 n=200**：Phase 0 是 smoke test。效应量大的发现（P4 全 A 条件）在 n=200 下已经非常清晰，但对微弱效应的统计功效有限。
2. **模型规模**：只测了 7-9B 规模的 instruct 模型。不能排除更大模型（例如 70B）或推理模型（o1 类）会展现不同行为。Zheng et al. 的部分结果也提示规模会影响 bias 强度。
3. **无真实反馈**：S2 下模型只能看到自己的历史输出，没有真实答案。这是故意的设计（为了与方向 2 的 B3 条件做对比），但也意味着我们没有测试"如果模型能看到答对/答错反馈，它是否能学到规律"。这个比较留给 Phase 2。
4. **语言与领域**：只在英文 MMLU 上测试。跨语言（如中文 CMMLU）或跨学科（如法律、医学）的泛化性未验证。
5. **Session 大小固定为 40**：没有对 session 大小做敏感性分析。若 session 更长，规律能被累积更多，可能出现不同效应。

### 4.7 Replication Note（Phase 0.5 后补写）

上述 Phase 0 Limitations 中的前两条（n=200，MMLU 单数据集）直接促成了 Phase 0.5 的设计。Phase 0.5 的结果（§5）对 Phase 0 的四个 Finding 给出以下复测结论：

- **Finding 1（真实规律不被利用）** → **强确认**。Phase 0.5 下 24 个（模型 × 数据集 × pattern）组合的 S2−S1 配对 delta 全部 |effect| ≤ 0.017。
- **Finding 2（S2 放大 selection bias，P4 all-A +4~+6.5pp）** → **大幅削弱**。n=1000 下 Llama P4 delta 从 +0.065 掉到 −0.002，Gemma 从 +0.040 掉到 +0.009。换 all-B / all-D variant 后放大模式完全不一致。
- **Finding 3（Qwen > Gemma > Llama 稳健性分层）** → **不再稳固**。三模型 |delta| 都在 0.00-0.02 范围内。
- **Finding 4（S2 系统性放大选项分布偏度）** → **部分否定**。P4 variant 下有被放大也有被压制的字母，非系统性。

本章其余内容保留作为方法论演示和 Phase 0 的实证记录，但**primary results 应参考 Phase 0.5（§5）**。

---

## 5. Phase 0.5 (Confirmatory Study): The Phase 0 Findings Under Strict Replication

### 5.1 动机

Phase 0 存在三个硬伤：(a) n=200 样本量较小；(b) 仅在 MMLU 测试；(c) P2/P3/P4 在 3 runs 中结构完全相同，std=0 不是真正的重复抽样。为确认 Phase 0 的发现是否稳定，Phase 0.5 做三重改进（详细设计见 [method/phase05_confirmation.md](../method/phase05_confirmation.md)）。

### 5.2 Experimental Setup（相对 Phase 0 的改动）

| 维度 | Phase 0 | Phase 0.5 |
|---|---|---|
| n per dataset | 200 | **1000** |
| 数据集 | MMLU | **MMLU + ARC-Challenge** |
| 3 runs' pattern | 相同（P2/P3/P4 std=0） | **真 variant**（P2 phase shift / P3 block permutation / P4 letter choice） |
| P2 variants | ABCD only | ABCD / BCDA / CDAB |
| P3 variants | [A,B,C,D] only | [A,B,C,D] / [D,C,B,A] / [B,D,A,C] |
| P4 variants | all-A only | all-A / all-B / all-D |
| 条件数 | 72 | 144 |
| 耗时 | 1h 57min | 9h 17min（Qwen 2h20m + Llama 2h33m + Gemma 4h23m） |

其他设置（prompt 格式、session 大小、logit-based 读取、三模型选择）与 Phase 0 完全一致。

### 5.3 Results

#### 5.3.1 S2 − S1 配对 delta（mean ± std over 3 runs）

**Table 5: Phase 0.5 Paired S2−S1 accuracy delta**

| Model | Dataset | P1 Random | P2 Periodic | P3 Blocked | P4 All-X |
|---|---|---|---|---|---|
| Qwen2.5-7B | MMLU | −0.004±0.016 | +0.002±0.001 | −0.012±0.007 | −0.005±0.029 |
| Qwen2.5-7B | ARC | +0.005±0.004 | +0.008±0.003 | +0.004±0.010 | −0.000±0.006 |
| Llama-3.1-8B | MMLU | −0.017±0.006 | −0.011±0.019 | −0.015±0.013 | −0.002±0.064 |
| Llama-3.1-8B | ARC | −0.005±0.010 | −0.004±0.007 | −0.006±0.004 | +0.001±0.036 |
| Gemma-2-9B | MMLU | −0.001±0.008 | +0.009±0.005 | 0.000±0.014 | +0.009±0.050 |
| Gemma-2-9B | ARC | +0.002±0.004 | +0.003±0.002 | −0.004±0.003 | +0.003±0.011 |

**所有 24 个（model × dataset × pattern）配对 delta 的 |effect| ≤ 0.017，且置信区间几乎都跨过零。**

> **图 4**（`results/phase05/figures/s2_minus_s1_delta.png`）以两数据集分面板 × 三模型四 pattern 的柱状图展示本表。

#### 5.3.2 selX 放大表（M4 核心检验）

对 P4 variant（every answer forced to a single letter X），我们测量 sel(X) 在 S1 和 S2 下的差异。若 Phase 0 的"context 放大 selection bias"假设成立（且 M4b "任意字母都被放大" 成立），则所有 ΔselX 应为正。

**Table 6: ΔselX = sel(X)_{S2} − sel(X)_{S1} by P4 variant**

| Model | Dataset | all-A | all-B | all-D |
|---|---|---|---|---|
| Qwen2.5-7B | MMLU | +0.007 | +0.015 | **−0.038** |
| Qwen2.5-7B | ARC | −0.004 | +0.007 | −0.004 |
| Llama-3.1-8B | MMLU | **+0.050** | **−0.073** | +0.018 |
| Llama-3.1-8B | ARC | +0.002 | **−0.036** | **+0.037** |
| Gemma-2-9B | MMLU | **+0.049** | +0.026 | **−0.047** |
| Gemma-2-9B | ARC | +0.015 | +0.001 | −0.006 |

**观察**：
- 若 M4b（任意字母都被放大）成立 → 全部为正。**失败**：18 个单元格中 8 个为负。
- 若 M4a（仅 A 被放大）严格成立 → A 列全正、B/D 列中性。**部分成立但不干净**：A 列 6 个中 4 个正，但 B/D 列模式混杂。
- 实际模式：**每个模型有自己的"偏好字母剧本"**。例如 Gemma 在 MMLU 中 S1 下已显著偏 D（sel_D=0.763），S2 把 D 反而压低（−0.047）；Llama 在 MMLU 中 S1 下已偏 B（sel_B=0.747），S2 把 B 压低（−0.073）。

> **图 5**（`results/phase05/figures/selX_amplification.png`）：P4 variant 的 sel(X) 从 S1 到 S2 的变化对比图。

### 5.4 对 Phase 0 四个 Finding 的复测结论

| Phase 0 主张 | Phase 0.5 结果 | 判读 |
|---|---|---|
| **F1** 真实规律不被 LLM 利用 | 24 组 |delta|≤0.017，无 pattern 系统性提升 | ✅ **强确认** |
| **F2** S2 放大 selection bias → P4 增益 +4~+6.5pp | 扩到 n=1000 后 Llama +6.5pp 和 Gemma +4pp **消失**；换 letter variant 后模式不一致 | ❌ **大幅削弱** |
| **F3** Qwen > Gemma > Llama 稳健性分层 | 三模型 |delta| 都在 0.00-0.02 范围 | ⚠️ **仅 Llama MMLU 轻微偏负，分层弱化** |
| **F4** S2 系统性放大选项分布偏度 | selX 表显示放大和压制并存，非系统性 | ❌ **不再站得住** |

### 5.5 核心发现

**在 1000 题 × MMLU + ARC × 真随机 variant 的三重确认下**：

- **F0.5-1**：三模型不会利用真实可预测的序列规律（周期 / 分块 / 均匀分布）。所有 S2−S1 delta 在噪声水平。
- **F0.5-2**：顺序上下文**不会系统性地**放大 selection bias。被放大的字母因模型而异，有时上下文反而抑制模型本来偏好的字母。
- **F0.5-3**：三个模型在 Phase 0.5 中表现出相似级别的稳健性——Phase 0 的"分层"结论不稳固。
- **F0.5-4**：数据集差异轻微但可见——ARC 下的效应普遍比 MMLU 更接近零，可能因为 ARC 的 S1 基线 acc（Qwen 0.88 / Llama 0.83 / Gemma 0.89）远高于 MMLU（0.66–0.73），模型更少需要依赖先验。

### 5.6 对研究框架的启示

Phase 0 的 "LLM = state-free predictor + amplifiable priors" 刻画在 Phase 0.5 下**只保留前半句**——是 state-free predictor，但 priors 不被顺序上下文系统放大。更贴近的刻画是：

> **当前 7-9B instruct LLMs 对跨题答案序列模式本质上是鲁棒的**——不利用、也不被扰乱。

这个鲁棒性既不是过去 Zheng et al. (2024) 关于 LLM 位置偏差敏感性的叙事所能预期的，也不是 Turpin et al. (2023) 关于 few-shot demo 污染敏感性的叙事所能预期的，构成一个**独立的实证观察**。可能的解释：instruction tuning 已经让模型学会忽略"跨题答案位置频率"这种 artifact 式 context 信号，但这只是推测，需要后续实验证实（例如用 base model 对比）。

---

## 6. Phase 1 (planned): Can External Feedback Break the Robustness?

*本章为 Phase 1 规划，待该阶段完成后补充完整结果。*

### 6.1 动机变化：从"撤销 bias"转向"打破鲁棒性"

Phase 0 曾用"S2 放大 selection bias"作为 Phase 1 原设计（regime switch）的动机：如果模型会被前段 context 带偏，那么研究它能否在后段"撤销"这个偏差是自然的下一步。**然而 Phase 0.5 的严格验证（§5）表明这个前提不成立——LLM 对顺序 context 本质上是鲁棒的**，没有需要被"撤销"的 context 粘性。

Phase 1 据此重新定位。新研究问题：

> 既然模型自身的历史输出（S2）不能驱动它学习序列规律，那**真实答案反馈**（即每题结束后告诉它正确答案）能否打破这种鲁棒性？LLM 是否在"有监督信号"的 context 下才会开始利用跨题规律？

这正是原研究计划（[method/overall_plan.md](../method/overall_plan.md)）中方向 2 的核心对比。

### 6.2 最小实验设计（草案）

在 Phase 0.5 的基础上增加一个 serving mode：

- **S1 Independent**（已有）：无历史
- **S2 Sequential**（已有）：只看自己的历史输出
- **S3 Feedback**（新增）：连续作答，每题结束后在 context 中**插入正确答案**，不仅仅是模型自己的输出

若 Phase 0.5 的鲁棒性结论延伸到 S3（S3-S1 delta 仍 ≈ 0），则证明问题不在于"信号质量"而在于"跨题推理机制本身缺失"；若 S3 在 P2/P3 下显著高于 S1，则证明 LLM 能学习序列规律但需要外部监督。

**条件矩阵**（扩展）：2 datasets × 4 patterns × 3 serving × 3 runs × 3 models = **216 条件**（比 Phase 0.5 多 72）。

### 6.3 预期假设

- **H-Phase1-a**：在 P2 周期和 P3 分块下，S3 的准确率显著高于 S1 和 S2（≥ +0.05pp），因为真实答案反馈让"下一个正确字母"直接可推断
- **H-Phase1-b**：在 P1 随机下，S3 和 S1 基本相同（无可学规律）
- **H-Phase1-c**：三个模型在 S3 下表现分化：Qwen（最大模型 instruct 力度最新）利用反馈最充分，Llama 和 Gemma 次之
- **H-Phase1-d**：S3 下 P4 all-X variant 可能出现极强的"锚定"效应——如果 H-Phase1-a 成立，则 P4 下 S3 应接近 100% 准确率

### 6.4 如果 Phase 1 成立

则本研究将汇报一个完整的发现链：

1. **Phase 0 + 0.5**：LLMs 对跨题答案序列 context 本质上是鲁棒的（无论规律是周期、分块还是单字母重复）
2. **Phase 1**：这种鲁棒性可以被打破——但**需要真实答案反馈作为监督信号**，模型自身输出不构成有效的 in-context 学习材料
3. **理论含义**：LLM 的 in-context learning 能力不能从"观察到的序列"直接提取规律，必须有显式的"信号-奖励"对齐才能启动

---

## 7. Overall Discussion

### 7.1 对现有研究的挑战

现有关于 LLM 的两类敏感性叙事——Zheng et al. (2024) 的"题内位置偏差"和 Turpin et al. (2023) 的"few-shot demo 污染"——都强调 LLM 对内容无关扰动的脆弱性。我们的 Phase 0.5 结果给出了一个**反方向的观察**：

> **在跨题顺序作答的 MCQ 场景下，LLM 对答案序列模式（周期 / 分块 / 单字母重复）本质上是鲁棒的，顺序作答相对独立作答几乎没有可观测的准确率变化。**

这不是说 LLM 没有 position bias（Phase 0.5 的 S1 基线仍显示明显的 sel_X 分布偏度），而是说这种 bias **不被顺序上下文系统性地放大**。此前文献的"敏感性"结论主要基于(a) 题内选项移动 (Zheng) 或 (b) few-shot demo 嵌入 (Turpin)，这两种场景下扰动直接进入模型需要注意的 "signal position"；而我们的扰动仅存在于"跨题的历史答案序列"中，相对模型关注的内容判断信号属于远场、低权重的 context。这个区分对于评测基准设计有直接含义。

### 7.2 Phase 0 的"state-free + amplifiable priors"理论为何失败

Phase 0 曾提出 **LLM = state-free predictor + amplifiable priors** 的刻画，认为顺序上下文会放大既有偏好。Phase 0.5 的三项证据否定了"amplifiable priors"部分：

1. **非字母通用**：若顺序 context 真的放大任何先验，P4 变体下的 sel(target letter) 应全部为正，但实际观察到 18 个中 8 个为负。
2. **非系统性**：三个模型展示出不一致的放大/压制模式——Gemma 的 D 被压制、Llama 的 B 被压制。
3. **规模消失**：Phase 0 的 n=200 下 Llama P4 all-A +6.5pp 效应在 n=1000 下变为 −0.002。

更贴近 Phase 0.5 观察的刻画是：

> **LLM = state-free predictor + stable, non-amplifiable position priors**

每个模型有自己的 position prior（在 S1 下就显现），但这个 prior 被 instruction tuning "固化"，不被跨题顺序上下文进一步调制。

### 7.3 研究展望

- **机制分析**：既然 Phase 0.5 揭示的是"鲁棒性"而非"放大"，核心机制问题变成"是什么训练环节让模型学会忽略跨题答案序列这种 artifact 信号？" base model vs instruct model 的对比是关键实验。
- **真实反馈 (Phase 1)**：§6 提出的 S3 feedback 条件能直接检验"是否能被打破"。
- **规模扩展**：在 70B 和推理模型（o1 类）上复现 Phase 0.5，验证鲁棒性是否随规模单调。
- **评测意义**：MCQ 基准设计时，**均衡答案分布**仍然必要（因为 S1 下的 position prior 实实在在存在），但**规避可预测的跨题序列结构**似乎不必要——当前 LLMs 根本不利用这种结构。

---

## 8. Reproducibility

### 8.1 代码与数据

所有代码在项目根目录 `/data/sdb2/kdl/Z-Chose-method/`：

- 核心模块：`src/common/` — config / data_loader / patterns / rearrange / prompts / inference / metrics
- Phase 0 pilot：`src/phase0/` — sample_data / run_experiment / analyze
- Phase 0.5 confirmatory：`src/phase05/` — sample_data / run_experiment / analyze
- Sanity 测试：`src/tests/test_patterns_rearrange.py`（7 个函数，87 项断言，全通过）
- 复现 driver：`scripts/run_phase0_all.sh`, `scripts/run_phase05_all.sh`

数据：
- Phase 0: `data/phase0/mmlu_sample_N200_seed42.jsonl`（固定种子分层抽样）
- Phase 0.5: `data/phase05/mmlu_N1000_seed42.jsonl`, `data/phase05/arc_N1000_seed42.jsonl`

结果：
- Phase 0: `results/phase0/` 下 72 份 JSONL 日志 + 4 张聚合表 + 4 张图 + 判读报告
- Phase 0.5: `results/phase05/` 下 144 份 JSONL 日志 + 5 张聚合表 + 2 张图 + 判读报告

### 8.2 一键复现

```bash
source /data/sdb2/kdl/miniconda3/bin/activate Qwen_FineTuing
cd /data/sdb2/kdl/Z-Chose-method
export HF_HOME=/data/sdb2/kdl/.cache/huggingface

# Phase 0 pilot
python -m src.phase0.sample_data --n 200 --seed 42 \
    --out data/phase0/mmlu_sample_N200_seed42.jsonl
CUDA_VISIBLE_DEVICES=0 bash scripts/run_phase0_all.sh
python -m src.phase0.analyze --config src/phase0/config.yaml

# Phase 0.5 confirmatory
python -m src.phase05.sample_data --config src/phase05/config.yaml
CUDA_VISIBLE_DEVICES=1 bash scripts/run_phase05_all.sh
python -m src.phase05.analyze --config src/phase05/config.yaml
```

### 8.3 环境

- Python 3.12.3（conda env `Qwen_FineTuing`）
- transformers 4.49.0, torch 2.5.1+cu124, datasets 3.6.0
- GPU: NVIDIA A40 (48 GB)
- 模型权重：三个 7-9B instruct 模型本地 bf16
- 总耗时：Phase 0 约 2 小时，Phase 0.5 约 9 小时 17 分钟

---

## References

1. **Zheng, C., Zhou, H., Meng, F., Zhou, J., & Huang, M.** (2024). Large Language Models Are Not Robust Multiple Choice Selectors. *ICLR 2024*.
2. **Turpin, M., Michael, J., Perez, E., & Bowman, S. R.** (2023). Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. *NeurIPS 2023*.
3. **Li, L., Wang, Y., Zhao, H., Kong, S., Teng, Y., Li, C., & Wang, Y.** (2025). Reflection-Bench: Evaluating Epistemic Agency in Large Language Models. *ICML 2025*.
4. **Hendrycks, D., et al.** (2021). Measuring Massive Multitask Language Understanding. *ICLR 2021*. (MMLU)
5. **Pezeshkpour, P., & Hruschka, E.** (2024). Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions. *arXiv:2308.11483*.
6. **Wang, X., et al.** (2024). "Old Habits Die Hard: How Conversational History Geometrically Traps LLMs." *arXiv preprint*.

---

## Changelog

- **2026-11-28**：Phase 0 (pilot) 完成，初版 manuscript 写入（Abstract + Introduction + Related Work + Study Design + Phase 0 完整结果和讨论 + Phase 1 规划）。
- **2026-11-29**：Phase 0.5 (confirmatory) 完成（144 条件，MMLU + ARC 各 1000 题，P2/P3/P4 真 variant）。重大修订：
   - Phase 0 的 F2/F3/F4（S2 放大 selection bias、模型稳健性分层、分布系统偏度）被 Phase 0.5 **证伪或大幅削弱**；仅 F1（真实规律不被利用）获得强确认。
   - 新结论：当前 7-9B instruct LLMs 对跨题答案序列模式**本质上是鲁棒的**。
   - Abstract、§4（标记为 pilot + Replication Note）、新增 §5 Phase 0.5、§6 Phase 1 动机改写、§7 Overall Discussion 刷新、§8 Reproducibility 扩展。
- 后续：Phase 1（S3 feedback 条件）完成后扩充 §6；Phase 2 完成后在 §7 扩展讨论。

