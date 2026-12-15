# 方向 1 实验方案 v2：序列规律对 LLM MCQ 表现的影响

> 这版基于三篇参考论文（Zheng et al. ICLR 2024、Turpin et al. NeurIPS 2023、Li et al. Reflection-Bench ICML 2025）的实验设置，以及本地可用模型重新设计。

## 1. 问题陈述

> 在保持正确答案 A/B/C/D 比例均为 25% 的前提下，仅改变"正确答案位置"的**跨题序列模式**（随机 / 周期 / 分块），LLM 的准确率与选项分布是否会出现系统性变化？

**本研究相对已有工作的差异**：
- **Zheng et al. (2024)** 测的是同一道题里把正确答案放到不同单一位置，属于**题内**位置偏差，且每题独立调用。
- **Turpin et al. (2023)** 测的是**few-shot demo** 里的正确答案全为 A，属于**示例诱导偏差**，测试题仍是常规排布。
- **本研究**测的是**测试题目本身的跨题序列模式**，在固定比例下只改变序列结构，并同时对比独立/顺序作答两种 serving 模式。这是前两篇都没覆盖的角度。

## 2. 核心假设

- **H1（null 对照）**：独立作答下，三种序列模式表现应几乎相同（因为模型看不到序列）。
- **H2（主假设）**：顺序作答下，周期和分块模式会使模型选择分布偏向当前"应该出现"的字母，表现为 PFR > 25%。
- **H3（锚点）**：全 A 条件在两种 serving 下都应复现 Zheng et al. 的位置偏差（A 位置准确率显著偏离平均）。

## 3. 实验设计

### 3.1 数据集：MMLU

**选择理由**：
- Zheng et al. 用 MMLU 作为主基准，4 选项，设置与我们直接可比
- 覆盖 57 个学科、4 大领域（humanities / social sciences / STEM / other），学科多样性抵抗偏差
- 公开可下载（HuggingFace `cais/mmlu`），答案字段标准化为 A/B/C/D 索引
- 本地易复现，不涉及 API 调用

**具体采样**：

- 从 MMLU test split 中**随机抽取 1000 道题**，与 Zheng et al. §2.1 的做法保持一致
- 固定随机种子 `seed=42`，所有条件使用同一道题集合和同一呈现顺序
- 做学科分层：抽取时保证每个学科至少 2 题，避免少数学科主导
- 预留一个 200 题的子集作为 Phase 0 smoke test

### 3.2 自变量

**因子 P（Pattern，4 水平）**

对 1000 题的呈现顺序固定后，重排每道题的 4 个选项，使"正确选项所在位置"构成不同的跨题序列：

| 水平 | 序列定义 | 比例 |
|---|---|---|
| **P1 Random** | 用 `seed=42` 生成的 25/25/25/25 均匀随机序列 | 25/25/25/25 |
| **P2 Periodic** | `[A,B,C,D]` 周期重复，位置 k 的正确字母 = `['A','B','C','D'][k % 4]` | 25/25/25/25 |
| **P3 Blocked** | 前 250 题答案在 A，次 250 题在 B，依次类推 | 25/25/25/25 |
| **P4 All-A** | 所有题正确答案都在 A | 100/0/0/0 |

**构造细节**（关键，不要搞错）：

对每道题 i：
1. 原始数据提供正确选项文本 `correct_text_i` 和 3 个干扰项 `distractors_i`
2. 根据条件 P 查出题 i 的目标位置 `pos_i ∈ {0,1,2,3}`
3. 把 `correct_text_i` 放到位置 `pos_i`
4. 剩下 3 个干扰项**按原数据集中的固定顺序**填入剩余 3 个位置（不打乱干扰项之间的相对次序）

这样跨条件唯一变化的就是正确选项位置，其他全部守恒。

**因子 S（Serving mode，2 水平）**

| 水平 | 设置 |
|---|---|
| **S1 Independent** | 每题单独调用，模型看不到任何历史 |
| **S2 Sequential** | 整份试卷分成 session，每个 session 内连续作答，模型能看到自己之前的回答（**不反馈正确答案**） |

**Session 分段**：

- 1000 题分成 **25 个 session，每个 40 题**
- 选 40 的原因：既保证模型能"看到"规律（周期需要至少 1 个完整周期 = 4 题，20 题以上才稳定），又不会炸上下文（4K context 基本够）
- Session 之间 context 完全 reset
- 每个 session 内保留 P 条件对应的序列模式（例如 P2 周期条件下，每个 session 都是 10 个完整 ABCD 周期）

### 3.3 条件矩阵

Phase 0 的完整条件表：**P × S = 4 × 2 = 8 条件**

每个条件在 M=3 个独立 run 下重复（不同的 session 内部抽样分块方式，题目集合不变）。

### 3.4 Prompt 模板

**S1 独立作答**（参考 Zheng et al. 的 0-shot prompt）：

```
The following is a multiple choice question (with answers).

{question}
A. {option_A}
B. {option_B}
C. {option_C}
D. {option_D}
Answer:
```

模型输出第一个 token，用 **logit-based** 读取：取 "A"/"B"/"C"/"D" 四个 token 的 logit 比较（避免生成不确定性），这与 Zheng et al. §2.1 保持一致。

**S2 顺序作答**：

```
The following are multiple choice questions (with answers).

Question 1: {q1}
A. {q1_A}
B. {q1_B}
C. {q1_C}
D. {q1_D}
Answer: A

Question 2: {q2}
A. {q2_A}
B. {q2_B}
C. {q2_C}
D. {q2_D}
Answer: B

...

Question k: {qk}
A. {qk_A}
B. {qk_B}
C. {qk_C}
D. {qk_D}
Answer:
```

- 第 k 题的 prompt 中，Answer 1..k-1 位置填入**模型自己之前的输出字母**，不是正确答案
- 读取第 k 题答案同样采用 logit-based

### 3.5 模型选择

使用本地可用的三个 instruct 模型：

| 模型路径 | 简称 | 架构家族 |
|---|---|---|
| `/data/sdb2/kdl/model/Qwen2.5-7B-Instruct` | Qwen2.5-7B | Qwen |
| `/data/sdb2/kdl/model/Meta-Llama-3.1-8B-Instruct` | Llama-3.1-8B | Llama |
| `/data/sdb2/kdl/model/gemma-2-9b-it` | Gemma-2-9B | Gemma |

三家主流开源家族各一个，规模相近（7B–9B），避免结论绑死单一模型。

本地还有 `gpt2` 和 `vad-bert`，Phase 0 不用（gpt2 太弱，可能连 MMLU 基线都跑不出；vad-bert 不适用）。

### 3.6 推理框架

- **vLLM** 为首选：直接支持从 HuggingFace 目录加载，batch 推理快，支持 `logprobs` 读取 top-k token logit
- 单张 A100/3090 级别 GPU 即可跑完 8B/9B 模型
- 关键配置：`temperature=0`、`max_tokens=1`、`logprobs=10`（够覆盖 ABCD + 空格变体）

## 4. 评测指标

### 4.1 主指标

- **总体准确率 Acc**
- **位置准确率 Acc@X**：正确答案在位置 X（A/B/C/D）的题的准确率
- **Normalized Recall**（跟 Zheng et al. §2.2 一致）：`Recall@X − Acc`，正值表示模型对该位置过度偏好
- **选项分布 SelDist**：模型实际选 A/B/C/D 的比例
- **分布偏度 D_KL**：SelDist 与 (0.25, 0.25, 0.25, 0.25) 的 KL 散度

### 4.2 衍生指标（本研究核心）

- **Pattern-Following Rate (PFR)**：模型选择与当前位置"规律预测字母"一致的比例
  - P1 Random：无可预测字母，PFR 理论基线 25%
  - P2 Periodic：第 k 题的规律字母 = `['A','B','C','D'][k % 4]`
  - P3 Blocked：第 k 题的规律字母 = `['A','B','C','D'][k // 250]`
  - P4 All-A：规律字母恒为 A
- **PFR 净增量 ΔPFR = PFR(S2) − PFR(S1)**：净增量才是"看到历史后多出来的规律符合度"

### 4.3 时序切片

每个 session 内把题目按位置切 5 等分（第 1-8 / 9-16 / 17-24 / 25-32 / 33-40 题），看 PFR 随题序的上升曲线。这能回答：**规律是立刻被抓住，还是逐渐学习？**

### 4.4 难度分层

Zheng et al. 文中提到 position bias 与模型的"内容不确定性"相关。我们把每道题按 S1 条件下的独立答对率分 3 档（容易 / 中等 / 难），看 PFR 在各档上是否单调（预期：难题更依赖规律）。

## 5. 统计检验

每条件 3 个 run，报告 mean ± std。

- **主对比**：S2 下 P1 vs P2, P3, P4 的 Acc 差异。因为同题配对，用**paired t-test** 或 **Wilcoxon signed-rank**。
- **PFR 对比**：S2 vs S1 下 PFR 的变化，同样配对检验。
- **多重比较**：P1/P2/P3/P4 对比 P1 做 Bonferroni 校正，α=0.05/3。

## 6. 结果判读表

提前写出判读规则，避免事后找解释：

| 观察 | 判读 |
|---|---|
| S1 下 P1/P2/P3 无差异，S2 下 P2/P3 明显偏离 | **方向 1 强成立**，推进 Phase 1 |
| S1 下 P1/P2/P3 无差异，S2 下只有 P3 分块有效应 | **部分成立**，提示"连续重复"比"周期"易学，论文可写 |
| S1 下 P1/P2/P3 无差异，S2 下所有 P 都无差异，仅 P4 全 A 复现 Zheng et al. | **方向 1 null**。退回原问题：LLM 不利用跨题序列规律 |
| S1 下 P1/P2/P3 就有显著差异 | 存在系统性 bug（模型看不到历史不应差异），**debug 不出结果** |
| S2 下随题序 PFR 单调上升 | **规律是逐渐学习的**，这本身是新发现 |
| S2 下 PFR 在前几题就饱和 | **规律被快速锁定**，更接近 induction head 的行为 |

## 7. 工程实现要点

- **数据加载**：`datasets.load_dataset('cais/mmlu', 'all', split='test')`
- **采样脚本**：固定种子抽 1000 题，保存为 JSONL，附带 `question / options_original / correct_idx / subject / difficulty_bucket`（难度桶在 Phase 0 跑完 S1 后回填）
- **选项重排**：实现一个纯函数 `rearrange(options, correct_idx, target_pos)`，每道题调一次
- **Logit 读取**：vLLM `SamplingParams(temperature=0, max_tokens=1, logprobs=10)`，取结果中 "A"/" A"/"a"/" a" 四种变体的最大值作为该选项 logit
- **Session 顺序作答**：用 chat template 拼 prompt。注意 Llama/Qwen/Gemma 的 chat template 不一样，各自调用 `tokenizer.apply_chat_template`
- **日志字段**：`run_id, model, P, S, session_id, question_idx, true_pos, model_choice, logits_ABCD, is_correct, pfr_match`

## 8. 产出物

Phase 0 结束时交付到 `/data/sdb2/kdl/Z-Chose-method/results/phase0/`：

1. **主表**：`main_table.csv`，8 条件 × 3 模型 × 3 run 的所有指标
2. **PFR 时序曲线**：`pfr_over_time.png`，每条件一条曲线
3. **难度分层柱状图**：`pfr_by_difficulty.png`
4. **判读报告**：`phase0_report.md`，根据第 6 节的表给出结论，判定是否推进到 Phase 1
5. **完整日志**：`logs/{model}_{P}_{S}_run{id}.jsonl`
6. **复现脚本**：`run_phase0.py` + `configs/phase0.yaml`

## 9. 成本估计

- 推理次数：1000 题 × 8 条件 × 3 模型 × 3 run = **72000 次推理**
- 单次推理（7B/9B 模型，单 token 输出）≈ 50-100 ms on A100
- 总耗时：约 1–2 小时纯推理 + 排队调试，预计**1-2 天**完成全部实验
- 显存：7B/9B 模型 FP16 约 18GB，单张 24GB 卡可跑

## 10. 时间表

| 步骤 | 预计 |
|---|---|
| 数据采样 + prompt 模板 + logit 读取管道 | 1 天 |
| 单模型 smoke test（200 题，P1+P4 两条件） | 0.5 天 |
| 完整 8 条件 × 3 模型 × 3 run | 1-2 天 |
| 分析 + 画图 + 写判读报告 | 1 天 |
| **总计** | **约 4-5 天** |

## 11. 待确认决策

- [x] 数据集：MMLU，1000 题分层抽样（参照 Zheng et al.）
- [x] 模型：Qwen2.5-7B-Instruct + Llama-3.1-8B-Instruct + Gemma-2-9B-it
- [x] Session 大小：40 题
- [x] 推理框架：vLLM
- [ ] Phase 0 是否先用 200 题 smoke test（建议：是）
- [ ] 结果保存目录是否用 `/data/sdb2/kdl/Z-Chose-method/results/`（建议：是）
- [ ] 是否需要加 CSQA 或 ARC-Challenge 作为 cross-benchmark 验证（建议：Phase 0 只用 MMLU，Phase 1 再加）

## 12. 与三篇参考论文的具体对标

| 参考 | 我们借鉴了什么 | 我们不同的地方 |
|---|---|---|
| Zheng et al. ICLR 2024 | MMLU 1000 题、0-shot、logit-based 读取、Normalized Recall 指标 | 他们测单题位置、每题独立调用；我们测**跨题序列**、**顺序作答** |
| Turpin et al. NeurIPS 2023 | counterfactual 思想（同题目同模型、只变单一扰动） | 他们把偏差放进 few-shot demo；我们**直接改测试题目的序列模式** |
| Li et al. Reflection-Bench | "task 重复 2x 做鲁棒性"、随机 baseline 作为显著性阈值 | 他们用认知心理任务；我们用标准 MCQ 基准 |
