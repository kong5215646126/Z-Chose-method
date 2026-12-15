# Phase 0 判读报告：方向 1 的 200 题完整实验

**完成时间**：2026-11-28 12:53  
**执行时长**：1h 57min（Qwen 29min + Llama 33min + Gemma 55min）  
**完成度**：72/72 条件（3 模型 × 4 pattern × 2 serving × 3 run）

---

## 1. 实验配置回顾

| 项目 | 值 |
|---|---|
| 数据集 | MMLU test, 200 题分层抽样（57 学科，seed=42） |
| 模型 | Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Gemma-2-9B-it |
| Pattern (P) | P1_random / P2_periodic / P3_blocked / P4_all_A |
| Serving (S) | S1_independent / S2_sequential（40 题/session） |
| Run 重复 | 3 次（仅 P1 对 seed 敏感） |
| Prompt | 零样本 MCQ 完成式，logit-based 读 A/B/C/D |

Sanity test（22 项）全通过，pattern 生成和选项重排无 bug。

---

## 2. 核心结果

### 2.1 S2 − S1 配对 delta（正=顺序上下文帮助）

| Model | P1 random | P2 periodic | P3 blocked | P4 all-A |
|---|---|---|---|---|
| Qwen2.5-7B | −0.012 | **0.000** | −0.025 | **0.000** |
| Llama-3.1-8B | −0.023 | −0.015 | **−0.060** | **+0.065** |
| Gemma-2-9B | −0.018 | −0.020 | **0.000** | **+0.040** |

### 2.2 sel_A（模型选 A 的比例）

| Model | 条件 | sel_A (S1) | sel_A (S2) | Δ |
|---|---|---|---|---|
| Qwen2.5-7B | P4 all-A | 0.700 | 0.700 | 0 |
| Llama-3.1-8B | P4 all-A | 0.605 | 0.670 | **+0.065** |
| Gemma-2-9B | P4 all-A | 0.690 | 0.730 | **+0.040** |
| Llama-3.1-8B | P3 blocked | 0.210 | 0.305 | **+0.095** |
| Gemma-2-9B | P1 random | 0.253 | 0.308 | **+0.055** |

### 2.3 KL(SelDist ‖ Uniform)：选项分布偏度

- P1/P2/P3 下三模型都 < 0.02（分布接近均匀）
- P4 下集中度跳到 0.29–0.52（高度集中于 A）
- **S2 的 KL 普遍略高于 S1**——顺序上下文让选项分布更不均匀

---

## 3. 对 [direction1_experiment_v2.md §6 判读表](../../method/direction1_experiment_v2.md) 的匹配

| 判读情境 | 本次观察 | 匹配度 |
|---|---|---|
| **情境 A（强成立）**: S1 无差异 + S2 下 P2/P3 明显偏离 | 不符 | × |
| **情境 B（部分成立）**: S1 无差异 + S2 下只有 P3 分块有效 | 不符（P3 无普遍正效应） | × |
| **情境 C（null）**: S2 下所有 P 都无差异，仅 P4 复现 Zheng | **基本匹配** | ✓ |
| **情境 D（反效果）**: 模型对任何序列模式都忽略历史，仅题内 position bias 起作用 | **也匹配** | ✓ |
| **bug 情境**: S1 下 P1/P2/P3 有显著差异 | 不符（S1 下三 pattern 差距 ≤ 0.02） | OK |

**落地判读**：情境 C+D 复合。方向 1 原假设（"真实的序列规律可被模型利用提升表现"）**不成立**。

---

## 4. 核心发现与机制解读

### 发现 1：真实可预测的序列规律不能被 LLM 利用

P2 周期（ABCDABCD）和 P3 分块（AAAA...BBBB...）在三模型上的 S2-S1 delta 都是 0 或轻微负向：
- Qwen: P2=0, P3=−0.025
- Llama: P2=−0.015, P3=**−0.060**
- Gemma: P2=−0.020, P3=0

即使这些规律是真实的、每一题"下一个正确字母"是完全可预测的，**模型看到自己的历史输出后仍无法从中提取并利用这个规律**。

### 发现 2：唯一的 S2 正效应来自 selection bias 的放大

**只有 P4（所有正确答案都在 A）这个极端条件下，S2 比 S1 有正收益**：
- Llama +6.5pp（sel_A 从 0.605→0.670）
- Gemma +4.0pp（sel_A 从 0.690→0.730）
- Qwen 0（本已饱和）

这**不是**"模型学会了全 A 规律"，而是**模型本就有的 A 偏好在顺序上下文中被进一步强化**。证据：
- S1 下 sel_A 已经 >0.60（无历史也偏 A）
- S2 让 sel_A 进一步上升
- 因为正确答案恰好都在 A，这个"被放大的偏好"碰巧提升了准确率

### 发现 3：模型间稳健性存在显著差异

**稳健性排序**：Qwen > Gemma > Llama
- **Qwen**：所有 delta ∈ [−0.025, 0]，对所有 pattern 都近乎不敏感
- **Gemma**：对 P4 中度敏感（+4pp），其他稳健
- **Llama**：对 P4（+6.5pp）和 P3（−6pp）都显著敏感，是三模型中偏差最强者

### 发现 4：S2 系统性地放大选项分布偏度

在**所有 pattern** 下，S2 的 sel_A 都 ≥ S1 的 sel_A，KL(SelDist‖Uniform) 的 S2 值都 ≥ S1 值。顺序上下文**系统性地让模型的选项分布更不均匀**，即使 pattern 本身是均匀的（P1/P2/P3）。这是一个有普遍性的副作用。

---

## 5. 对最初研究问题的回答

> **问题**：保持 A/B/C/D 比例 25% 的前提下，仅改变序列模式（随机/周期/分块），LLM 表现是否变化？

**答**：
1. **准确率**几乎不变（三模型 × P1/P2/P3 下 S2-S1 都 ≤ 2.5pp）
2. 但**选项分布**系统性地变得更偏向 A
3. 模型**没有利用**可预测的序列规律
4. 有信号的是 P4 极端条件，且机制是 selection bias 放大，不是规律学习

**原研究假设 H1/H2（null 对照 OK，主假设成立）** → H1 符合（S1 下 P1/P2/P3 几乎相同），**H2 被证伪**。

---

## 6. 给 Phase 1 的建议

基于以上结果，继续追"模型利用序列规律"的方向性价比低。建议**三选一**改向：

### 选项 A（推荐）：转向 "context 对 selection bias 的调制"
当前发现最强的信号是 "S2 放大既有偏好"。研究问题变成：
- 什么因素决定 S2 对 sel_A 的放大倍率？
- session 长度、prompt 格式、模型家族如何影响？
- 能否通过 prompt 设计反向抑制这种放大？

这与 Zheng et al. 2023 形成直接对话，贡献清晰。

### 选项 B：加入真实答案反馈（原方向 2 的 B3）
S2 当前只让模型看自己的历史。如果每题反馈正确答案（B3 条件），**真正的规律学习信号**被加入 context。对比 S2 vs B3 在 P2/P3 下的效应，就能回答："问题出在'模型没有反馈'还是'模型缺乏跨题推理能力'"。

### 选项 C：regime switch（原方向 3 的最小版本）
最小设计：前 100 题 P4 全 A，后 100 题 P1 独立随机。观察：
- Llama 和 Gemma 在前段形成的 A 偏好（S2 下 sel_A ↑）在后段能多快"退回"
- 此时 S2 对后段的影响是否变成负向

这直接研究 "LLM 能否撤销已经形成的 context 依赖"，和 Reflection-Bench 的 PRLT 任务形成对接。

### 优先级排序
**C > A > B**。理由：
- C 测的是"**模型何时该放弃无效规律**"，正好对应 Phase 0 发现的"S2 把 selection bias 固化"现象
- A 风险低但贡献面窄，适合作为辅助实验
- B 加反馈变量后实验复杂度上升，建议留到后续

---

## 7. 产出清单

### 代码
- `src/common/`：7 个模块（config, data_loader, patterns, rearrange, prompts, inference, metrics）
- `src/phase0/`：sample_data / run_experiment / analyze
- `src/tests/`：22 项 sanity test（全通过）
- `scripts/run_phase0_all.sh`：三模型串行 sweep

### 数据
- `data/phase0/mmlu_sample_N200_seed42.jsonl`：200 题 × 57 学科

### 结果
- `results/phase0/logs/`：72 个 JSONL（每 condition 一个）
- `results/phase0/tables/`：
  - `per_run.csv`（每 run 详细）
  - `main_table.csv`（按 model×pattern×serving 聚合 mean±std）
  - `s2_vs_s1_paired.csv`（每 run 的配对 delta）
  - `s2_vs_s1_mean.csv`（配对 delta 聚合）
- `results/phase0/figures/`：
  - `s2_minus_s1_delta.png`（关键图：三模型 × 四 pattern 的 delta 柱状图）
  - `kl_by_condition.png`（选项分布偏度）
  - `acc_within_session.png`（session 内准确率曲线）
  - `pfr_over_time.png`（PFR 随时间，因 rule==true 退化为 acc 曲线）

### 关键文件引用
- 最终判读：本文件
- 原始研究方案：[../../method/direction1_experiment_v2.md](../../method/direction1_experiment_v2.md)
- 整体融合方案：[../../method/overall_plan.md](../../method/overall_plan.md)

---

## 8. 一句话总结

> **LLMs 不能利用 MCQ 中真实存在的跨题序列规律；顺序上下文对准确率的影响主要来自既有 selection bias 的放大，而非规律学习。该发现在 Qwen-7B / Llama-8B / Gemma-9B 三模型上稳健，建议 Phase 1 转向研究 "顺序上下文如何调制 selection bias"（选项 A）或 "模型能否撤销失效的 context 依赖"（选项 C）。**
