# Phase 0.5 判读报告：Phase 0 发现的三重确认

**完成时间**：2026-11-29 02:26  
**总耗时**：9h 17min（Qwen 2h 20m + Llama 2h 33m + Gemma 4h 23m）  
**完成度**：144/144 条件（3 模型 × 2 数据集 × 4 pattern × 2 serving × 3 run）

---

## 1. 实验配置（相对 Phase 0 的改动）

| 维度 | Phase 0 | Phase 0.5 |
|---|---|---|
| n per dataset | 200 | **1000** |
| 数据集 | MMLU | **MMLU + ARC-Challenge** |
| 3 runs' pattern | 相同 → std=0 | **真 variant → std 有意义** |
| P2 variant | ABCD only | ABCD / BCDA / CDAB (phase shift) |
| P3 variant | [A,B,C,D] only | [A,B,C,D] / [D,C,B,A] / [B,D,A,C] |
| P4 variant | all-A only | all-A / all-B / all-D |
| 条件数 | 72 | 144 |

---

## 2. 核心结果

### 2.1 S2 − S1 配对 delta（mean ± std over 3 runs）

**MMLU**：

| Model | P1 Random | P2 Periodic | P3 Blocked | P4 All-X |
|---|---|---|---|---|
| Qwen2.5-7B | −0.004 ± 0.016 | +0.002 ± 0.001 | −0.012 ± 0.007 | −0.005 ± 0.029 |
| Llama-3.1-8B | −0.017 ± 0.006 | −0.011 ± 0.019 | −0.015 ± 0.013 | −0.002 ± 0.064 |
| Gemma-2-9B | −0.001 ± 0.008 | +0.009 ± 0.005 | 0.000 ± 0.014 | +0.009 ± 0.050 |

**ARC-Challenge**：

| Model | P1 Random | P2 Periodic | P3 Blocked | P4 All-X |
|---|---|---|---|---|
| Qwen2.5-7B | +0.005 ± 0.004 | +0.008 ± 0.003 | +0.004 ± 0.010 | −0.000 ± 0.006 |
| Llama-3.1-8B | −0.005 ± 0.010 | −0.004 ± 0.007 | −0.006 ± 0.004 | +0.001 ± 0.036 |
| Gemma-2-9B | +0.002 ± 0.004 | +0.003 ± 0.002 | −0.004 ± 0.003 | +0.003 ± 0.011 |

**所有 24 个（模型 × 数据集 × pattern）组合的 |delta| ≤ 0.017**，且置信区间几乎都跨过零。

### 2.2 selX 放大表（P4 variant，M4 验证）

S2 下 sel(target letter) 相对 S1 的变化：

| Model | Dataset | all-A | all-B | all-D |
|---|---|---|---|---|
| Qwen2.5-7B | MMLU | +0.007 | +0.015 | **−0.038** |
| Qwen2.5-7B | ARC | −0.004 | +0.007 | −0.004 |
| Llama-3.1-8B | MMLU | **+0.050** | **−0.073** | +0.018 |
| Llama-3.1-8B | ARC | +0.002 | **−0.036** | **+0.037** |
| Gemma-2-9B | MMLU | **+0.049** | +0.026 | **−0.047** |
| Gemma-2-9B | ARC | +0.015 | +0.001 | −0.006 |

关键观察：
- 若 M4b（任意字母都被放大）成立 → 全部为正。**失败**（有 8/18 为负）。
- 若 M4a（只 A 被放大）严格成立 → A 列正、B/D 列应中性或轻负。**部分成立**（A 列 6/6 中 4 个正，但 B/D 列模式不一致）。
- 实际模式：**每个模型有自己的"偏好字母剧本"**。例如 Gemma MMLU 在 S1 下已显著偏 D（sel_D=0.763），S2 把 D 反而压制下去（−0.047）；Llama MMLU 在 S1 下已偏 B（sel_B=0.747），S2 也压制 B（−0.073）。

---

## 3. 与 Phase 0 的直接对比

### 3.1 Phase 0 四个发现的复测结果

| Phase 0 主张 | Phase 0.5 结果 | 判读 |
|---|---|---|
| **F1** 真实规律不被 LLM 利用 | 全部 24 组 |delta|≤0.017，无任何 pattern 系统性提升 | ✅ **强确认** |
| **F2** S2 放大 selection bias → P4 增益 +4~+6.5pp | P4 delta 在 MMLU 和 ARC 都回到 ±0.01，Llama +6.5pp 和 Gemma +4pp **消失** | ❌ **大幅削弱** |
| **F3** Qwen > Gemma > Llama 稳健性分层 | 三模型 |delta| 都在 0.00-0.02 范围 | ⚠️ **仅 Llama MMLU 轻微偏负，分层弱化** |
| **F4** S2 系统性放大选项分布偏度 | selX 表显示放大和压制并存，非系统性 | ❌ **不再站得住** |

### 3.2 为什么 Phase 0 的 F2 消失了？

Phase 0 的 Llama P4 all-A 得到 +6.5pp，有两种可能：

(a) 真实现象，但只在 n=200 的特定题目子集上清晰表达  
(b) 小样本噪声叠加特定变体选择的假阳性

Phase 0.5 的证据支持 (b)：
- 把 n 从 200 扩到 1000 后，Llama P4 all-A delta 变为 **-0.002**
- 加入 ARC 数据集，同条件 delta = +0.001
- 换成 all-B：delta = **-0.073**（**反向**）；换成 all-D：delta = +0.018
- 三个"全单字母"条件 delta 完全不一致 → 没有一个稳定的"放大"信号

**结论**：Phase 0 的 +6.5pp 是**特定数据 × 特定变体** combination 下的 artifact，不是一个关于"顺序上下文"的普遍规律。

---

## 4. Phase 0.5 的核心发现

**在三个 7-9B instruct 模型上，LLM 对跨题答案序列模式本质上是鲁棒的**：

1. **F0.5-1**：不会利用真实可预测的序列规律（周期 / 分块 / 均匀分布）—— 所有 24 个（model × dataset × pattern）配对 delta 的 |effect| ≤ 0.017，和零不可区分。
2. **F0.5-2**：顺序上下文**不会系统性地**放大 selection bias。被放大的字母因模型而异，有时上下文反而抑制模型本来偏好的字母（如 Gemma 的 D、Llama 的 B）。
3. **F0.5-3**：三个模型（Qwen / Llama / Gemma）在 Phase 0.5 中表现出相似级别的稳健性——**Phase 0 的"分层"结论不稳固**。
4. **F0.5-4**：数据集差异轻微但可见——ARC 的效应普遍比 MMLU 更接近零，可能因为 ARC 的题目较短、模型内容置信度更高（S1 基线 acc：Qwen 0.88 / Llama 0.83 / Gemma 0.89，均远高于 MMLU 的 0.66-0.73）。

---

## 5. 对整体研究方向的影响

### 5.1 manuscript §4 需要重写

- Phase 0 应降级为 **pilot study**，相关"S2 放大"叙事下调或删除
- Phase 0.5 作为 **primary confirmatory study**，核心结论改为"LLMs are robust to cross-question answer sequence patterns"
- Finding 2-4 的 Phase 0 原文应清楚声明 "not replicated under Phase 0.5"

### 5.2 对 Phase 1 的影响

Phase 0 曾用"S2 放大 selection bias"做 Phase 1 regime switch 的动机。**这个前提现在站不住了**：

- 如果 LLM 根本不会被顺序 context 带偏（Phase 0.5 结论），那 regime switch 下的"撤销 bias"研究问题就失去了被研究的对象
- Phase 1 需要重新设计动机

### 5.3 可能的 Phase 1 调整方向

**选项 A**：直接研究"LLMs 为什么对跨题顺序 context 如此鲁棒？"
- 和当前文献（Zheng、Turpin、Old Habits Die Hard）都发现的"LLM 敏感性"形成对比
- 可能的解释：现代 instruct tuning 已经让模型学会忽略"跨题答案模式"这种 artifact 式提示
- 可以通过对比 base model vs instruct model 来验证

**选项 B**：引入**反馈**条件（原方向 2 的 B3），测试"LLMs 能否在有真实答案反馈时学习到规律？"
- 当前 S2 只让模型看自己的历史。如果给真实答案反馈，是否能学会？
- 这个比较能回答：问题是"模型没有机制利用 context 中的模式"还是"没有可靠的监督信号"

**选项 C**：放弃序列规律方向，转向其他 selection bias 相关问题
- 比如 instruction-tuning 对 selection bias 的影响
- 比如不同 prompt 格式（chat vs completion）下的 bias 差异

**建议**：选项 B 性价比最高——Phase 0.5 的鲁棒性结论直接给出一个强对比假设的立足点（"既然自身历史没用，真实反馈是否有用？"），工程上只需扩展现有 S2 代码加入反馈分支。

---

## 6. 产出清单

### 代码（新增）
- `method/phase05_confirmation.md` 本阶段实验设计
- `src/common/patterns.py` 增加 variant-aware pattern 生成（`build_positions_v2`）
- `src/common/data_loader.py` 增加 ARC-Challenge loader
- `src/phase05/` 完整四件套（config, sample_data, run_experiment, analyze）
- `scripts/run_phase05_all.sh` 三模型串行 sweep
- `src/tests/test_patterns_rearrange.py` 新增 Phase 0.5 variant sanity test
- 测试总数：7 个 test 函数、87 个断言，全部通过

### 数据
- `data/phase05/mmlu_N1000_seed42.jsonl` 1000 题分层抽样
- `data/phase05/arc_N1000_seed42.jsonl` 1000 题 ARC-Challenge 4-option

### 结果
- `results/phase05/logs/` 144 个 JSONL 日志
- `results/phase05/tables/`：
  - `per_run.csv` 每日志详细指标（144 行）
  - `main_table.csv` 按 (model, dataset, pattern, serving) 聚合 mean±std
  - `s2_vs_s1_paired.csv` 每 run 的 S2-S1 配对 delta
  - `s2_vs_s1_mean.csv` 聚合后的配对 delta
  - `selX_amplification.csv` P4 variant 的 sel(target letter) S1 vs S2 表
- `results/phase05/figures/`：
  - `s2_minus_s1_delta.png` 两数据集分面板的 delta 柱状图
  - `selX_amplification.png` P4 variant 的 sel 变化对比图

---

## 7. 一句话总结

> **在 1000 题 × MMLU + ARC × 真随机 variant 的三重确认下，Phase 0 的"S2 放大 selection bias"主张不复存在。真正站得住脚的结论是：当前 7-9B instruct LLMs 对跨题答案序列模式（周期 / 分块 / 均匀分布 / 全单字母）本质上是鲁棒的，顺序上下文既不帮助也不系统性损害准确率。Phase 1 需要据此重新设计。**
