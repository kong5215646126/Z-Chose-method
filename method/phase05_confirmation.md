# Phase 0.5 确认实验：对 Phase 0 发现的三重验证

> Phase 0 得到的是**假设级别的信号**（n=200、单数据集、确定性 pattern 导致 3 runs 零方差）。Phase 0.5 做三重确认（A1+A2+A3），把这个信号升级为证据。

## 1. 要修补的三个硬伤

| Phase 0 的硬伤 | Phase 0.5 的修补动作 |
|---|---|
| **样本量太小（n=200）** | A1：扩到 n=1000（对齐 Zheng et al. ICLR 2024） |
| **只在 MMLU 测试** | A2：加入 ARC-Challenge 作为第二基准 |
| **3 runs 零方差（P2/P3/P4 确定性）** | A3：P2/P3/P4 加入真随机变体（phase shift / block perm / letter choice） |

## 2. Phase 0.5 实验设计

### 2.1 数据集

- **MMLU test** 的 1000 题分层抽样（seed=42），复用 Phase 0 的采样函数
- **ARC-Challenge test** 的 1000 题分层抽样（如果 test split 不足 1000，用完整 test）
  - 只保留 4 选项题（丢弃 3 选项、5 选项变体以保持可比性）
- 两数据集文件：`data/phase05/mmlu_N1000_seed42.jsonl`, `data/phase05/arc_N1000_seed42.jsonl`

### 2.2 Pattern 变体设计（A3 的核心）

每个 pattern 的 3 个 run 现在使用**真正不同**的结构变体：

| Pattern | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| **P1 Random** | shuffle seed=42 | shuffle seed=1042 | shuffle seed=2042 |
| **P2 Periodic** | phase=0: ABCDABCD... | phase=1: BCDABCDA... | phase=2: CDABCDAB... |
| **P3 Blocked** | order=[A,B,C,D] | order=[D,C,B,A]（逆序） | order=[B,D,A,C]（交错） |
| **P4 All-single** | all A | all B | all D |

**P4 的 B/D 变体意义特别**：能直接回答一个 Phase 0 没覆盖的问题——**"顺序上下文放大 selection bias" 是只对 A 成立，还是对任何被重复的字母都成立？** 如果 B/D 变体下 selA、selB、selD 也出现同样的 S2 放大模式，那就是"context 放大任何重复先验"的普遍规律；如果只对 A 有效，那是"A 专用先验"被激活。

### 2.3 模型

Phase 0 的三个 7-9B 模型全部保留，不动：
- Qwen2.5-7B-Instruct
- Meta-Llama-3.1-8B-Instruct
- gemma-2-9b-it

A4（加入更大模型）**不在 Phase 0.5 做**，留给 Phase 1 顺带。

### 2.4 条件矩阵

2 数据集 × 4 pattern × 2 serving × 3 run × 3 模型 = **144 条件**

### 2.5 其他设置照抄 Phase 0

- Session 大小：40 题
- Prompt：completion-style（Zheng et al. 复刻），logit-based 读取 A/B/C/D
- Session 分段：1000 题 → 25 个 session
- 推理：transformers 4.49, bfloat16, temperature=0, greedy

## 3. 预期结果与判读

### 3.1 对 Phase 0 发现的三条验证

| Phase 0 的主张 | Phase 0.5 的验证方式 | 若成立的证据 |
|---|---|---|
| **M1：真实规律不被利用** | n=1000 下 MMLU 和 ARC 的 P2/P3 条件 S2−S1 delta 都应 ≤ 0 | delta mean ∈ [−0.04, +0.01] |
| **M2：S2 放大既有选项偏好** | 所有（模型 × dataset × pattern）组合中，sel_A 在 S2 下 ≥ S1 | 24+ 组合中 selA_S2 > selA_S1 |
| **M3：模型稳健性分层 Qwen > Gemma > Llama** | 聚合所有 pattern × dataset 下 |S2−S1| 的均值 | Qwen 最小、Llama 最大 |

### 3.2 新引入的假设（因 A3 的 P4 变体）

| 假设 | 验证方式 |
|---|---|
| **M4a**：selection bias 的放大是 A-specific | P4 all-B 下 S2 的 selB 变化 < P4 all-A 下 S2 的 selA 变化 |
| **M4b**：selection bias 的放大是任意字母通用 | P4 all-X 下 X 字母的 S2 放大幅度在 A/B/D 上相近 |

M4a 和 M4b 是竞争假设，Phase 0.5 第一次能分开检验。

### 3.3 结果可能分布

- **全部 M1-M3 成立**：Phase 0 的假设全部通过，升级为结论。manuscript §4 由 "pilot study" 改为 "confirmatory study"。
- **部分成立**：按实际成立的子集修改叙事。manuscript 同步更新。
- **全部不成立**：Phase 0 信号是 noise。需要重新评估研究方向。

### 3.4 对 M4 的两种可能走向

- **M4a 成立**：说明 LLM 有特定于 A 的位置先验（来源于训练数据中 "A often correct" 这类浅层统计）。研究叙事向 "A-specific bias" 收敛。
- **M4b 成立**：说明放大机制与字母无关，而是"重复 context 强化任何先验"。叙事更广，可能对接 induction head 之类的机制解释。

## 4. 成本估算

**推理次数**：

- MMLU: 1000 题 × 8 条件 × 3 run × 3 模型 = 72,000
- ARC: 同上 = 72,000
- 合计：**144,000 次推理**

**耗时**（按 Phase 0 实测速度推算）：

- Qwen: S1 ~0.11s/题, S2 ~0.6s/题 → 每 condition ~200s → 24 condition × 2 数据集 = 2.7 小时
- Llama: 同量级 → 2.9 小时
- Gemma: S2 ~1.2s/题（sliding window attention 回退）→ 全部 2 数据集 **~7 小时**

**总耗时估算：13-15 小时**，一个晚上跑完。

## 5. 产出物

```
data/phase05/
├── mmlu_N1000_seed42.jsonl
└── arc_N1000_seed42.jsonl

src/phase05/
├── config.yaml
├── sample_data.py
├── run_experiment.py
├── analyze.py
└── README.md

scripts/
└── run_phase05_all.sh

results/phase05/
├── logs/            144 个 JSONL
├── tables/          main_table / s2_vs_s1_mean / 新：per_dataset / per_variant
├── figures/         s2_minus_s1_delta_by_dataset / selX_amplification / variant_consistency
├── runner_logs/
└── report.md

writing/manuscript.md  §4 替换成 Phase 0.5 结果，Phase 0 降级为 pilot
```

## 6. 实施顺序

1. 写本计划（本文件）✓
2. 扩展 `src/common/patterns.py` 加入 variant 支持
3. 扩展 `src/common/data_loader.py` 加入 ARC-Challenge loader + 4-option 过滤
4. 创建 `src/phase05/` 全套脚本
5. 补 sanity test 覆盖新 variant 逻辑
6. Smoke test（单模型、单数据集、1 条件、40 题）
7. 后台启动完整 sweep（144 condition）
8. 完成后跑 analyze → 填 report.md → 更新 manuscript.md §4
