# Phase 0.5: Phase 0 发现的三重确认实验

## 目标

把 Phase 0 的"假设信号"升级为"统计证据"，通过三个互补的实验改进：

- **A1** 样本量：200 → 1000（对齐 Zheng et al. ICLR 2024）
- **A2** 数据集：MMLU → MMLU + ARC-Challenge
- **A3** 跨 run 真随机：P2/P3/P4 加入结构性 variant（phase shift / block permutation / letter choice）

研究设计见 [../../method/phase05_confirmation.md](../../method/phase05_confirmation.md)。

## 条件矩阵

2 dataset × 4 pattern × 2 serving × 3 run × 3 model = **144 条件**

**Pattern variant 映射（run_id → variant）**：

| Pattern | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| P1 Random | shuffle seed 42 | shuffle seed 1042 | shuffle seed 2042 |
| P2 Periodic | phase 0 (ABCD) | phase 1 (BCDA) | phase 2 (CDAB) |
| P3 Blocked | order [A,B,C,D] | order [D,C,B,A] | order [B,D,A,C] |
| P4 All-single | all A | all B | all D |

映射的真相源在 `src/common/patterns.py` 顶部的常量 `PERIODIC_PHASES`, `BLOCKED_ORDERS`, `ALL_SINGLE_LETTERS`。

## 使用

```bash
source /data/sdb2/kdl/miniconda3/bin/activate Qwen_FineTuing
cd /data/sdb2/kdl/Z-Chose-method
export HF_HOME=/data/sdb2/kdl/.cache/huggingface

# 1. 采样（约 30s）
python -m src.phase05.sample_data --config src/phase05/config.yaml

# 2. Smoke test（单模型、1 条件、40 题，~30s）
CUDA_VISIBLE_DEVICES=1 python -m src.phase05.run_experiment \
    --config src/phase05/config.yaml \
    --model qwen2.5-7b --dataset mmlu \
    --pattern P2_periodic --serving S2_sequential --run_id 2 \
    --smoke

# 3. 完整 sweep（三模型串行，约 10-13 小时）
CUDA_VISIBLE_DEVICES=1 bash scripts/run_phase05_all.sh

# 4. 分析（约 10s）
python -m src.phase05.analyze --config src/phase05/config.yaml
```

## 产出

分析器产出位于 `results/phase05/`：

```
tables/
  per_run.csv                 每个日志的详细指标（144 行）
  main_table.csv              按 (model, dataset, pattern, serving) 聚合 mean±std
  s2_vs_s1_paired.csv         S2-S1 配对 delta（每 run 一行）
  s2_vs_s1_mean.csv           配对 delta 聚合
  selX_amplification.csv      P4 variant 的"重复字母 sel"在 S1/S2 的变化（测 M4a/M4b）

figures/
  s2_minus_s1_delta.png       两 dataset 分面板，三模型四 pattern 的 delta 柱状图
  selX_amplification.png      P4 variant：sel(target letter) S1 vs S2，分组条形图

report.md                     阶段判读
```

## 主要判读维度

- **M1：真实规律仍不被利用**（P2/P3 下 S2-S1 delta ≤ 0 稳健）
- **M2：S2 放大既有偏好**（所有 model×dataset×pattern 的 ΔselX ≥ 0）
- **M3：模型稳健性分层**（|S2-S1| 均值的 Qwen < Gemma < Llama）
- **M4a vs M4b**：selection bias 放大是 A-specific 还是任意字母通用
   - M4a 成立：P4 all-B/all-D 下 sel(target) 的 S2 增量显著小于 P4 all-A
   - M4b 成立：三种 P4 变体下 sel(target) 的 S2 增量相近

## 与 Phase 0 的关键区别

| 维度 | Phase 0 | Phase 0.5 |
|---|---|---|
| n per dataset | 200 | 1000 |
| dataset | MMLU only | MMLU + ARC-Challenge |
| 3 runs' pattern | 相同（P2/P3/P4 的 std=0） | 真 variant（可计算 std） |
| P4 字母 | 仅 A | A/B/D |
| 条件数 | 72 | 144 |
| 代码路径 | `src/phase0/` | `src/phase05/` |
| 结果路径 | `results/phase0/` | `results/phase05/` |
