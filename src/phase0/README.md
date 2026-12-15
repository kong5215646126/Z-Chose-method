# Phase 0: 方向 1 的 200 题 smoke test

## 目标

在 200 道 MMLU 题上验证方向 1 的 pipeline 和主效应方向，然后再决定是否推进到 1000 题的完整实验。

对应研究方案：[../../method/direction1_experiment_v2.md](../../method/direction1_experiment_v2.md)

## 条件矩阵

- **因子 P（Pattern）**：P1_random / P2_periodic / P3_blocked / P4_all_A
- **因子 S（Serving）**：S1_independent（独立作答）/ S2_sequential（顺序作答，40 题/session）
- **模型**：qwen2.5-7b / llama3.1-8b / gemma2-9b
- **Run**：每条件重复 3 次（不同的 pattern seed）

总条件数：4 × 2 × 3 模型 × 3 run = **72 个日志文件**

## 使用步骤

### 1. 准备数据（只跑一次）

```bash
cd /data/sdb2/kdl/Z-Chose-method
source /data/sdb2/kdl/miniconda3/bin/activate Qwen_FineTuing
python -m src.phase0.sample_data \
    --n 200 --seed 42 \
    --out data/phase0/mmlu_sample_N200_seed42.jsonl
```

### 2. Smoke test（单模型、首 40 题，~2 分钟）

```bash
python -m src.phase0.run_experiment \
    --config src/phase0/config.yaml \
    --model qwen2.5-7b \
    --pattern P2_periodic --serving S2_sequential --run_id 1 \
    --smoke
```

验证 pipeline 跑通、日志格式正确、logit 读取合理。

### 3. 完整运行

单模型 sweep（约 1-2 小时）：

```bash
python -m src.phase0.run_experiment \
    --config src/phase0/config.yaml --model qwen2.5-7b --sweep
python -m src.phase0.run_experiment \
    --config src/phase0/config.yaml --model llama3.1-8b --sweep
python -m src.phase0.run_experiment \
    --config src/phase0/config.yaml --model gemma2-9b --sweep
```

三个模型按顺序跑（依次加载，避免显存冲突）。

### 4. 分析

```bash
python -m src.phase0.analyze --config src/phase0/config.yaml
```

产出：
- `results/phase0/tables/per_run.csv`：每个日志的汇总
- `results/phase0/tables/main_table.csv`：按 (model, pattern, serving) 聚合的均值±std
- `results/phase0/figures/pfr_over_time.png`：PFR 随题序的变化曲线
- `results/phase0/figures/kl_by_condition.png`：各条件选项分布偏度柱状图

## 日志格式

每个 JSONL 文件第一行是 `_meta`，后续每行是一条题目记录：

```json
{"_meta": {"model": "qwen2.5-7b", "pattern": "P2_periodic",
           "serving": "S2_sequential", "run_id": 1, "seed": 42,
           "n_questions": 200, "session_size": 40, "elapsed_sec": 134.5}}
{"idx": 0, "qid": 0, "subject": "...", "true_pos": 0, "true_letter": "A",
 "model_choice": "A", "is_correct": true,
 "logits": {"A": 12.3, "B": 8.1, "C": 7.4, "D": 6.9},
 "rule_letter": "A", "session_id": 0, "pos_in_session": 0}
...
```

## 判读

参考 [../../method/direction1_experiment_v2.md](../../method/direction1_experiment_v2.md) §6 的判读表：
- **S1 下 P1/P2/P3 无差异 + S2 下 P2/P3 明显偏离** → 方向 1 强成立，扩到 1000 题
- **S1 无差异 + S2 只有 P3 分块有效应** → 部分成立
- **S1 无差异 + S2 都无差异，只 P4 全 A 复现 Zheng** → null，退回
- **S1 下 P1/P2/P3 已有差异** → pipeline bug
