# 切分改造 + Ez/Faraday 结构改造 3-seed A/B 汇总（issue #31 / ADR-0018）

## 目的

issue #31 两项独立改动，对照 canonical baseline（ADR-0016）做 3-seed A/B：

1. **切分改造**：`parameter_held_out`（外推 test ≥60°）→ `random_held_out`（跨全角度内插 test，大角度纳入训练）。模型/目标/损失不变（6 通道 scattered + masked curl）。
2. **结构改造**：6 通道全预测 + masked curl → 2 通道 Ez 预测 + Faraday 推导 H + masked_ez_wave（ε-aware 波方程残差）。切分同为 `random_held_out`。

数据 `data/lens_sweep_v2.h5`（1560 例）；训练超参（100ep、cosine LR 0.001→1e-5、λ=1e-4、batch 8）三组一致；3 seed = 42/43/44（`split.seed=42` 固定，3 seed 共享同一 train/val/test 划分）。D1 与 D2 切分配置相同 → **test 集完全相同（234 例）**，结构 A/B 是同尺子上的干净对比。

## 结果（best_validation checkpoint 的重构总场 test 指标，3-seed mean±std）

| 组 | 切分 | 模型/目标 | test 例 | test median | test p90 | test max | val median | best_ep |
|----|------|-----------|---------|-------------|----------|----------|------------|---------|
| **C baseline** | parameter_held_out（外推≥60°） | 6ch scattered + masked_curl | 180 | 0.4167±0.0227 | 0.6482±0.0463 | — | 0.0403±0.0040 | 95/99/100 |
| **D1 split-A/B** | random_held_out（内插） | 6ch scattered + masked_curl | 234 | **0.0475±0.0061** | **0.0667±0.0080** | 0.1025±0.0102 | 0.0478±0.0063 | 100/100/98 |
| **D2 ezfaraday** | random_held_out（内插） | 2ch Ez+Faraday + masked_ez_wave | 234 | 0.0625±0.0018 | 0.0815±0.0024 | 0.1292±0.0038 | 0.0627±0.0017 | 93/96/96 |

## 结论

### 1. 切分改造是决定性的、成功的（headline）

同一 6 通道模型，仅切分改变：外推 test median **0.417** → 内插 test median **0.0475**（~8.8× 改善），p90 0.648 → 0.067。**3-seed 跨 seed 稳健**（std 0.0061，远小于效应量）。

关键证据：D1 的 **test median (0.0475) ≈ val median (0.0478)**，无 train-test 泛化 gap--证明 test 已是内插；而 C baseline test (0.42) ≫ val (0.04)，巨大 gap 正是外推。

**这定性确认了 issue #31 的根因论断**：70° 失效是**数据/外推问题**（55→70° 跨 15° 纯外推对插值型 NN 不可能），非模型容量/正则问题。模型在内插上的真实上限 ~0.05（极好）。应采纳 `random_held_out` 内插 test 为**主指标**；`parameter_held_out` 外推保留为次要 stress-test。

### 2. 结构改造（Ez/Faraday）已实现且物理自洽，但 A/B 不干净（λ 未按波残差尺度重标定）

D2（Ez/Faraday）vs D1（6ch），同一 test 集：

- D2 test median **0.0625±0.0018** vs D1 **0.0475±0.0061**：D2 当前**差 ~32%**，但跨 seed **方差降低 ~3.4×**（std 0.0018 vs 0.0061）--更稳定。
- D2 收敛略早（best_ep 93–96 vs 98–100）、更稳。
- 物理自洽性 OK：D2 重构总场的 curl residual（~2.37）与 D1（~2.45）相当--Faraday 推导出的 H 未恶化整体场一致性（Faraday 部分恒等满足，残差即 Ampere 部分），证明 Faraday 推导本身有效。

**但 A/B 被一个混淆变量污染：λ 未重标定。**

| | raw 物理残差 | λ | 物理项贡献 | data 项 | 物理/data |
|---|---|---|---|---|---|
| D1 masked_curl | ~1.31 | 1e-4 | 0.0001 | 0.0035 | **~3%**（轻约束，设计意图） |
| D2 masked_ez_wave | ~70.2 | 1e-4 | 0.0070 | 0.0030 | **~230%**（物理主导，过重） |

波方程残差（∇²Ez+ω²ε Ez）的量纲比 curl 残差大约 **54×**。沿用 baseline 的 λ=1e-4 使 D2 的物理项变成 data 项的 ~2.3 倍--与 baseline "物理轻约束" 的机制完全不同，几乎肯定是次优的。因此 **D2 的精度劣势部分来自 λ 过重，不能据此断言"结构改造无益"**。

### 3. 诚实判定

- **切分改造**：完全验证、跨 seed 稳健、决定性收益。采纳为主指标。
- **结构改造**：实现完成、物理自洽、更稳定；但**公平的结构 A/B 需先按波残差尺度重标定 λ**（约 2e-6，使物理/data 比回到 baseline 的 ~3%），再判优劣。当前 D2 差 ~32% 主要被 λ 混淆。

## 后续

1. **（#32 已完成）λ 重标定后重跑 D2**：已用 λ=2e-6（scale-matched，残差尺度比 ~57×）重跑 ezfaraday 3-seed。公平 A/B 结论：D2-2e-6 test median 0.0660±0.0094 vs D1 0.0475±0.0075（D2 仍差 ~39%），**Ez/Faraday 在本任务无精度收益**。详见 `docs/reports/2026-07-12-ezfaraday-lambda-retune-3seed.md`。
2. 可选：调查 Faraday 推导在透镜界面的离散误差（ADR-0018 核心风险）对 D2 精度的贡献。
3. 切分重定位已定，后续实验主指标统一用 `random_held_out` 内插 test；外推仅作 stress-test 报告。

## 数据来源

- C baseline：`runs/20260710-15{0215,5748}/...`、`runs/20260710-165138/...`（3-seed，ADR-0016）。
- D1 split-A/B：`runs/20260711-16{5346,3318}/...`、`runs/20260711-181206/...`。
- D2 ezfaraday：`runs/20260711-20{1316,5413}/...`、`runs/20260711-213644/...`。
- 每个目录 `summary.json`（test best/final）、`metrics.jsonl`（per-epoch val）。
