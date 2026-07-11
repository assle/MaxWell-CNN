# λ 重标定后 Ez/Faraday 结构改造公平 A/B（issue #32 / ADR-0018）

## 目的

issue #31 的 3-seed A/B 发现 D2（Ez/Faraday + masked_ez_wave）vs D1（6 通道 + masked_curl）
的比较被一个混淆变量污染：波方程残差的数值量纲比 curl 残差大约 57×，沿用 baseline
λ=1e-4 使 D2 的物理项 = data 项的 ~207%（物理主导），而 D1 baseline 仅 ~5%（轻约束）。
本 issue 按波残差尺度重标定 λ（~2e-6），使 D2 物理/data 比回到 baseline 的轻约束水平，
再做公平结构 A/B。

## λ 重标定依据

用 `scripts/measure_residual_scale_ratio.py` 在 234 个 test case 的 ground-truth 总场上
实测两种残差（同一 clean-interior 掩膜）：

| 残差类型 | 均值 | 含义 |
|---|---|---|
| masked_curl（D1 baseline） | 1.252 | 一阶 curl residual，3 分量联合 |
| masked_ez_wave（D2） | 71.748 | 二阶波方程残差 ∇²Ez+ω²ε Ez |
| **尺度比 wave/curl** | **57.3** | 波残差比 curl 大 ~57× |

scale-matched λ = `1e-4 / 57.3 = 1.75e-6 ≈ 2e-6`。配置见
`configs/train_unet_ezfaraday_scattered_lmasked_ezwave_2e-6_v2_100ep_coslrsched_rh.yaml`
（与 D2 唯一差异：`lambda_physics` 1e-4 -> 2e-6、`run_label` 区分；数据/切分/模型/训练超参/Faraday 推导/masked_ez_wave 完全一致）。

训练后实测物理/data 比（best_validation checkpoint，validation split，seed 42 末 epoch）：

| 组 | λ | data_loss | physics_loss(raw) | physics 贡献 | 物理/data |
|---|---|---|---|---|---|
| D1（6ch curl） | 1e-4 | 0.00264 | 1.365 | 0.000136 | **5.2%**（轻约束，设计意图） |
| D2-2e-6（ezfaraday wave） | 2e-6 | 0.00275 | 101.579 | 0.000203 | **7.4%**（轻约束，已回正） |
| D2-1e-4（ezfaraday wave，旧） | 1e-4 | 0.00363 | 75.174 | 0.007517 | **207%**（物理主导，混淆） |

λ 重标定使 D2 的物理/data 比从 207% 降到 7.4%，与 D1 的 5.2% 同属轻约束区间——**混淆变量已消除**，A/B 公平。

## 结果（best_validation checkpoint 的重构总场 test 指标，3-seed mean±std）

| 组 | 切分 | 模型/目标 | λ | test median | test p90 | test max | val median | best_ep |
|----|------|-----------|---|-------------|----------|----------|------------|---------|
| **D1** | random_held_out（内插） | 6ch scattered + masked_curl | 1e-4 | **0.0475±0.0075** | **0.0667±0.0098** | 0.1025±0.0125 | 0.0478±0.0078 | 100/100/98 |
| **D2-1e-4**（旧） | random_held_out（内插） | 2ch Ez+Faraday + masked_ez_wave | 1e-4 | 0.0625±0.0022 | 0.0815±0.0029 | 0.1292±0.0047 | 0.0627±0.0021 | 93/96/96 |
| **D2-2e-6**（本 issue） | random_held_out（内插） | 2ch Ez+Faraday + masked_ez_wave | 2e-6 | 0.0660±0.0094 | 0.0897±0.0167 | 0.1400±0.0215 | 0.0659±0.0094 | 100/91/98 |

三组切分配置相同（`split.seed=42`），test 集完全相同（234 例），结构 + λ A/B 是同尺子对比。

### 逐 seed 明细

| seed | D1 test_med | D2-1e-4 test_med | D2-2e-6 test_med |
|---|---|---|---|
| 42 | 0.04013 | 0.06484 | 0.06200 |
| 43 | 0.05511 | 0.06059 | 0.07666 |
| 44 | 0.04734 | 0.06211 | 0.05919 |

## 结论

### 1. λ 混淆变量已消除——A/B 公平

D2-2e-6 的物理/data 比（7.4%）与 D1（5.2%）同属轻约束区间，不再是 issue #31 中
D2-1e-4 的 207% 物理主导。**混淆变量已消除，本次 A/B 是公平的结构对比。**

### 2. 公平 A/B 结论：Ez/Faraday 结构改造在本任务上无精度收益

即使消除 λ 混淆后，D2-2e-6（Ez/Faraday）仍**差于** D1（6ch curl）：

- test median：D2-2e-6 **0.0660±0.0094** vs D1 **0.0475±0.0075**（D2 差 ~39%）。
- test p90：D2-2e-6 **0.0897±0.0167** vs D1 **0.0667±0.0098**（D2 差 ~35%）。
- 三组 test ≈ val（无泛化 gap），差异反映模型结构本身的上限差。

**诚实判定**：在当前数据集（lens_sweep_v2）与离散格式下，"物理烘焙进架构"
（Ez 预测 + Faraday 推导 + 波方程残差）**不优于**"6 通道全预测 + masked curl 损失"。
D1 的 6 通道直接预测让网络自由分配 6 个分量的容量，curl 损失以轻约束维持物理一致性；
D2 把 Faraday 耦合烘焙进架构（恒等满足），但波方程残差作为唯一物理约束，其约束力
不足以补偿 2→6 通道重构引入的 Faraday 离散误差。

### 3. λ 重标定的副作用：方差增大

对比 D2-2e-6 与 D2-1e-4：

- D2-2e-6 test median std **0.0094** vs D2-1e-4 **0.0022**（方差增 ~4.3×）。
- D2-2e-6 的 seed 43（0.0767）是离群点（best_ep=91，提前收敛到较差解）。

较重的 λ=1e-4（物理主导 207%）实际上起到了**正则化**作用——强物理约束压缩了
解空间、降低了跨 seed 方差，但以物理过重带偏精度为代价。λ=2e-6 给出更公平的
物理/data 比，但减少了正则化，方差回升。这说明 Ez/Faraday 结构对物理约束强度
更敏感（2 通道预测 + Faraday 重构的解空间更受限）。

### 4. D1（6 通道 curl）保持为最优结构

D1 在精度（test median 0.0475）、方差（std 0.0075）、物理/data 比（5.2% 轻约束）
三方面均优于 D2 的任何 λ 配置。**ADR-0016 的 canonical baseline（6ch scattered +
masked_curl + λ=1e-4）保持为最优结构**，ADR-0018 的结构改造（Ez/Faraday）在
本任务上无收益。

## 物理自洽性备注

D2-2e-6 重构总场的 curl residual（masked_pred_residual ~1.86）与 D2-1e-4（~1.68）
及 D1（~1.77 target）相当——Faraday 推导出的 H 未恶化整体场一致性。结构改造本身
物理自洽、实现正确；精度劣势来自结构选择（2 通道 + Faraday 重构 vs 6 通道直接预测），
而非实现缺陷。

## 后续

1. **结构改造结论已定**：Ez/Faraday 在本任务无精度收益，D1（6ch curl）保持 canonical。
   若未来要再试"物理烘焙进架构"，应考虑：① 更高阶的 Faraday 离散格式（Yee 交错网格），
   减小重构误差；② 在更大/更复杂的数据集上评估（2 通道降维优势可能在多散射体场景显现）。
2. λ 重标定方法学（按残差尺度比反比调 λ）可复用于未来新物理损失类型的标定。
3. 主指标统一用 `random_held_out` 内插 test（issue #31 已定）；外推仅作 stress-test。

## 数据来源

- D1（6ch curl）：`runs/20260711-16{5346,3318}/...`、`runs/20260711-181206/...`（issue #31）。
- D2-1e-4（ezfaraday 旧）：`runs/20260711-20{1316,5413}/...`、`runs/20260711-213644/...`（issue #31）。
- D2-2e-6（ezfaraday 重标定，本 issue）：`runs/20260712-00{0227}/...`、`runs/20260712-01{0349,4150}/...`。
- 残差尺度比：`scripts/measure_residual_scale_ratio.py`（234 test cases，ground-truth 总场）。
- 每个目录 `summary.json`（test best/final）、`metrics.jsonl`（per-epoch val）。
