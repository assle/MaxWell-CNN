# MaxWell-CNN 全局地图

> 这份文档只负责帮人重新掌控项目全局。它不是新的实验计划，也不是实现细节清单。

## 一句话版本

当前项目做的是：用 Meep 生成双凸透镜的 FDTD 电磁场数据，再训练 U-Net 学会从透镜/入射条件预测稳态复电磁场。

主线只有两条：

```text
FDTD 数据生成线:
configs/lens_sweep_v2.yaml (当前; v1 为历史)
  -> maxwell_fdtd.generate_batch
  -> data/lens_sweep_v2.h5

模型训练线:
configs/train_unet_*.yaml
  -> maxwell_train.train
  -> runs/<Training run>/
```

## 模块地图

### FDTD 数据生成线

```text
configs/fdtd_lens.yaml
  单个 simulation case 的基础配置

configs/lens_sweep_v2.yaml
  当前参数扫描配置（v2 加密角度，1560 例）；configs/lens_sweep_v1.yaml 为历史

src/maxwell_fdtd/config.py
  读取并校验单个 FDTD 配置

src/maxwell_fdtd/batch_config.py
  把 parameter sweep 展开成多个 simulation case

src/maxwell_fdtd/lens.py
  计算双凸透镜几何和 epsilon mask

src/maxwell_fdtd/monitor.py
  决定导出哪块空间区域；lens_sweep_v1/v2 均用 full_domain

src/maxwell_fdtd/meep_backend.py
  调 Meep 运行 FDTD，并提取 epsilon 和 Hx/Hy/Ez 字段

src/maxwell_fdtd/hdf5.py
  把多 case 数据写入 HDF5

src/maxwell_fdtd/generate_batch.py
  批量生成入口
```

当前数据集：

```text
data/lens_sweep_v2.h5 (当前; v1 为历史)
```

它包含：

```text
epsilon: [N, Ny, Nx]
fields:  [N, 6, Ny, Nx]
field channels:
  hx_real, hx_imag, hy_real, hy_imag, ez_real, ez_imag
```

### 模型训练线

```text
configs/train_unet_*.yaml
  一次训练使用的配置：数据、split、输入通道、模型、loss、输出目录

src/maxwell_train/fields.py
  导出场通道顺序与数量的单一来源（field channel 契约的代码侧镜像；权威来源仍是 HDF5 属性 field_component_order）

src/maxwell_train/config.py
  读取并校验训练配置

src/maxwell_train/dataset.py
  从 HDF5 读取每个 simulation case

src/maxwell_train/input_channels.py
  生成模型输入通道，例如 epsilon、wavelength、incident angle、incident field prior

src/maxwell_train/splits.py
  划分 train / validation / test

src/maxwell_train/standardization.py
  对输出场通道做训练侧标准化

src/maxwell_train/models/unet.py
  当前唯一模型：U-Net

src/maxwell_train/losses.py
  训练时优化的 loss

src/maxwell_train/physics.py
  Maxwell curl residual 的计算

src/maxwell_train/metrics.py
  训练后/验证时报告的指标

src/maxwell_train/evaluation.py
  评估器：持有物理上下文一次，承载 train/validation/test 评估、损失分项与 clean-interior 掩膜构造

src/maxwell_train/checkpoint.py
  checkpoint 的保存 / 加载 / 重建（payload schema 的唯一 owner）

src/maxwell_train/experiment.py
  创建 runs/<Training run>/ 并保存 manifest、metrics、summary、checkpoints

src/maxwell_train/train.py
  训练入口（编排层）：串起数据加载、切分、训练循环与评估；评估与检查点逻辑分别下沉到 evaluation.py 与 checkpoint.py
```

## 训练流程

```text
1. 读取训练 YAML
2. 打开 data/lens_sweep_v2.h5（当前）
3. 按 incident_angle 做 parameter-held-out split
4. 构造输入通道 X
5. 读取目标场 y = fields
6. 只用 train split 拟合标准化参数
7. 训练 U-Net
8. 每个 epoch 评估 train 和 validation
9. 用 validation.relative_field_error_median 选择 best_validation.pt
10. 训练结束后，只在 test 上评估 best_validation.pt 和 final.pt
11. 写入 runs/<Training run>/
```

注意：

```text
train:
  用来更新模型权重

validation:
  每个 epoch 评估，用来选 best_validation.pt

test:
  训练结束后才评估，不能用来挑模型
```

## 当前最重要的英文词

```text
FDTD dataset
  一整份仿真数据集，例如 data/lens_sweep_v1.h5

Simulation case
  一个具体仿真样本，也就是 HDF5 里的一行

Training run
  一次训练命令产生的完整结果目录，例如 runs/20260629-...

Supervised baseline
  只用数据误差训练：L = L_data

Physics-informed surrogate model
  数据误差 + 物理残差训练：L = L_data + lambda * L_physics

Primary baseline
  被指定为后续对比基准的参考 physics-informed surrogate 实例（ADR-0016）

Scattered-field prediction target
  模型预测散射场（总场 − β 标定入射先验）；评估仍在重构总场上算

Relative field error
  预测场和 FDTD 真值的相对误差；这是主指标

Physics residual
  把预测场代回 Maxwell 方程，看它不满足方程的程度；这是诊断指标

Full-domain physics residual
  在整个导出区域上算 physics residual

Masked physics residual
  排除 source / 边界 / 材料界面后，只在 clean-interior 区域算 physics residual
```

## 当前指标怎么读

最重要的是这个：

```text
relative_field_error_median
```

它回答：

```text
模型预测的电磁场整体准不准？
```

越低越好。当前 `best_validation.pt` 就是按 validation 上这个指标最低来选。

辅助指标：

```text
relative_field_error_p90
```

它回答：

```text
比较差的那批样本表现怎么样？
```

越低越好。

```text
physics_residual
```

它回答：

```text
模型预测场代回 Maxwell 方程后，物理一致性如何？
```

越低通常越好，但它现在是 full-domain residual，可能受 source、边界、材料界面影响。

## 现有实验分组

### A. 没有 incident H/E prior 的旧实验

这些配置只用了：

```text
epsilon
wavelength
sin/cos incident angle
incident Ez prior
```

代表配置：

```text
configs/archive/train_unet_lphys_0.yaml
configs/archive/train_unet_lphys_1e-4.yaml
configs/archive/train_unet_lphys_3e-4.yaml
configs/archive/train_unet_lphys_1e-3.yaml
...
```

这些实验回答的是：

```text
只给 Ez incident prior 时，调 full-domain lambda_physics 有没有帮助？
```

### B. 加了 incident H/E prior 的新实验

这些配置额外加入：

```text
incident_hx_real
incident_hx_imag
incident_hy_real
incident_hy_imag
```

代表配置：

```text
configs/archive/train_unet_heprior_lphys_0.yaml
configs/archive/train_unet_heprior_lphys_1e-5.yaml
configs/archive/train_unet_heprior_lphys_3e-5.yaml
configs/archive/train_unet_heprior_lphys_1e-4.yaml
configs/archive/train_unet_heprior_lphys_3e-4.yaml
configs/archive/train_unet_heprior_lphys_1e-3.yaml
```

这些实验回答的是：

```text
加入 H/E incident prior 后，full-domain lambda_physics 有没有帮助？
```

目前观察：

```text
incident H/E prior 的收益明显大于继续细调 full-domain lambda_physics。
```

### C. 散射场预测目标 + masked 物理损失（ADR-0014 / ADR-0015）- 当前主线

角度相位坡度修正后的实验组。预测目标改为散射场（总场 − incident field calibration 标定的入射场先验）：
监督损失与标准化在散射场、评估指标与物理残差在重构总场（散射 + 标定入射）。
所有配置设 `prediction_target: scattered`。

数据已从 v1（12 训练角度、step 5°）加密到 v2（23 训练角度、0–55° step 2.5° + test {60,65,70}°，1560 例），
见 `configs/lens_sweep_v2.yaml` / `data/lens_sweep_v2.h5`。

**当前 primary baseline**（ADR-0016，阶段末指定）：

```text
configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched.yaml
  scattered + masked Maxwell curl、λ=1e-4，v2 数据，100 epoch + cosine LR
```

诚实外推水平（3-seed）：test median ~0.42、p90 ~0.65。A/B 单 seed 的 0.376/0.553 经 3-seed 证实为偏优采样、不可复现。
其余 C 组扫描配置（λ=1e-3/3e-4、v1、40ep 等）已归档至 `configs/archive/`。

这一组回答的是：散射场目标（vs 总场目标）是否提升角度外推？结论见下「当前结论」。

### D. 切分改造 + Ez/Faraday 结构改造（ADR-0018 / issue #31）- 当前主线

issue #31 两项**独立可 A/B** 的改动，对照 C 组 primary baseline（保持为对照，不变）：

1. **切分改造**：新增 `random_held_out` 内插 test（大角度 ≥60° 纳入训练，按入射角分层随机留出跨全角度的内插 test 为主指标）；`parameter_held_out` 外推 test 保留为次要 stress-test。
2. **结构改造**：网络只预测散射场 Ez（2 通道），由离散 Faraday 定律推导 Hx/Hy（Faraday 耦合由构造恒等满足）；物理损失从 masked curl 改为 ε-aware 波方程残差（`masked_ez_wave`，在重构总场上算）。

配置：

```text
configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched_rh.yaml
  切分改造 A/B：6 通道 scattered + masked curl 不变，仅 split 改为 random_held_out
  （隔离"切分改造"单独效果：对照 C primary baseline）

configs/train_unet_ezfaraday_scattered_lmasked_ezwave_1e-4_v2_100ep_coslrsched_rh.yaml
  新方法：scattered_ez（2 通道 Ez + Faraday 推导 H）+ masked_ez_wave + random_held_out
  （隔离"结构改造"效果：对照上面 _rh 配置，切分同为 random_held_out）
```

A/B 对照（数据/训练超参 v2、100ep、cosine、λ=1e-4、seed 42/43/44 与 C baseline 一致，只动被验证变量）：

```text
隔离切分改造：C primary baseline  ↔  D 配置 1（_rh）        只切分变
隔离结构改造：D 配置 1（_rh）      ↔  D 配置 2（ezfaraday）  只结构变
```

HDF5 导出契约（总场，ADR-0003）、β 标定（ADR-0015）、checkpoint 选择（validation relative_field_error median，ADR-0011）均不变。

这一组回答的是：① 把外推降为内插（大角度纳入训练）后，主指标的真实上限是多少？② 物理烘焙进架构（Ez+Faraday 推导）vs 物理损失惩罚（6 通道 curl 残差）哪个更好？

**3-seed A/B 结论（2026-07-11，详见 `docs/reports/2026-07-11-ezfaraday-split-ablation-3seed.md`）**：

- ① 切分改造**决定性成功**：同一 6 通道模型，外推 test median 0.417 -> 内插 test median **0.0475±0.006**（~8.8×，3-seed 稳健）；D1 test median (0.048) ≈ val median (0.048)，无泛化 gap--证明 test 已是内插、70° 失效是数据/外推问题。**采纳 `random_held_out` 内插 test 为主指标**。
- ② 结构改造**已实现、物理自洽，但公平 A/B 确认在本任务上无精度收益（#32 已完成）**：issue #31 发现 λ 混淆（波残差量纲比 curl 大 ~57×，λ=1e-4 使 D2 物理/data ≈ 207% vs D1 ~5%）。#32 按残差尺度比重标定 λ=2e-6（物理/data 降到 7.4%），3-seed 公平 A/B：D2-2e-6 test median **0.0660±0.0094** vs D1 **0.0475±0.0075**（D2 仍差 ~39%）。**Ez/Faraday 结构不优于 6 通道 curl**；D1 保持 canonical（ADR-0016）。详见 `docs/reports/2026-07-12-ezfaraday-lambda-retune-3seed.md`。

## 当前 runs 怎么看

每个目录：

```text
runs/<timestamp>_unet_lens_sweep_v{1,2}_seed<seed>_lphys<value>_<label>/
```

重要文件：

```text
config_source.yaml
  当时用的原始配置

config_resolved.yaml
  解析后的配置

metrics.csv / metrics.jsonl
  每个 epoch 的 train/validation 指标

summary.json
  best_validation.pt 和 final.pt 在 test 上的最终结果

checkpoints/best_validation.pt
  validation.relative_field_error_median 最低的模型

checkpoints/final.pt
  最后一个 epoch 的模型
```

快速判断一个 run：

```text
先看 summary.json:
  best_validation.test.relative_field_error_median
  best_validation.test.relative_field_error_p90
  best_validation.test.physics_residual
```

### 当前关键 runs 映射（3-seed A/B，issue #31）

| run 目录（`runs/...`，3 seed=42/43/44） | 配置 | 切分 | test median | test p90 |
|---|---|---|---|---|
| `20260710-150215/155748/165138_..._coslrsched` | C baseline（6ch scattered+masked_curl） | parameter_held_out（外推≥60°） | 0.417±0.023 | 0.648±0.046 |
| `20260711-165346/173318/181206_..._coslrsched_rh` | D1 split-A/B（同 C，仅切分变） | random_held_out（内插） | **0.0475±0.006** | **0.067±0.008** |
| `20260711-201316/205413/213644_..._ezfaraday_..._rh` | D2 ezfaraday（2ch Ez+Faraday+masked_ez_wave） | random_held_out（内插） | 0.0625±0.002 | 0.081±0.002 |

| `20260712-00{0227}/...`、`runs/20260712-01{0349,4150}/...` | D2-2e-6 ezfaraday λ 重标定（#32） | random_held_out（内插） | 0.0660±0.009 | 0.090±0.017 |

D1 与 D2 切分配置相同（`split.seed=42`），test 集完全相同（234 例），结构 + λ A/B 是同尺子干净对比。完整 per-seed 数值见各 run 的 `summary.json` 与 `docs/reports/2026-07-12-ezfaraday-lambda-retune-3seed.md`。

## 当前结论

primary baseline 已指定（ADR-0016）：scattered-field prediction target + masked Maxwell curl、λ=1e-4
（`configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched.yaml`）。
诚实外推水平（3-seed）：test median ~0.42 / p90 ~0.65。

训练侧调参（epoch / LR schedule / 数据加密）已达收益上限（#27、#28 已关闭）：

```text
1. 加密角度改善了内插（val median 0.164->0.075），未转化为 ≥60° 外推。
2. 加 epoch + cosine LR 稳定了尾部（p90 0.771->0.648），但 median 未改善、收敛仍卡末轮（best_ep=[95,99,100]）。
3. p90 诊断定位：top-10% 最差 case 跨 seed 全为 70° 大角度外推极限（60° p90 稳定 0.32、70° 0.81–0.97）。
```

masked vs full-domain physics loss 之争已结案：masked 胜出并成为 baseline 物理损失。
代表性消融与 3-seed 巩固结果归档于 `docs/reports/`（2026-07-08 ~ 2026-07-10）。
继续在训练侧扫 lambda / epoch / schedule 不再产生收益。

**issue #31 结论（2026-07-11，ADR-0018）**：70° 外推失效的根因已定--是**数据/外推问题**（非模型容量/正则）。切分重定位（`random_held_out` 内插 test，大角度纳入训练）3-seed 决定性验证：同一模型外推 test median 0.417 -> 内插 0.0475（~8.8×），且 test ≈ val（无泛化 gap）。**主指标从外推重定位为内插**，模型内插真实上限 ~0.05；`parameter_held_out` 外推保留为次要 stress-test。

**issue #32 结论（2026-07-12，ADR-0018）**：λ 重标定消除混淆变量后，公平 A/B 确认 **Ez/Faraday 结构改造在本任务上无精度收益**。按波残差/curl 残差尺度比（~57×，`scripts/measure_residual_scale_ratio.py` 实测）重标定 λ=2e-6，使 D2 物理/data 比从 207% 降到 7.4%（与 D1 的 5.2% 同属轻约束）。3-seed 公平 A/B：D2-2e-6 test median 0.0660±0.0094 vs D1 0.0475±0.0075（D2 仍差 ~39%）。D1（6ch curl，ADR-0016 canonical）保持最优结构。附带发现：较重 λ=1e-4 起正则化作用（D2-1e-4 std 0.0022 vs D2-2e-6 std 0.0094）。

## 下一阶段的清晰问题

full-domain vs masked physics loss 已结案（masked 胜出，ADR-0016）。下一阶段要回答的是：

```text
70° 大角度外推失效的根因在数据/标定侧还是模型侧？
```

两个方向（另开 issue）：

```text
A. 数据/标定侧：70° β 标定修正（ADR-0015 可选第三步）。
   当前 β 从全场拟合，大角度处入射波非理想平面波，标定可能失准。

B. 模型侧：容量 / 正则。
   55°->70° 跨 15° 是训练域最远外推点，可能需要更强外推能力或正则。
```

注意：

```text
best_validation.pt 仍按 validation.relative_field_error_median 选。
外推指标（≥60° test）是主判据，内插指标只作收敛参考。
```

> **更新（issue #31 / ADR-0018，3-seed A/B 已完成）**：上述"外推为主判据"的方法学已重定位**并验证**。
> p90 诊断 + 3-seed A/B 证实 70° 失效是**数据问题**（55->70° 跨 15° 纯外推对插值型 NN 不可能），非模型容量/正则问题。ADR-0018 两项决策的 A/B 结论：
> ① 切分重定位**决定性成功**--同一 6 通道模型外推 test median 0.417 -> 内插 0.0475（~8.8×，3-seed 稳健），采纳 `random_held_out` 内插 test 为**主指标**，`parameter_held_out` 外推降为次要 stress-test；
> ② 结构改造（Ez+Faraday）公平 A/B 已完成（#32）：λ 重标定后 D2-2e-6 test median 0.0660±0.0094 vs D1 0.0475±0.0075，**Ez/Faraday 在本任务无精度收益**，D1（6ch curl）保持 canonical。若未来再试"物理烘焙进架构"，应考虑更高阶 Faraday 离散格式或在更复杂多散射体数据集上评估。
> 详见 `docs/adr/0018-*.md`、`docs/reports/2026-07-12-ezfaraday-lambda-retune-3seed.md`。

## 现在该停下来的东西

暂时不要继续：

```text
在训练侧扫 lambda_physics / 加 epoch / 换 LR schedule
```

这三条已在 #27/#28 验证达收益上限，继续做不产生新信息。也不要继续增加：

```text
新的英文指标
新的 ratio
新的硬阈值
新的模型结构
新的数据集 schema
新的 experiment tracking 系统
```

先把项目收敛到这个问题：

```text
70° 外推失效是 β 标定问题（数据侧）还是容量/正则问题（模型侧）？
```
