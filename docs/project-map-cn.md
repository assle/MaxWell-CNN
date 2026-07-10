# MaxWell-CNN 全局地图

> 这份文档只负责帮人重新掌控项目全局。它不是新的实验计划，也不是实现细节清单。

## 一句话版本

当前项目做的是：用 Meep 生成双凸透镜的 FDTD 电磁场数据，再训练 U-Net 学会从透镜/入射条件预测稳态复电磁场。

主线只有两条：

```text
FDTD 数据生成线:
configs/lens_sweep_v1.yaml
  -> maxwell_fdtd.generate_batch
  -> data/lens_sweep_v1.h5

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

configs/lens_sweep_v1.yaml
  参数扫描配置，决定生成多少个 simulation case

src/maxwell_fdtd/config.py
  读取并校验单个 FDTD 配置

src/maxwell_fdtd/batch_config.py
  把 parameter sweep 展开成多个 simulation case

src/maxwell_fdtd/lens.py
  计算双凸透镜几何和 epsilon mask

src/maxwell_fdtd/monitor.py
  决定导出哪块空间区域；当前 lens_sweep_v1 用 full_domain

src/maxwell_fdtd/meep_backend.py
  调 Meep 运行 FDTD，并提取 epsilon 和 Hx/Hy/Ez 字段

src/maxwell_fdtd/hdf5.py
  把多 case 数据写入 HDF5

src/maxwell_fdtd/generate_batch.py
  批量生成入口
```

当前数据集：

```text
data/lens_sweep_v1.h5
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
2. 打开 data/lens_sweep_v1.h5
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

### C. 散射场预测目标 + masked 物理损失（ADR-0014 / ADR-0015，待重生成数据后训练）

角度相位坡度修正后的新实验组。预测目标改为散射场（总场 − β 标定入射场先验）：
监督损失与标准化在散射场、评估指标与物理残差在重构总场（散射 + 标定入射）。
所有配置设 `prediction_target: scattered`。β 标定是因为 FDTD 入射波幅度/相位与
解析单位先验不一致（见 `docs/reports/2026-07-09-angle-fix-convergence-and-scattered-calibration.md`）。

代表配置：

```text
configs/archive/train_unet_heprior_scattered_lphys_0.yaml        # 散射场 + 纯监督（A/B 对照 B 组 lphys_0）
configs/archive/train_unet_heprior_scattered_lmasked_1e-4.yaml   # 散射场 + masked 物理
configs/archive/train_unet_heprior_scattered_lmasked_3e-4.yaml
configs/archive/train_unet_heprior_scattered_lmasked_1e-3.yaml
```

这些实验回答的是：

```text
散射场目标（vs 总场目标）是否提升监督与 masked-physics 模型的角度外推？
```

前置条件：

```text
先用相位坡度修正后的 amp_func 重生成 data/lens_sweep_v1.h5（sim_time=200 已验证足够）。
```

## 当前 runs 怎么看

每个目录：

```text
runs/<timestamp>_unet_lens_sweep_v1_seed42_lphys<value>_<label>/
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

## 当前结论

到目前为止，项目不应该继续把主要精力放在细扫 full-domain `lambda_physics`。

原因：

```text
1. H/E incident prior 已经显著改善 field error。
2. full-domain lambda_physics 继续调，收益变小。
3. full-domain physics residual 可能混入 source、边界、材料界面噪声。
```

代表性 masked residual 消融结果已经归档到：

```text
docs/reports/2026-07-08-masked-residual-ablation.md
```

当前推荐的 physics-informed 折中候选是 `masked_curl 3e-4`：它的 `relative_field_error_median` 仍有竞争力，同时 `relative_field_error_p90` 和 `masked_pred_residual` 在代表性对比中最好。

## 下一阶段的清晰问题

下一阶段不是“再找一个更好的 lambda”。

下一阶段要回答的是：

```text
如果把 physics residual 限制在更干净的 clean-interior 区域，
它能不能成为比 full-domain residual 更有用的物理约束？
```

最小实验对照：

```text
A. supervised-only
   L = L_data

B. full-domain physics-informed
   L = L_data + lambda_full * L_full_domain_physics

C. masked physics-informed
   L = L_data + lambda_masked * L_masked_physics
```

但注意：

```text
best_validation.pt 仍然按 validation.relative_field_error_median 选。
masked residual 暂时不要变成模型选择指标。
```

## 现在该停下来的东西

暂时不要继续增加：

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
full-domain physics loss vs masked physics loss，
谁更适合作为下一阶段的物理约束？
```
