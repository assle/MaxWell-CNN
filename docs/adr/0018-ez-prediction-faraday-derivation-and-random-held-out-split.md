# Ez 预测 + Faraday 推导结构改造；切分重定位为内插 test

issue #31 两项决策，互相独立、可分别 A/B 验证，避免两个变量同时改变造成混淆：

1. **切分重定位**：新增 `random_held_out` 切分，把大角度（≥60°）case 纳入训练，引入一个跨全角度（按 `incident_angle_deg` 分层）随机留出的**内插 test** 作为主指标；既有 `parameter_held_out`（外推 test）保留为次要 stress-test。
2. **结构改造**：网络只预测散射场 Ez（2 实通道），由离散 Faraday 定律推导散射场 Hx/Hy，使 Faraday 耦合由构造恒等满足；Maxwell 损失退化为预测 Ez 上的 ε-aware 波方程残差。

依据见 `docs/reports/2026-07-11-structure-data-split-optimization.md`。

## 背景

- **外推是数据问题**：canonical baseline（ADR-0016）3-seed 100ep+cosine 下内插 val median ~0.044 极好，但 ≥60° 外推 test median ~0.42、70° p90 失效。p90 诊断证实 top-10% 最差 case 跨 seed 全为 70°（55->70° 跨 15° 是训练域最远外推点）；纯参数外推对插值型 NN 是不可能任务。文献中无主要代理论文把纯参数外推作唯一主指标（WaveY-Net、PIC2O-Sim 均测设计空间内插）。训练侧调参（epoch / LR schedule）已到收益上限（ADR-0016 根因结论）。
- **物理损失是旧路线**：模型当前预测全部 6 通道并用 Maxwell curl residual 损失惩罚三分量间不一致。PIC2O-Sim（arXiv:2406.17810）把"U-Net + Maxwell 残差损失"列为旧路线，转向把物理烘焙进**架构**。WaveY-Net（arXiv:2203.01248）即范例：只预测 1 个场分量、由 Maxwell 离散形式推导其余分量，使耦合关系恒等满足而非靠损失惩罚。

## 决策

### 切分：`random_held_out`

- `splits.py` 新增 `build_random_held_out_split`：按 `incident_angle_deg` 分层，每个角度值按 `test_fraction` 随机留出进入 test（跨全角度内插留出），其余按 `validation_fraction` 采样 validation，剩下为 train。train/validation/test 互不相交、合并覆盖全部 case；固定 seed 确定可复现；每个角度值（含 60/65/70°）在 test 中有代表（user story 3）。
- `parameter_held_out` 配置与 `test_incident_angle_min_deg` 语义不变，保留为次要 stress-test（外推仍可报告，不作为唯一通过门槛）。
- 主指标从"外推 test"重定位为"内插 test"，与文献对齐。这是方法学纠偏，非放弃严谨。

### 结构：Ez 预测 + Faraday 推导

- **模型输出**：U-Net 输出从 6 通道改为 2 通道（散射场 Ez 实/虚）。新增 `prediction_target: scattered_ez`。
- **Faraday 推导**（`physics.py: faraday_derive_h_from_ez`）：`Hx = (-i/ω)∂Ez/∂y`、`Hy = (i/ω)∂Ez/∂x`（`exp(-iωt)`、TMz、`mu=1`），中心差分（内部 `O(dx²)`、边界一阶保形）。连续 Faraday 不含 ε（Ez 与其一阶导在 TMz 介质界面连续），故推导 ε-free；ε 只进入二阶波方程残差。ε-aware 处理透镜界面跳变的需求落在波方程残差（逐格点 ε）上。
- **总场重构**（`physics.py: reconstruct_total_from_ez`）：`total_Ez = scattered_Ez + β·incident_Ez`；`total_H = Faraday(total_Ez)`。因 Faraday 线性，`Faraday(scattered_Ez) + Faraday(incident_Ez) = Faraday(total_Ez)`，故直接在 total_Ez 上推导即自洽--入射场 H 先验与 Faraday 推导用同一离散约定（user story 10）。
- **Maxwell 损失**（`physics.py: ez_wave_residual` / `masked_ez_wave_residual`）：从三分量 curl residual 改为预测 Ez 上的波方程残差 `∇²Ez + ω²ε Ez`（Ampere 一致性；Faraday 已由构造恒等满足），ε-aware，在重构总场上算（ADR-0015 一致性：物理在总场）。新增 `physics_loss: masked_ez_wave`（full-domain `ez_wave` 亦可用）。
- **通道标准化**：`FieldChannelStandardizer` 通用化为按通道数拟合（不再硬编码 6），Ez 模式在散射场 Ez（2 通道）上拟合。
- **β 标定**：不变（ADR-0015，逐 case 全场三分量最小二乘；Ez 模式只用其 Ez 通道，H 由 Faraday 推导、不使用先验 H）。
- **HDF5 导出 / checkpoint 选择**：不变（总场 ADR-0003；validation `relative_field_error_median` ADR-0011）。
- **canonical baseline 对照保留**：6 通道 scattered + masked curl（ADR-0016）作为对照，Ez-only/Faraday 变体相对它做 A/B。

## 与术语表的关系

`CONTEXT.md` 新增词条 **Random held-out split**、**Faraday-derived field prediction**、**Ez wave-equation residual**（见 CONTEXT.md）。与既有词条不冲突：`Scattered-field prediction target`（6 通道散射场）由 `Faraday-derived field prediction`（2 通道 Ez + 推导 H）扩展；`Parameter-held-out split` 保留；`Maxwell curl residual` 与 `Ez wave-equation residual` 并列（前者三分量 curl，后者 Ez 单分量波方程）。

## 后果

- **A/B 增量验证**：切分改造与结构改造可分别 A/B（先 6 通道模型在新内插切分 vs 旧外推切分，再 Ez-only/Faraday vs 6 通道）。配置：`configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched_rh.yaml`（切分改造 A/B）、`configs/train_unet_ezfaraday_scattered_lmasked_ezwave_1e-4_v2_100ep_coslrsched_rh.yaml`（结构+切分新方法）。
- **核心实现风险**：离散 Faraday 推导在透镜界面放大误差。分析表明 TMz 下 Ez 与其一阶导在界面连续（H 连续），故一阶 Faraday 推导用中心差分即可，ε 跳变只影响二阶波方程残差（masked 残差排除界面带）。Yee 交错网格 / ε-aware 动态卷积（PIC2O P3）列为后续（见 issue Out of Scope）。
- **诚实限定**：Ez 预测 + Faraday 推导改善"场分量一致性 + 输出维度"，不直接解决外推（外推由切分改造/数据解决）。
- 关联 ADR-0015（散射场预测目标）、ADR-0016（canonical baseline 对照）、ADR-0003（导出契约不变）、ADR-0011（checkpoint 选择不变）、ADR-0005（不 import Meep）。

## 实施状态（2026-07-11，issue #31）

代码、配置、测试与 3-seed A/B 均已完成。详见 `docs/reports/2026-07-11-ezfaraday-split-ablation-3seed.md`。

- **切分改造：完全验证、决定性、跨 seed 稳健**。同一 6 通道模型仅切分改变：外推 test median 0.417 -> 内插 test median **0.0475±0.0061**（~8.8× 改善），p90 0.648 -> 0.067。D1 test median (0.0475) ≈ val median (0.0478)，无泛化 gap（test 已是内插）；C baseline test (0.42) ≫ val (0.04) 的巨大 gap 即外推。3-seed 确认 issue 根因论断：70° 失效是数据/外推问题、非模型问题。采纳 `random_held_out` 内插 test 为**主指标**，`parameter_held_out` 保留为次要 stress-test。
- **结构改造：已实现、物理自洽，但公平 A/B 确认在本任务上无精度收益（#32 已完成）**。issue #31 发现 λ 混淆（波方程残差量纲比 curl 大 ~57×，λ=1e-4 使 D2 物理/data ≈ 207% vs D1 ~5%）。#32 按残差尺度比重标定 λ=2e-6（物理/data 降到 7.4%，与 D1 的 5.2% 同属轻约束），3-seed 公平 A/B：D2-2e-6 test median **0.0660±0.0094** vs D1 **0.0475±0.0075**（D2 仍差 ~39%）。λ 重标定消除了混淆但未逆转结论--**Ez/Faraday 结构在本数据集上不优于 6 通道 curl**。附带发现：较重 λ=1e-4 起正则化作用（D2-1e-4 std 0.0022 vs D2-2e-6 std 0.0094），轻约束后方差回升。D1（6ch curl）保持 canonical（ADR-0016）。详见 `docs/reports/2026-07-12-ezfaraday-lambda-retune-3seed.md`。
- **代码/配置/测试**：如上文（切分 + Faraday 推导 + 波残差 + 通用标准化 + scattered_ez 管线；290 项训练侧测试通过，3 项 CLI `--help` 失败为环境问题：`maxwell_train` 未在 wheel 包内，需 `PYTHONPATH=src`，与本改动无关）。

- **切分**：`splits.py` `build_random_held_out_split` + `build_split` 分派；`config.py` 新增 `SplitConfig.test_fraction`、`SUPPORTED_SPLIT_STRATEGIES` 加 `random_held_out`、按策略校验。
- **结构**：`physics.py` `faraday_derive_h_from_ez` / `reconstruct_total_from_ez` / `ez_wave_residual` / `masked_ez_wave_residual`；`config.py` 新增 `prediction_target: scattered_ez`、`physics_loss: ez_wave`/`masked_ez_wave`、按目标校验 `out_channels`（6 vs 2）；`standardization.py` 通用化为按通道数；`target.py` `scattered_ez_fields` / `calibrated_incident_ez_for_row`；`evaluation.py` 模式感知 `reconstruct_total` + `build_mask` 含 `masked_ez_wave`；`losses.py` 分派 ez_wave 族；`train.py` 接 `scattered_ez` 目标。
- **测试（三 seam）**：`tests/test_splits.py`（random_held_out 不相交/完整/分层/确定/seed 变化）；`tests/test_physics_residual.py`（Faraday 推导 vs 解析 H、波方程残差在真值 Ez 近零、ε-aware 介质对比、Ez->Faraday->重构总场往返 relative_field_error≈0、Faraday 耦合恒等）；`tests/test_evaluation.py`（scattered_ez reconstruct 6 通道、masked_ez_wave 损失有限可微、split_row、完美预测往返）；`tests/test_train_cli.py`（scattered_ez + masked_ez_wave 端到端训练、random_held_out 端到端训练）。290 项训练侧测试通过（3 项 CLI `--help` 失败为环境问题：包未 editable 安装，与本改动无关）。
- **配置**：`configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched_rh.yaml`（切分改造 A/B）、`configs/train_unet_ezfaraday_scattered_lmasked_ezwave_1e-4_v2_100ep_coslrsched_rh.yaml`（新方法）。
- **配置（#32 λ 重标定）**：`configs/train_unet_ezfaraday_scattered_lmasked_ezwave_2e-6_v2_100ep_coslrsched_rh.yaml`（λ=2e-6，scale-matched）；`scripts/measure_residual_scale_ratio.py`（残差尺度比量化）、`scripts/analyze_3seed_ablation.py`（3-seed 对比分析）。
