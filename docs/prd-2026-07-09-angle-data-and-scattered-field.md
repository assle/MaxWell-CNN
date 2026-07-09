## 实施状态（2026-07-09，commit 0989a14）

代码与测试已完成并提交 `main`；详见 `docs/reports/2026-07-09-angle-fix-convergence-and-scattered-calibration.md` 与 ADR-0014 / ADR-0015。

- **已完成（代码+测试）**：Part A 相位坡度（`meep_backend` amp_func，实测 0°→60° rel_L2 ~1.44）；Part B 散射场目标（`prediction_target` 开关、`target.py` β 标定、`Evaluator.reconstruct_total`、散射场标准化、重构总场评估）。
- **实施更正**：稳态收敛检查发现复值场全局相位漂移 + FDTD 入射幅度 |β|≠1，故 PRD 字面 `total − prior`（β=1）有害；改为 `total − β·prior`（β 全场拟合标定），即 user story 4 的真正实现。
- **运行时待执行**：① 删旧 `data/lens_sweep_v1.h5` 后 `generate_batch` 重生成（sim_time=200 已够）；② A/B 训练（`train_unet_heprior_lphys_0` vs `train_unet_heprior_scattered_lphys_0`，及 masked 变体 `train_unet_heprior_scattered_lmasked_*`）。

## Problem Statement

MaxWell-CNN 的 FDTD dataset 对 incident angle 不变：改变 `incident_angle_deg` 几乎不改变导出的 steady-state complex field（0°->70° 场 rel_L2 仅 0.37%）。这使 parameter-held-out split 里的"≥60° 外推"成了假外推--目标场近似不变，只有 incident field prior 输入随角度变（OOD），模型是被 OOD 输入误导，而非面对真实的角度外推。根因是 Meep 源为均匀线源 + `k_point`，而 `k_point` 在四边 PML 全包时不能偏转均匀源。

同时，替代模型当前预测总场，但入射波已由解析公式已知（且已是输入通道）；数据集级通道标准化的尺度被入射波主导，散射扰动只占误差的一小部分、得到的优化压力被稀释，模型在难的部分上学习效率低。

## Solution

两件事：

1. **修数据生成**：给 Meep 源加横向相位坡度，让 incident angle 真正偏转平面波（倾斜平面波，option B），保留 0–70° 角度范围与 ≥60° test 切分；重生成 FDTD dataset；重生成前先做稳态收敛检查确认 simulation time 足够。
2. **改预测目标**：训练侧把预测目标从总场改为散射场（总场减解析入射场先验）；监督损失与通道标准化在散射场上算；评估指标（relative field error、Maxwell curl residual）在重构总场上算。HDF5 导出契约不变。

## User Stories

1. 作为替代模型研究者，我希望 incident angle 真正改变仿真出的 steady-state complex field，以便基于角度的 parameter-held-out split 衡量的是真实外推而非空转。
2. 作为替代模型研究者，我希望用角度生效后的场重生成 FDTD dataset，以便训练与评估跑在物理有效的数据上。
3. 作为替代模型研究者，我希望先验证稳态收敛（代表性 case 跑更久并对比），以便导出场不被瞬态污染，尤其在掠入射大角度上。
4. 作为替代模型研究者，我希望 incident field prior 与 FDTD 实际入射波一致，以便散射场拆分是精确的而非近似的。
5. 作为替代模型研究者，我希望替代模型预测散射场（总场减解析入射场），以便把学习容量集中到透镜造成的扰动上、不再重学已知的入射波。
6. 作为替代模型研究者，我希望监督损失与通道标准化在散射场上计算，以便扰动得到恰当的优化压力、不被入射波稀释。
7. 作为替代模型研究者，我希望评估指标（relative field error、masked physics residual）在重构总场上计算，以便结果与监督基线可比且物理上有意义。
8. 作为替代模型研究者，我希望 Maxwell curl residual 在重构总场上计算，以便物理标尺保持有效（散射场单独不满足齐次 Maxwell）。
9. 作为替代模型研究者，我希望 HDF5 导出契约不变（仍为总 steady-state complex field），以便既有数据消费方与 FDTD/训练分离（ADR-0005）不被破坏。
10. 作为替代模型研究者，我希望单样本 FDTD 路径仍是 Meep 构造语义的唯一拥有者，以便参数扫描仍建立在已验证的单样本路径上（ADR-0004）。
11. 作为替代模型研究者，我希望 checkpoint 选择仍用 validation relative field error，以便选择准则不变（ADR-0011）。
12. 作为替代模型研究者，我希望有一个真实 Meep 的角度方差冒烟测试，以便数据的角度正确性受到回归保护。
13. 作为替代模型研究者，我希望散射场重构可逆且与基线可比，以便能在同一数据与指标上 A/B 对照监督基线。
14. 作为替代模型研究者，我希望决策被记为 ADR 与术语表词条，以便后续贡献者理解源与目标为何改变。

## Implementation Decisions

- **入射角建模**：源用均匀振幅线源 + 相位坡度 amp_func（倾斜平面波），保留 `k_point` 仅作复值场模式。决策见 ADR-0014。
- **角度范围与切分不变**：0–70° 步长 5，test = incident_angle ≥ 60°（parameter-held-out）。
- **数据重生成**：删除旧 FDTD dataset 后重新生成（批量生成无 overwrite/resume）。
- **稳态收敛**：重生成前在一个代表性 case（如 λ=1.55、大角度）对比更长 simulation time 与当前值，确认无显著差异。
- **散射场目标**：网络输出散射场（6 实通道 = 导出总场 − incident field prior）；监督损失与 FieldChannelStandardizer 在散射场上拟合/计算；评估与物理残差在重构总场（散射 + incident field prior）上算。决策见 ADR-0015。
- **不改导出契约**：HDF5 仍导出总场（ADR-0003 不变）；散射场拆分是训练侧决策，遵守 ADR-0005（训练侧不 import Meep）。
- **构造语义归属**：相位坡度改动只在单样本 FDTD 构造路径，批量代码不改写仿真构造语义（ADR-0004）。
- **checkpoint 选择**：仍用 validation relative field error median（ADR-0011）。
- **术语表**：新增 CONTEXT.md 词条 `Scattered-field prediction target`。

## Testing Decisions

好测试只验证外部行为，不测实现细节。

- **修数据**：
  - 扩展现有"单样本 Meep 构造契约"测试（fake-meep，ADR-0004 边界测试），断言源带相位坡度 amp_func。
  - 新增真实 Meep 角度方差冒烟测试：跑 0° 与 60° 两个 case，断言导出场 rel_L2 超过阈值（证明场随角度变）。标 slow/可选（真实 Meep）。这是验证"角度真正生效"的唯一可靠 seam，现有 fake-meep 测试无法覆盖。
  - 现有"批量生成 CLI"与"单 case metadata"测试保持通过（生成管线与数据契约不破）。
- **改预测目标**：
  - 现有"incident field prior"测试：入射场先验正确（用于构造散射目标）。
  - 现有"评估"测试：散射场重构往返--pred_total = pred_sct + incident 与目标总场的 relative field error 与总场基线一致；标准化在散射场上拟合。
  - 现有"Maxwell curl residual"测试：残差在重构总场上算仍为有效物理标尺（真值重构总场残差约 0.08）。
- **测试先验**：tests/ 下已有单样本 Meep 构造契约、批量生成 CLI、incident field prior、评估、Maxwell curl residual、parameter-held-out split 等测试，沿用其风格。

## Out of Scope

- 复值 U-Net（P2）：仍是 6 实通道实值网络。
- ε-aware 架构内嵌物理 / 动态卷积（P3）。
- FNO 神经算子骨干（P4）。
- 角度主动采样 / 课程（P5）：角度采样策略不变（等距 0–70°）。
- 自适应物理损失加权（NTK/SA-PINN，P6）。
- 评估报告细化：per-angle-band 拆分、per-channel（Hx p90）报告（P7，本轮不做）。
- 不重新调整角度范围或 test split 阈值。

## Further Notes

- **关键更正**（见优化方向调研报告，2026-07-09）：先前调研称 arXiv:2411.18733 泛化到未见入射角，经一手来源核验后证伪--该论文泛化的是未见频率（主动学习），非入射角。故 ≥60° 角度外推在已调研文献中无直接先例；本 PRD 不以"换架构解决角度外推"为依据，散射场目标的收益靠实验验证。
- **物理标尺已修好**：真值 masked residual 约 0.08（非旧报告的 1.64；1.64 是重构前旧代码产物）。
- **大角度场减弱是物理正确**：60–70° 透镜区场因掠入射菲涅尔透射减弱，非 bug。
- **实施顺序**：稳态收敛检查 -> 重生成数据 -> 实现/评估散射场目标 -> 与监督基线 A/B。
