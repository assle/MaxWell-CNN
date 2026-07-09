# 物理标尺诊断 + 角度不变性发现

## 起因

为"修好物理标尺"（`masked_target_residual=1.64` 看似 ≠ 0）做零训练诊断。
结论颠覆了两个先前的判断，需更正。

## 更正 1：物理标尺没坏

用项目自身的 `masked_maxwell_curl_residual` + `build_clean_interior_mask`
（`source_exclusion_um=0.3`）在 `data/lens_sweep_v1.h5` 上复现：

| 量 | 报告值（run 20260707） | 当前代码复现 |
|---|---|---|
| `masked_target_residual`（test 均值） | 1.6431 | **0.0794** |
| 同上，λ=1.55 | — | 0.0217 |
| `full_domain_physics_residual` | 2.93 | 1.06（注：此项算在**预测**上，非真值） |

按区域 + 方程分解（λ=1.55，angle=0）：
- 空气内部（排源后）：`r_ez=0.009`，Helmholtz=0.09 —— 干净，满足 Maxwell。
- 透镜内部：`r_ez=0.056`，Helmholtz=0.0047 —— 干净。
- 源带（`|col−src|≤6 格`）：`r_ez≈15` —— 预期，源注入区本就不满足齐次 Maxwell。

即：**真值场在 clean interior 满足 Maxwell，残差 ~0.02–0.08；共置中心差分算子是好的。**
先前"Yee 共置破坏标尺（1.64≠0）"的判断**是错的**。

`source_exclusion` 扫描证实 1.64 的来源：
- `source_exclusion=0`（不排源）→ 1.08；排源但位置错（src_x=0）→ 1.14；正确排源 → 0.02。
- 1.64 ≈ "源没被有效排除"按测试集波长加权后的值。

**1.64 为何与当前代码不符**：run（2026-07-07 22:14）用的是重构前代码；
`physics.py`/`evaluation.py` 在 2026-07-08 19:59 重构（commit `4af1b1d`）。
当前代码复现为 0.079。`source_exclusion` 逻辑本身重构前后一致，差异在评估管线把
`source_position_x_um` 传给掩膜的 plumbing（重构后正确传 −4.5）。
→ **标尺实际上已被重构修好；报告里的 1.64 是旧值，需用当前代码重跑评估刷新。**

## 更正 2（决定性）：数据对入射角不变

固定 (λ, 口径)，比较 angle=0 与 angle=70 的导出场：

| λ | 口径 | rel_L2(0° vs 70°) |
|---|---|---|
| 0.95 | 3.93 | 3.75e-3 |
| 1.25 | 3.93 | 3.76e-3 |
| 1.55 | 3.93 | 3.77e-3 |

**入射角 0→70° 只改变场 0.37%（L2）**，跨所有波长/口径一致。即 `incident_angle_deg`
**没有真正改变 FDTD 仿真出的场**。

根因（`src/maxwell_fdtd/meep_backend.py`）：源是均匀振幅线源 + `k_point`，
但 `k_point` 只设 Bloch 周期边界，**不会让均匀线源偏转**。要斜入射，源需加相位坡度
`amp_func = exp(i·k_y·y)`（或用倾斜面源）。当前源始终正入射。

## 含义（颠覆性）

- "按 angle 留出的 test（≥60°）做外推"是**假外推**：目标场与 train 几乎相同（0.37% 差异）。
- test 误差高（baseline median 14%、p90 32%）不是因为目标难，而是**输入的入射场先验**
  （`incident_*` 通道，解析地随角度变）在 60–70° 是 OOD，模型被 OOD 输入误导，
  而目标其实近似不变。
- 物理损失/换架构**都无法解决**"场不随角度变"——因为根本没有角度物理可学。
- 先前所有"内插 9% vs 外推 14%"的对比，本质是"输入先验在分布内 vs 分布外"，不是目标泛化。

## 下一步（优先级重排）

1. **修数据生成**：给 Meep 源加 `amp_func` 相位坡度，让入射角真正偏转平面波；重生成数据。
2. 重生成后重跑评估，刷新 `masked_target_residual`（应 ~0.08）与各 split 误差。
3. 之后再谈散射场表述 / 神经算子 / 物理损失——在角度生效前这些都被混淆变量污染。

## 复现脚本

`/tmp/diag_residual.py`、`/tmp/diag_residual2.py`（区域+方程分解、source_exclusion 扫描、
角度不变性验证）。运行：`PYTHONPATH=src <maxwell-train python> <script>`。
