# 角度修正、稳态收敛检查与散射场 β 标定（2026-07-09）

对应 issue #26 / PRD `docs/prd-2026-07-09-angle-data-and-scattered-field.md`、ADR-0014、ADR-0015。记录数据侧角度修正的实测验证、重生成前的稳态收敛检查，以及由此发现的散射场目标 β 标定必要性。所有 Meep 运行在 `maxwell-fdtd` conda env（Meep 1.33）。

## 1. 入射角相位坡度修正（ADR-0014）

给均匀振幅线源加横向相位坡度 `amp_func = exp(i k_y y)`（`k_y = k0 sin θ`、`k0 = 2π/λ`），保留 `k_point` 仅作复值场模式（四边 PML 全包时 k_point 不能偏转均匀源）。`configs/debug/fdtd_lens_small.yaml`（resolution 8、sim_time 40）实测：

| 对比 | 旧（无 amp_func） | 新（amp_func） |
|---|---|---|
| rel_L2(60°, 0°) | ~0.004（角度不变） | **1.44** |
| rel_L2(70°, 0°) | ~0.004 | 1.47 |

场范数 0°/60°/70° 相近（43.5/42.1/42.9），说明是真偏转而非幅度缩放。`Meep: using complex fields` 确认 k_point 启用复值场、复数 amp_func 完整生效。角度现在真正改变场，≥60° 切分成为真实外推。回归保护：`tests/test_meep_backend_semantics.py`（fake-meep 断言 amp_func）与 `tests/test_meep_angle_variance.py`（真实 Meep 角度方差冒烟，slow）。

## 2. 稳态收敛检查（PRD 实施顺序第 1 步）

代表 case λ=1.55、60°、resolution 20，对比 sim_time 200/400/800：

| sim_time 对比 | 原 rel_L2 | 去全局相位后残差 |
|---|---|---|
| 200 vs 400 | 0.202 | **0.0010**（60°）/ 0.0073（0°） |
| 400 vs 800 | 0.403 | <0.001 |

- 空间模式在 sim_time=200 已收敛：去掉最佳拟合全局相位后残差 <0.1%，且 0°/60° 全局相位旋转量完全相同（φ=-0.2027 rad）。故 **sim_time=200 足够**，rel_L2=0.20 的"漂移"不是瞬态污染。
- 漂移来源：复值场随提取时间做 `exp(-i ω t)` 全局相位旋转，速率随波长不同（λ=0.95 时 φ≈2.98 rad、λ=1.55 时 φ≈0.20 rad）。导出复场的绝对相位因此随 sim_time 改变。

## 3. 散射场目标须 β 标定（ADR-0015 实施更正）

无透镜纯空气仿真测得 FDTD 入射波与解析单位先验的复标量比 β：|β|≈0.45、相位 ~160°（即上述全局相位漂移 + 源-场幅度比）。带透镜 case 全场拟合 |β|≈0.19–0.26。

| 拆分方式 | \|散射场\|/|总场| | 背景（透镜左侧）残余/背景总场 |
|---|---|---|
| 朴素 β=1（PRD 字面） | **2.7** | ~2.9 |
| β 标定（`total − β·prior`） | 0.84 | 0.7–0.85 |

PRD 字面 `total − prior`（β=1）有害：散射场达总场 2.7 倍、被虚假入射残余主导。实施改为 `scattered = total − β·prior`，β 由全场三分量最小二乘 `total ≈ β·prior` 拟合（`src/maxwell_train/target.py`）。标定后降到 0.84 倍；残余含真实背散射与有限线源非平面波结构（大角度有限线源非纯平面波），散射场目标净收益由 A/B 实验验证。

## 4. 待执行（运行时任务，需重生成数据 + 训练）

- 删旧 `data/lens_sweep_v1.h5` 后重生成：`python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml --workers N`（sim_time=200 已够）。
- A/B：`configs/train_unet_heprior_lphys_0.yaml`（总场目标监督基线） vs `configs/train_unet_heprior_scattered_lphys_0.yaml`（散射场目标），同数据同指标（重构总场 relative_field_error）。
