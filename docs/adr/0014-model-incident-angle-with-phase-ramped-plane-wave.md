# 用相位坡度平面波建模入射角

第一版的入射角通过给 Meep 源加横向相位坡度 `exp(i·k_y·y)`（`k_y = k0·sin(θ)`）实现倾斜平面波，而不是依赖 `k_point`。`k_point` 在四边 PML 全包时只启用复值场模式，不能让均匀线源偏转；相位坡度才是真正让入射角改变场的方法。

## 背景

诊断（`docs/reports/2026-07-09-residual-ruler-and-angle-invariance.md`）发现数据对入射角不变：0°→70° 场 rel_L2 仅 0.37%。根因是源为均匀振幅线源 + `k_point`，而 `k_point` 只设 Bloch 周期边界，四边都是 PML 时无可周期化的边界，不能偏转均匀源。结果 `incident_angle_deg` 没有真正改变仿真场，"≥60° 外推"成了假外推。

## 决策

源保持均匀振幅线源（填满非 PML 域高），加 `amp_func = exp(i·k_y·y)` 相位坡度，得到倾斜平面波。保留 `k_point` 仅作复值场模式。角度范围 0–70° 步长 5、test ≥60° 的切分不变（`configs/lens_sweep_v1.yaml`、`parameter_held_out` split）。

## 备选方案

- (A) 高斯光束 + 相位坡度：大角度时光束中心偏出域顶 PML、照不到透镜（60° 透镜区场强仅 0° 的约 1/6）。
- (C) 高斯光束 + 源贴近透镜：可行角度提到约 50–60°，但源几乎贴透镜、物理上怪异。

选平面波因透镜本就为平行（准直）光设计，全角度都能照亮透镜；大角度透镜区场减弱是掠入射菲涅尔透射的物理正确表现，而非几何漏照。

## 后果

需重生成 `data/lens_sweep_v1.h5`（`generate_batch` 无 `--overwrite`，需先删旧文件）。重生成后训练侧的 `incident_field_prior`（解析入射场先验）才与 FDTD 实际入射场一致。
