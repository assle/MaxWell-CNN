# 指定 scattered + masked physics（λ=1e-4）为 primary baseline

A/B 实验（issue #26 / `docs/reports/2026-07-09-scattered-target-masked-physics-ab.md`）在角度相位坡度修正后的 FDTD dataset 上测得：scattered 预测目标配合 masked Maxwell curl 物理损失（λ=1e-4）在 ≥60° 外推 test 上 `relative_field_error_median` = 0.376，优于总场监督基线（total、λ=0）的 0.418、也优于 scattered λ=0 的 0.514；1e-4 较 3e-4 尾部更稳（p90 0.553 vs 0.647）。散射场目标的净收益**条件性成立**——须配合物理约束，单独（λ=0）外推劣于总场。

决定：将 `train_unet_heprior_scattered_lmasked_1e-4.yaml`（scattered 目标、masked curl、λ=1e-4）定为后续实验的 **primary baseline**；`train_unet_heprior_lphys_0.yaml`（total、λ=0）降为 **supervised baseline**（历史对照，引用时带全名）。选 1e-4 而非 3e-4 因尾部更稳；基线须同时锁定预测目标与物理权重（目标 × 物理交互显著：物理救散射外推、对总场有害）。稳健性由后续 PRD（denser-angle 数据集 v2 + 3-seed 巩固）确认；本 ADR 先记录决定，确认后更新实施状态。关联 ADR-0015（散射场预测目标）。

## 实施状态（2026-07-10，issue #27 巩固）

代码与配置已完成；运行时确认待执行。

- **已完成（代码+配置+测试）**：加密 incident-angle 数据集 v2（`configs/lens_sweep_v2.yaml`，26 个角度：0–55° step 2.5° + {60,65,70}°，1560 例；口径/波长/介电常数 sweep 与 v1 一致，aperture seed=42 复用）；primary baseline v2 训练配置（`configs/train_unet_heprior_scattered_lmasked_1e-4_v2.yaml`，指向 v2、40 epoch，相对 v1 只动数据集版本与 epoch 数）；训练 CLI 新增 `--seed` 覆盖（仅覆盖 `training.seed`，`split.seed` 不变，使 3-seed 跑共享同一 train/val/test case 划分）。
- **回归测试**：`tests/test_batch_config.py`（v2 展开 1560 例、26 角度、test={60,65,70}、aperture 轴与 v1 一致、case 顺序、全部 case 校验通过）；`tests/test_splits.py`（加密网格仍按 `test_incident_angle_min_deg=60` 切分--test 恰为 {60,65,70}、train/validation 全部 <60° 的 23 角、55->60° 外推跨度保留、划分不相交且完整）；`tests/test_train_cli.py`（primary baseline v2 config 契约 + scattered×masked-curl λ=1e-4 的 1-epoch tiny run 产出指标 + `--seed` 覆盖语义）。
- **运行时待执行（接手 agent 执行项，非自动化测试）**：① 删旧/不存在时 `generate_batch` 重生成 `data/lens_sweep_v2.h5`（`sim_time=200` 已验证足够，`generate_batch` 无 overwrite/resume）：`python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v2.yaml --workers N`；② 3-seed 巩固训练（seed 42/43/44，split.seed 固定 42，40 epoch）：`python -m maxwell_train.train --config configs/train_unet_heprior_scattered_lmasked_1e-4_v2.yaml`（seed 42 锚定 A/B）及 `--seed 43`、`--seed 44`；③ 报告重构总场 test `relative_field_error_median` 的跨 seed mean±std，并检查 best epoch 落在内部（非末轮）以确认 40 epoch 足够收敛；④ 确认优势稳健后把本 ADR 的"确认"标记为完成。
