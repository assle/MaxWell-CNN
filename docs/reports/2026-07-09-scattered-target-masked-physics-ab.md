# 散射场目标 × masked-physics A/B 实验（2026-07-09）

对应 issue #26 / PRD `docs/prd-2026-07-09-angle-data-and-scattered-field.md`、ADR-0014、ADR-0015，续 `docs/reports/2026-07-09-angle-fix-convergence-and-scattered-calibration.md`。在角度相位坡度修正后重生成的数据上，验证散射场预测目标（ADR-0015）相对总场目标的净收益，以及 masked Maxwell curl 物理损失与预测目标的交互。训练在 `maxwell-train` env（torch 2.5.1，RTX 4090）。

## 1. 实验设置

- **数据**：`data/lens_sweep_v1.h5`（2026-07-09 16:45 重生成，481M，post-amp_func）。900 case = 20 孔径 × 3 波长 × 15 角度(0–70°, step 5) × 1 介电常数。角度现真正偏转场（0° vs 60° rel_L2=1.44），≥60° 切分为真实外推。
- **切分**：`parameter_held_out`，`test_incident_angle_min_deg=60.0`，`validation_fraction=0.1`，seed 42。train 648 / validation 72 / test 180（test = 60°/65°/70° 外推）。
- **模型**：U-Net，in 10（epsilon + wavelength + sin/cos 入射角 + 入射 H/E 先验）、out 6、base_channels 32、depth 4。
- **训练**：batch 8，Adam lr 0.001，20 epoch，seed 42。best checkpoint 按最低 validation `relative_field_error_median` 选取。
- **A/B 矩阵**：预测目标 {total, scattered} × λ_phys {0, 1e-4, 3e-4, 1e-3} = 8 run。scattered 目标下网络预测散射场（`total − β·prior`，β 全场最小二乘标定），监督与标准化在散射场上，评估/物理残差在重构总场上算。λ>0 用 masked curl（clean-interior 掩膜）。
- **指标**：重构总场 `relative_field_error`（越小越好），报告 best-validation checkpoint 的 test split 汇总。

## 2. 结果

| 预测目标 | λ_phys | best_ep | 验证 median | 测试 median(≥60°) | 测试 mean | 测试 p90 | 物理残差 |
|---|---|---|---|---|---|---|---|
| total | 0 | 18 | 0.226 | **0.418** | 0.424 | 0.629 | 2.290 |
| total | 1e-4 | 19 | 0.198 | 0.491 | 0.464 | 0.670 | 2.493 |
| total | 3e-4 | 17 | 0.213 | 0.469 | 0.461 | 0.685 | 2.254 |
| total | 1e-3 | 20 | 0.233 | 0.475 | 0.493 | 0.740 | 2.084 |
| scattered | 0 | 18 | 0.165 | 0.514 | 0.484 | 0.675 | 2.348 |
| scattered | 1e-4 | 17 | 0.164 | **0.376** | 0.374 | 0.553 | 2.247 |
| scattered | 3e-4 | 20 | 0.177 | **0.372** | 0.399 | 0.647 | 2.392 |
| scattered | 1e-3 | 17 | 0.162 | 0.432 | 0.433 | 0.631 | 2.259 |

run 目录均在 `runs/20260709-*`（按 label 区分：`heprior_supervised_baseline_lphys0` / `heprior_scattered_supervised_lphys0` / `heprior_masked_physics_sweep_lphys{1e-4,3e-4,1e-3}` 及对应 `scattered_` 变体）。

## 3. 核心发现：目标 × 物理交互，散射目标需物理约束才成立

**排名随 λ 翻转**：

| λ_phys | total 测试 median | scattered 测试 median | 谁赢 |
|---|---|---|---|
| 0 | 0.418 | 0.514 | total |
| 1e-4 | 0.491 | 0.376 | scattered |
| 3e-4 | 0.469 | 0.372 | scattered |

- λ=0 时 scattered（0.514）输 total（0.418）：散射目标的大角度外推劣势确实存在，源于 β 标定后仍残留的有限线源非平面波结构（大角度更明显，见前序报告 §3）。
- λ=1e-4/3e-4 时 scattered（0.376/0.372）反超 total（0.491/0.469）：masked curl 物理约束把散射目标的外推拉回，排名翻转。

**物理对两目标作用相反**：

- scattered 呈 U 形：0.514(0) → 0.376(1e-4) → 0.372(3e-4) → 0.432(1e-3)。1e-3 反弹 = 过强约束损害透镜细节。最佳在 1e-4~3e-4。
- total 单调变差：0.418(0) → 0.491/0.469/0.475。总场目标加物理只损益为零或负，最佳即不加物理。

**物理残差低 ≠ 预测准**：total λ=1e-3 残差最低（2.084）但测试最差（0.475）；scattered 最优 run 残差并非最低。物理项是正则器而非目标，过强会把场往均匀 Maxwell 解拉、损害对透镜扰动的拟合。

## 4. 最优配置与稳健性

- **最优**：scattered + λ≈1e-4~3e-4，测试 median 0.372–0.376，为全部 8 run 最低；比 total λ=0 基线（0.418）好约 11%，比 scattered λ=0（0.514）好约 28%。
- **1e-4 vs 3e-4**：median 差 0.004（噪声级，并列）。但 1e-4 的 mean（0.374 vs 0.399）与 p90（0.553 vs 0.647）更优--3e-4 尾部有几个差 case。**单选定型建议 1e-4**（更稳）；3e-4 median 略优但尾部更差。
- 验证侧 scattered 在所有 λ 下均最优（0.162–0.177），total 一致更差（0.198–0.233）：散射目标在分布内（<60°）始终更好，物理仅决定其外推能否成立。

## 5. 限制

- **单 seed（42）**：1e-4 vs 3e-4、以及 scattered+phys vs total 的差距需多 seed 确认稳定性。
- **scattered 3e-4 与 total 1e-3 的 best_ep=20（末轮）**：可能未收敛，更多 epoch 或有提升；对最优配置可试 30–40 epoch。
- 物理残差/外推的因果仅为相关性：本实验证实 masked physics 对 scattered 外推有效，但未分离"约束非平面波残留"与"一般正则"两机制。

## 6. 结论与后续

- **ADR-0015 散射场方案得到验证**：scattered + masked physics 为当前最优参数化，测试外推 0.372–0.376，反超 total。散射目标的净收益**条件性成立**--需配合 λ≈1e-4~3e-4 物理约束；单独使用（λ=0）外推劣于总场。
- **第三步（无透镜参考仿真标定入射场）当前非必需**：masked physics 已足够补偿非平面波残留，性能达标。该方案仍可作为后续进一步压低残差的备选，但非当前瓶颈。
- **建议定型**：`configs/train_unet_heprior_scattered_lmasked_1e-4.yaml`（最稳）或 `3e-4`（median 最优）作为后续基线。
- **后续**：(1) 多 seed（+2）验证最优配置稳定性；(2) 对最优配置试更多 epoch；(3) 更新 ADR-0015「实施状态」与 `docs/project-map-cn.md` 实验组 C，并用 `gh issue comment 26` 同步 issue。
