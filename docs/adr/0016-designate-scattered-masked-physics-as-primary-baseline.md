# 指定 scattered + masked physics（λ=1e-4）为 primary baseline

A/B 实验（issue #26 / `docs/reports/2026-07-09-scattered-target-masked-physics-ab.md`）在角度相位坡度修正后的 FDTD dataset 上测得：scattered 预测目标配合 masked Maxwell curl 物理损失（λ=1e-4）在 ≥60° 外推 test 上 `relative_field_error_median` = 0.376，优于总场监督基线（total、λ=0）的 0.418、也优于 scattered λ=0 的 0.514；1e-4 较 3e-4 尾部更稳（p90 0.553 vs 0.647）。散射场目标的净收益**条件性成立**——须配合物理约束，单独（λ=0）外推劣于总场。

决定：将 `train_unet_heprior_scattered_lmasked_1e-4.yaml`（scattered 目标、masked curl、λ=1e-4）定为后续实验的 **primary baseline**；`train_unet_heprior_lphys_0.yaml`（total、λ=0）降为 **supervised baseline**（历史对照，引用时带全名）。选 1e-4 而非 3e-4 因尾部更稳；基线须同时锁定预测目标与物理权重（目标 × 物理交互显著：物理救散射外推、对总场有害）。稳健性由后续 PRD（denser-angle 数据集 v2 + 3-seed 巩固，issue #27）确认；3-seed 巩固已执行但**未确认稳健**（见下实施状态），维持指定、待后续（加 epoch / LR schedule）再确认。关联 ADR-0015（散射场预测目标）。

## 实施状态（2026-07-10，issue #27 巩固）

代码、配置、测试与 3-seed 运行时均已执行；结论为外推优势未跨 seed 确认稳健（见下）。

- **已完成（代码+配置+测试）**：加密 incident-angle 数据集 v2（`configs/lens_sweep_v2.yaml`，26 个角度：0–55° step 2.5° + {60,65,70}°，1560 例；口径/波长/介电常数 sweep 与 v1 一致，aperture seed=42 复用）；primary baseline v2 训练配置（`configs/train_unet_heprior_scattered_lmasked_1e-4_v2.yaml`，指向 v2、40 epoch，相对 v1 只动数据集版本与 epoch 数）；训练 CLI 新增 `--seed` 覆盖（仅覆盖 `training.seed`，`split.seed` 不变，使 3-seed 跑共享同一 train/val/test case 划分）。
- **回归测试**：`tests/test_batch_config.py`（v2 展开 1560 例、26 角度、test={60,65,70}、aperture 轴与 v1 一致、case 顺序、全部 case 校验通过）；`tests/test_splits.py`（加密网格仍按 `test_incident_angle_min_deg=60` 切分--test 恰为 {60,65,70}、train/validation 全部 <60° 的 23 角、55->60° 外推跨度保留、划分不相交且完整）；`tests/test_train_cli.py`（primary baseline v2 config 契约 + scattered×masked-curl λ=1e-4 的 1-epoch tiny run 产出指标 + `--seed` 覆盖语义）。
- **运行时已执行（2026-07-10，3-seed 巩固）**：v2 数据已重生成（`data/lens_sweep_v2.h5`，1560 例）；在 v2 上跑 seed 42/43/44（split.seed 固定 42，40 epoch，best_validation checkpoint）。重构总场 ≥60° test 结果（best_validation）：

  | seed | best_ep | val median | test median | test mean | test p90 |
  |------|---------|------------|-------------|-----------|----------|
  | 42   | 38      | 0.075      | 0.373       | 0.442     | 0.965    |
  | 43   | 40      | 0.075      | 0.454       | 0.461     | 0.813    |
  | 44   | 40      | 0.103      | 0.391       | 0.392     | 0.535    |
  | **3-seed mean±std** | — | — | **0.406±0.043** | **0.432±0.035** | **0.771±0.218** |

  对照 A/B（v1 seed42 scattered 1e-4，20ep）：test median 0.376、mean 0.374、p90 0.553、best_ep 17。详见 `docs/reports/2026-07-10-scattered-masked-1e-4-v2-3seed-consolidation.md`。
- **结论：外推优势未跨 seed 确认稳健**。① 跨 seed test median 0.406±0.043 略劣于 A/B 单 seed 0.376（seed42 单点 0.373 持平，但 seed43 0.454 恶化、跨 seed 方差大）；② 尾部 p90 0.771±0.218 远差于 A/B 0.553，seed42/43 的 p90 达 0.81–0.97（个别 case 近失效），外推稳健性核心不达标；③ 收敛不足：best_ep=[38,40,40]，2/3 seed 的 best 卡在末轮 40（issue #27 user story 13 收敛判据未满足），40 epoch 不够；④ v2 加密角度改善了内插（val median 0.164→0.075–0.103）但未带来 ≥60° 外推收益（test mean/p90 反而恶化）--内插改善未转化为外推。
- **决定状态：维持 primary baseline 指定**（仍是 A/B 单 seed 全局最优配置，无更优替代；seed42 v2 单点 0.373 与 A/B 持平），但**稳健性未确认**。后续须：加 epoch（如 80–120）或加 LR schedule（cosine decay）使外推稳定收敛；调查 p90 尾部失效 case（角度/口径归因）；达标后再确认。issue #27 成功标准（确认稳健 + 收敛）未达成，暂不关闭。
