# scattered + masked λ=1e-4 v2 100ep+cosine 3-seed 重跑报告（2026-07-10）

对应 issue #28 / ADR-0016，续 `docs/reports/2026-07-10-scattered-masked-1e-4-v2-3seed-consolidation.md`（#27、40ep 恒定 lr）与 `docs/reports/2026-07-10-p90-tail-diagnosis.md`（p90 归因）。目的：解除 #27 的恒定-lr 约束，加 epoch（40->100）+ cosine LR schedule，让外推稳定收敛；并结合 p90 诊断（70° 外推失效）重判 primary baseline 的跨 seed 稳健性。训练在 `maxwell-train` env（torch 2.5.1，RTX 4090，CUDA）。

## 1. 实验设置

- **数据/切分**：与 #27 完全一致--`data/lens_sweep_v2.h5`（1560 例），`parameter_held_out`、`test_incident_angle_min_deg=60`、`validation_fraction=0.1`、`split.seed=42`。train 1242 / validation 138 / test 180。
- **模型/目标/物理**：不变--U-Net（in 10/out 6/base 32/depth 4）、scattered 目标、masked Maxwell curl、λ=1e-4。
- **训练（#28 唯一变化）**：`configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched.yaml`。100 epoch（原 40）+ cosine annealing LR schedule（lr 0.001 -> min_lr 1e-5，T_max=epochs）。`training.seed`={42,43,44}（`--seed` 覆盖，`split.seed` 不变）。新增 `lr_schedule`/`lr_schedule_min_lr` 配置字段（默认 none = 恒定 lr，向后兼容）。
- **run 目录**：`runs/20260710-150215_..._seed42_..._100ep_coslrsched`、`...-155748_..._seed43_...`、`...-165138_..._seed44_...`。

## 2. 结果

| seed | best_ep | 验证 median | 测试 median(≥60°) | 测试 mean | 测试 p90 | 测试 max |
|------|---------|-------------|-------------------|-----------|----------|----------|
| 42   | 95      | 0.044       | 0.415             | 0.400     | 0.605    | 0.610    |
| 43   | 99      | 0.035       | 0.445             | 0.440     | 0.712    | 0.720    |
| 44   | 100     | 0.042       | 0.390             | 0.425     | 0.628    | 0.628    |
| **mean±std** | -  | -           | **0.417±0.028**   | **0.422±0.020** | **0.648±0.057** | **0.653±0.059** |

对照 #27（v2 40ep 恒定 lr）：median 0.406±0.043、mean 0.432±0.035、p90 0.771±0.218、max 0.775±0.219、best_ep=[38,40,40]。
对照 A/B（v1 seed42 20ep）：median 0.376、mean 0.374、p90 0.553、best_ep 17。

## 3. 分析

1. **尾部稳定化达成（#28 核心目标之一）**：p90 0.771±0.218 -> 0.648±0.057，均值降 0.12、**方差收窄约 4 倍**（±0.218 -> ±0.057）；max 从 0.97 降到 0.72，个别大角度 case 近失效问题基本解决。跨 seed 稳定性全面提升（median std 0.043->0.028、mean std 0.035->0.020）。cosine schedule + 更多 epoch 把 #27 的尾部不稳定实质压住。
2. **median 未改善、甚至略升、仍劣于 A/B**：0.406 -> 0.417（3 seed 全 >0.39，无一达 A/B 的 0.376）。seed42 从 #27 的 0.373 升到 0.415--更久训练反令该 seed 的外推 median 变差。验证 median 大降（0.075->0.044，内插更好）但外推 median 没改善，内插/外推鸿沟依旧，甚至更久训练让模型更偏内插。
3. **收敛仍未达标**：best_ep=[95,99,100]，seed44 卡末轮 100（=epochs）、seed42/43 为 95/99（接近末轮）。即使 cosine 把末段 lr 降到 ~1e-5，best 仍出现在末段，外推指标在末段仍漂移。#28 收敛判据（所有 seed best_ep < epochs）**未满足**。

## 4. 根因（结合 p90 诊断）

p90 诊断（`docs/reports/2026-07-10-p90-tail-diagnosis.md`）已证实：#27 两个 seed 的 top-10% 最差 case **全部为 70°**（跨 seed 一致），60° p90 稳定 0.32、65° 0.47–0.55、70° 0.81–0.97。本重跑把 70° 失效缓解（跨 seed p90 0.60–0.71），但 70° 仍是最差角度。

- 70° 是训练域 0–55° 的最远外推点（55->70° 跨 15°），失效集中在此，是**大角度外推极限**，非系统性模型容量/正则问题。
- median 不改善 + 收敛卡末轮 暗示**训练侧调参（epoch/schedule）已接近收益上限**：更多 epoch 让内插更好（val 降）但外推 median 不动、best 仍在末段漂移。
- A/B 的 0.376 经 v2 跨 seed 证实为单 seed 偏优采样；primary baseline 真实外推水平约 0.40–0.42。

## 5. 结论

**#28 部分成功、未达成功判据**。尾部稳定化目标达成（p90 方差收窄 4 倍、最差 case 不再近失效、跨 seed 稳定性全面提升），但收敛判据（best_ep<epochs）未满足、median 仍劣于 A/B 0.376（更久训练未改善）。训练侧（epoch/schedule）已到收益上限。

ADR-0016 决定状态：**维持** primary baseline 指定（仍是最优参数化、无更优替代），但**稳健性仍未确认**。

## 6. 后续

- **转数据/标定侧**：70° 大角度外推是瓶颈，训练侧已无计可施。考虑 70° β 标定修正（ADR-0015 可选第三步：无透镜参考仿真标定入射场，修 `meep_backend`/`target.py`）--#28 out-of-scope 明确属另一 issue。
- **或重新评估基准**：接受 primary baseline 真实外推水平约 0.40–0.42（而非 A/B 乐观的 0.376），更新 ADR-0016 基准数字与"稳健"的阈值定义。
- 以上构成新 issue（非 #28 范围）；#27、#28 作为"训练侧巩固验证"已得出结论（训练侧到顶、瓶颈在 70° 外推），其执行完成、但成功标准未达成，暂不关闭。
