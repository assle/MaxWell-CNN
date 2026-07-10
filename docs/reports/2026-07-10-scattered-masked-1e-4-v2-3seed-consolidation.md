# scattered + masked λ=1e-4 v2 3-seed 巩固报告（2026-07-10）

对应 issue #27 / ADR-0016，续 `docs/reports/2026-07-09-scattered-target-masked-physics-ab.md`（v1 单 seed A/B）。目的：在加密 incident-angle 的 v2 数据集上以 3 个 training seed 重跑 primary baseline（scattered 目标 + masked Maxwell curl、λ=1e-4），确认 A/B 测得的外推优势（v1 seed42 test median 0.376）跨 seed 稳健、并验证 40 epoch 收敛。训练在 `maxwell-train` env（torch 2.5.1，RTX 4090，CUDA）。

## 1. 实验设置

- **数据**：`data/lens_sweep_v2.h5`（1560 case = 20 孔径 × 3 波长 × 26 角度 × 1 介电常数）。相对 v1 唯一差异：`incident_angle_deg` 加密为 0–55° step 2.5°（23 个训练角）+ {60,65,70}°（3 个 test 角）。口径/波长/介电常数 sweep 与 v1 一致（aperture seed=42 复用）。
- **切分**：`parameter_held_out`，`test_incident_angle_min_deg=60.0`，`validation_fraction=0.1`，`split.seed=42`（跨 seed 固定）。train 1242 / validation 138 / test 180（test = 60°/65°/70° 外推，与 v1 逐 case 相同；55->60° 外推跨度保留）。
- **模型**：U-Net，in 10、out 6、base_channels 32、depth 4（与 A/B 一致）。
- **训练**：`configs/train_unet_heprior_scattered_lmasked_1e-4_v2.yaml`。batch 8，Adam lr 0.001（恒定，无 schedule），40 epoch（A/B 为 20）。`training.seed` = {42, 43, 44}（`--seed` 覆盖，`split.seed` 不变）；best checkpoint 按最低 validation `relative_field_error_median` 选取。
- **指标**：重构总场 `relative_field_error`（越小越好），报告 best-validation checkpoint 的 ≥60° test split 汇总。
- **run 目录**：`runs/20260710-113049_..._seed42_..._lphys1e-4_v2`、`...-122449_..._seed43_...`、`...-130041_..._seed44_...`。

## 2. 结果

| seed | best_ep | 验证 median | 测试 median(≥60°) | 测试 mean | 测试 p90 | 测试 max | 物理残差 |
|------|---------|-------------|-------------------|-----------|----------|----------|----------|
| 42   | 38      | 0.075       | 0.373             | 0.442     | 0.965    | 0.971    | 2.279    |
| 43   | 40      | 0.075       | 0.454             | 0.461     | 0.813    | 0.814    | 2.195    |
| 44   | 40      | 0.103       | 0.391             | 0.392     | 0.535    | 0.538    | 2.195    |
| **mean±std** | -  | -           | **0.406±0.043**   | **0.432±0.035** | **0.771±0.218** | **0.775±0.219** | -        |

对照 A/B（v1 seed42 scattered 1e-4，20ep）：best_ep 17、验证 median 0.164、测试 median **0.376**、mean **0.374**、p90 **0.553**。

## 3. 分析

1. **跨 seed test median 未优于 A/B 单 seed**：0.406±0.043 vs 0.376。seed42 单点 0.373 与 A/B 持平（锚定对照成立），但 seed43 升至 0.454、跨 seed 标准差 0.043（约 11% 相对波动）。A/B 单 seed 的 0.376 不能代表分布--更可能是偏优采样。
2. **尾部 p90 严重不稳定**：0.771±0.218，远差于 A/B 的 0.553。seed42/43 的 p90 达 0.81–0.97（个别大角度 case 近乎完全失效），仅 seed44（0.535）接近 A/B。外推稳健性的核心指标（尾部）不达标，且 seed 间极不稳定。
3. **收敛不足（40 epoch 不够）**：best_ep=[38, 40, 40]，2/3 seed 的 best checkpoint 卡在末轮 40（=final）。validation median 仍处低位（0.075–0.103），best 仍在末轮被选出，说明外推相关的优化未稳定收敛。issue #27 user story 13 的收敛判据（best epoch 落在内部、非末轮）未满足。
4. **加密角度改善了内插、未转化为外推**：验证 median 从 v1 的 0.164 降至 v2 的 0.075–0.103（更密训练角度显著改善 <60° 内插），但 ≥60° test 的 mean/p90 反而恶化（0.374->0.432、0.553->0.771）。更密的训练支撑让模型在已见角度上更好，却没把外推边界（55->60°）的泛化拉稳--典型内插收益未传递到外推，甚至因容量更集中于内插而加剧个别外推 case 失效。

## 4. 结论

**primary baseline 的外推优势未跨 seed 确认稳健**。A/B（issue #26）单 seed 的 0.376/0.553 在 3-seed 下退化为 0.406±0.043 / 0.771±0.218，且 2/3 seed 未收敛。issue #27 的成功标准（确认跨 seed 稳健 + 收敛判据）**未达成**。

ADR-0016 决定状态：**维持** scattered + masked λ=1e-4 为 primary baseline 指定（仍是 A/B 单 seed 全局最优配置，本次未出现更优替代；seed42 v2 单点 0.373 与 A/B 持平），但**稳健性未确认**，不标记为已确认。

## 5. 后续

- **加 epoch / 加 LR schedule**：40 epoch 不足（best 卡末轮）。试 80–120 epoch 或加 cosine decay，使外推稳定收敛后重跑 3-seed，重判收敛与稳健性。
- **调查 p90 尾部失效 case**：定位 seed42/43 的 p90≈0.8–0.97 来自哪些 test case（角度 60/65/70？特定口径/波长？），判断是标定 β 在大角度失效还是模型容量/正则问题。
- **重评估数据策略**：v2 加密角度未带来外推收益，需考虑是否在 55->60° 边界附近增密、或调整外推跨度设定（注意 issue #27 明确不缩外推跨度以保可比--故优先调训练侧 epoch/schedule 而非改切分）。
- 以上构成新 issue（非 #27 范围）；#27 作为"巩固验证"已得出结论（未稳健），其执行完成、但成功标准未达成。
