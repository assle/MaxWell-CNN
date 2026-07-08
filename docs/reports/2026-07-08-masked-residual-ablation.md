# Masked residual 消融实验结果归档

## 结论

#19 已完成 supervised baseline、full-domain curl 和 masked curl 的代表性对比。当前最佳综合折中是 `masked_curl 3e-4`。

原因是：

- `relative_field_error_median` 仍保持在有竞争力的范围内。
- `relative_field_error_p90` 最低，尾部样本表现最好。
- `masked_pred_residual` 最低，clean-interior 区域的预测场物理一致性最好。
- `lambda_physics=0` 只作为 supervised baseline / reference，不作为最终模型候选。

下一步不建议继续大范围扫 full-domain `lambda_physics`。更合适的方向是围绕 `masked_curl 3e-4` 做小范围复核，或者转向模型结构、输入先验质量和数据覆盖范围改进。

## 实验来源

本报告使用 #19 的代表性实验结果。所有表格指标均来自各 run 的：

```text
summary.best_validation.test
```

`best_validation.pt` 仍由 validation split 上最低的 `relative_field_error_median` 选择。test 指标只用于最终报告，不用于事后重新选择 checkpoint。

不要用 `summary.final.test` 替代表格来源；例如 supervised baseline 的 final epoch 和 best-validation checkpoint 指标不同。

## 配置和训练命令

如果需要复跑，使用以下配置和命令：

```bash
uv run python -m maxwell_train.train --config configs/train_unet_heprior_lphys_0_maskmetrics.yaml
uv run python -m maxwell_train.train --config configs/train_unet_heprior_lphys_1e-5_maskmetrics.yaml
uv run python -m maxwell_train.train --config configs/train_unet_heprior_lmasked_1e-4.yaml
uv run python -m maxwell_train.train --config configs/train_unet_heprior_lmasked_3e-4.yaml
uv run python -m maxwell_train.train --config configs/train_unet_heprior_lmasked_1e-3.yaml
```

本次归档使用的 run 目录：

| Run | Config | Run directory |
|---|---|---|
| supervised baseline | `configs/train_unet_heprior_lphys_0_maskmetrics.yaml` | `runs/20260707-221430_unet_lens_sweep_v1_seed42_lphys0_heprior_supervised_baseline_lphys0_maskmetrics` |
| full-domain curl 1e-5 | `configs/train_unet_heprior_lphys_1e-5_maskmetrics.yaml` | `runs/20260707-230415_unet_lens_sweep_v1_seed42_lphys1eneg05_heprior_physics_sweep_lphys1e-5_maskmetrics` |
| masked curl 1e-4 | `configs/train_unet_heprior_lmasked_1e-4.yaml` | `runs/20260630-131310_unet_lens_sweep_v1_seed42_lphys0p0001_heprior_masked_physics_sweep_lphys1e-4` |
| masked curl 3e-4 | `configs/train_unet_heprior_lmasked_3e-4.yaml` | `runs/20260630-125727_unet_lens_sweep_v1_seed42_lphys0p0003_heprior_masked_physics_sweep_lphys3e-4` |
| masked curl 1e-3 | `configs/train_unet_heprior_lmasked_1e-3.yaml` | `runs/20260630-133747_unet_lens_sweep_v1_seed42_lphys0p001_heprior_masked_physics_sweep_lphys1e-3` |

## 最小指标表

| Run | best val epoch | `relative_field_error_median` | `relative_field_error_p90` | `full_domain_physics_residual` | `masked_pred_residual` | `masked_target_residual` |
|---|---:|---:|---:|---:|---:|---:|
| supervised baseline | 16 | 0.1428 | 0.3175 | 2.9321 | 1.9024 | 1.6431 |
| full-domain curl 1e-5 | 20 | 0.1109 | 0.1660 | 2.9915 | 1.8470 | 1.6431 |
| masked curl 1e-4 | 20 | 0.1105 | 0.3794 | 3.0169 | 1.8659 | 1.6431 |
| masked curl 3e-4 | 20 | 0.1159 | 0.1391 | 2.9684 | 1.8254 | 1.6431 |
| masked curl 1e-3 | 19 | 0.1457 | 0.1973 | 3.0513 | 1.8283 | 1.6431 |

## 结果解释

`masked_curl 1e-4` 的 `relative_field_error_median` 最低，但 `relative_field_error_p90` 明显变差，说明只看典型样本会漏掉尾部样本风险。

`full-domain curl 1e-5` 的 field error 表现稳定，但 `masked_pred_residual` 不如 `masked_curl 3e-4`。这说明 full-domain physics loss 仍然可能受到 source、边界和材料界面区域的影响，clean-interior 约束更适合作为下一阶段的物理一致性方向。

`masked_curl 3e-4` 在 field error 和 physics consistency 之间最平衡：它的 median error 没有明显牺牲，同时 p90 error 和 masked prediction residual 都是本组代表性实验中最好的。因此它是当前推荐的 physics-informed 候选。

## 下一步

短期建议围绕 `masked_curl 3e-4` 做小范围复核，例如重复 seed 或检查邻近 `lambda_physics`。复核目标是确认当前结果不是单次 run 偶然现象。

中期建议优先考虑模型结构、输入先验质量和数据覆盖范围，而不是继续扩展指标体系。

暂不建议继续大范围 full-domain `lambda_physics` sweep，也不在当前报告中引入新的 ratio、硬阈值或复合评分。
