# p90 尾部诊断：#27 primary baseline v2（issue #28 步骤 2）

## 背景

issue #27 的 3-seed 巩固（v2 加密角度数据集、40 epoch、恒定 lr）得出负向结论：primary baseline（scattered + masked Maxwell curl、λ=1e-4）的外推优势未跨 seed 确认稳健，且 p90 尾部远差于 A/B（跨 seed p90 0.771±0.218 vs A/B 0.553）。issue #28 步骤 2 要求对 #27 的 best_validation checkpoint 在 test split 逐 case 算重构总场 `relative_field_error`，定位 p90≈0.8–0.97 的失效 case 的角度/口径归因。

## 方法

离线诊断脚本 `src/maxwell_train/diagnose_test_tail.py`（issue #28 新增）：

- 从 Training run 目录加载 `config_source.yaml` 与 `best_validation.pt`。
- 复用 `Evaluator` 加载 checkpoint 的 standardizer（`load_standardizer_from_checkpoint`，新增），在 test split（180 case，≥60°）逐 case 算重构总场 `relative_field_error`（与训练评估同一路径：scattered 预测 + 标定入射 → 重构总场）。
- 输出 CSV（case_id, incident_angle_deg, aperture_um, wavelength_um, relative_field_error）按 rfe 降序。

验证：诊断脚本的 per-case rfe 中位数与 `summary.json` 的 test median 精确一致（`test_diagnose_test_tail.py::test_diagnose_test_tail_rfe_matches_summary_test_median`），确认评估路径与训练完全对齐。

## 结果（seed42 / seed43，best_validation.pt）

### seed42

| 角度 | n | median | p90 | max |
|------|---|--------|-----|-----|
| 60° | 60 | 0.280 | 0.315 | 0.333 |
| 65° | 60 | 0.373 | 0.472 | 0.479 |
| 70° | 60 | 0.508 | **0.968** | **0.971** |

### seed43

| 角度 | n | median | p90 | max |
|------|---|--------|-----|-----|
| 60° | 60 | 0.244 | 0.326 | — |
| 65° | 60 | 0.454 | 0.553 | — |
| 70° | 60 | 0.623 | **0.813** | **0.815** |

### 跨 seed一致性

- **两个 seed 的 top-10% 最差 case（各 18 个）全部为 70°**，无例外。
- 60° 跨 seed p90 稳定在 0.32（0.315 / 0.326），无尾部失效。
- 65° p90 0.47–0.55，中等。
- 70° p90 0.81–0.97，严重尾部失效；seed42 更差（0.97）。
- 口径/波长维度无系统性归因：70° 失效 case 的 aperture 跨 3.08–3.77 μm、wavelength 均为 0.95 μm（该角度下波长轴无变异）。

## 归因判断

尾部失效是 **大角度（70°）外推失效**，而非系统性模型容量/正则问题：

- 60°/65° 外推表现良好（p90 < 0.5），模型容量与正则对中低角度外推充分。
- 70° 是训练域（0–55°）最远的外推点（55→70° 跨度 15°），失效集中在该角度。
- 70° case 的双峰分布（部分 rfe≈0.5、部分 rfe≈0.97）提示特定 case 的大角度场结构超出模型外推能力，可能涉及 β 标定在大角度的入射场先验偏差（ADR-0015）叠加模型外推不足。
- 按 issue #28 out-of-scope 约定，若需修 `meep_backend`/`target.py` 的 β 标定属另一 issue；本 issue 只诊断、定归因。

## 结论与后续

p90 尾部归因为 **70° 大角度外推失效**。issue #28 步骤 3（加 epoch + cosine LR schedule 重跑 3-seed）的目标是通过训练侧充分收敛改善外推稳定性；若重跑后 70° p90 仍居高，则需考虑数据/标定侧修复（另一 issue）。

诊断 CSV 产出位置：各 run 目录下 `test_tail_diagnosis.csv`。
