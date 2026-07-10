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

## issue #28 进展（2026-07-10，训练侧加 epoch + LR schedule + p90 诊断）

issue #28 解除 #27 的恒定-lr 约束，从训练侧让外推稳定收敛、并定位尾部失效归因。代码、配置、测试、p90 诊断与 3-seed 重跑均已完成；结论为**部分成功、未达成功判据**（见下）。

- **代码（已完成）**：`TrainingConfig` 增可选 `lr_schedule`（none|cosine）+ `lr_schedule_min_lr`，默认 none = 恒定 lr（向后兼容，A/B 复现不变）；`train.py` 配置 cosine 时构造 `CosineAnnealingLR`（T_max=epochs、eta_min=min_lr），每 epoch 末 step()，指标行记录 per-epoch `learning_rate`，summary 记录 `lr_schedule`/`final_learning_rate`。新增 `load_standardizer_from_checkpoint` 与离线诊断脚本 `diagnose_test_tail.py`。
- **配置（已完成）**：`configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched.yaml`（v2 + 100 epoch + cosine lr 0.001→1e-5，相对 v2 只动 epoch + schedule + run_label；数据/切分/目标/物理不变）。
- **测试（已完成）**：config 解析/向后兼容/校验、scheduler 生效（lr 下降 vs 恒定）、summary 字段、诊断脚本 per-case rfe CSV + rfe 中位数与 summary test median 一致性（244 项训练侧测试通过）。
- **p90 尾部诊断（已完成，seed42/43）**：详见 `docs/reports/2026-07-10-p90-tail-diagnosis.md`。结论：两个 seed 的 top-10% 最差 case **全部为 70°**（无例外）；60° p90 稳定 0.32（无失效）、65° p90 0.47–0.55、70° p90 0.81–0.97（严重尾部失效）。归因为 **70° 大角度外推失效**，非系统性模型容量/正则问题；口径/波长无系统性归因。若 100ep+cosine 重跑后 70° p90 仍居高，需考虑数据/β 标定侧修复（另一 issue）。
- **3-seed 重跑（已完成，2026-07-10）**：用新配置在 v2 上跑 seed 42/43/44（100 epoch + cosine lr 0.001->1e-5）。重构总场 ≥60° test 结果（best_validation）：

  | seed | best_ep | val median | test median | test mean | test p90 | test max |
  |------|---------|------------|-------------|-----------|----------|----------|
  | 42   | 95      | 0.044      | 0.415       | 0.400     | 0.605    | 0.610    |
  | 43   | 99      | 0.035      | 0.445       | 0.440     | 0.712    | 0.720    |
  | 44   | 100     | 0.042      | 0.390       | 0.425     | 0.628    | 0.628    |
  | **3-seed mean±std** | - | - | **0.417±0.028** | **0.422±0.020** | **0.648±0.057** | **0.653±0.059** |

  对照 #27（v2 40ep 恒定 lr）：median 0.406±0.043、p90 0.771±0.218、best_ep=[38,40,40]。对照 A/B（v1 seed42 20ep）：median 0.376、p90 0.553、best_ep 17。
- **结论：部分成功、未达 #28 成功判据**。① **尾部稳定化达成**：p90 0.771±0.218 -> 0.648±0.057（均值降 0.12、方差收窄约 4 倍），max 从 0.97 降到 0.72（个别 case 近失效基本解决），跨 seed 稳定性全面提升（median std 0.043->0.028）；② **median 未改善、仍劣于 A/B**：0.406->0.417（3 seed 全 >0.39，无一达 0.376），seed42 从 #27 的 0.373 升到 0.415（更久训练反令该 seed 外推 median 变差），val median 大降（0.075->0.044）但外推未转化--内插/外推鸿沟依旧；③ **收敛仍未达标**：best_ep=[95,99,100]，seed44 卡末轮 100、seed42/43 接近末轮，即使末段 lr->1e-5 best 仍出现在末段（#28 收敛判据"所有 seed best_ep<epochs"未满足）。
- **根因（结合 p90 诊断）**：尾部失效是 **70° 大角度外推极限**（诊断证实 top-10% 最差 case 跨 seed 全为 70°，60°/65° 良好）。加 epoch+cosine 缓解了 70° 失效（p90 降），但未解决根本：70° 是训练域 0–55° 的最远外推点（55->70° 跨 15°）。median 不改善 + 收敛卡末轮 暗示**训练侧调参（epoch/schedule）已接近收益上限**；进一步改善需数据/标定侧（70° β 标定修正，ADR-0015 可选第三步）或模型侧（容量/正则），而非更多 epoch。A/B 的 0.376 经 v2 跨 seed 证实为单 seed 偏优采样，primary baseline 真实外推水平约 0.40–0.42。
- **决定状态：维持 primary baseline 指定**（仍是最优参数化、无更优替代），但**稳健性仍未确认**。训练侧（#28）已到收益上限；后续转数据/标定侧（70° 外推/β 标定，另一 issue）。#27、#28 成功标准均未达成，暂不关闭；待数据/标定侧修复后重判。
 
## 决议更新（2026-07-10，关闭 #27/#28 + 指定 canonical baseline + 配置归档）
 
#27、#28 以"调查完成、结论已得"结案，非"达成成功判据"。两者成功标准（跨 seed 稳健 + 收敛）均未达成，但调查已交付明确结论，继续等待训练侧成功不产生新信息：
 
- **#27**（denser-angle v2 + 3-seed，40ep 恒定 lr）：揭穿 A/B 单 seed 0.376 为偏优采样；真值外推水平约 0.40–0.42（test median 0.406±0.043、p90 0.771±0.218）。加密角度改善内插（val median 0.164->0.075–0.103）但未转化为 ≥60° 外推；best_ep=[38,40,40] 收敛不足。
- **#28**（100ep + cosine lr + p90 诊断）：尾部稳定化达成（p90 0.771±0.218 -> 0.648±0.057，max 0.97->0.653，方差收窄约 4 倍），但 median 未改善（0.417±0.028，仍劣于 A/B 0.376）、收敛仍卡末轮（best_ep=[95,99,100]）。p90 诊断定位失效为 70° 大角度外推极限（top-10% 最差 case 跨 seed 全为 70°）。
- **根因结论**：训练侧调参（epoch/schedule）已到收益上限；瓶颈是 70° 外推（训练域 0–55° 的最远点，55->70° 跨 15°）。进一步改善需数据/标定侧（70° β 标定，ADR-0015 可选第三步）或模型侧（容量/正则），而非更多 epoch。
 
**指定 canonical baseline 实例**：`configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched.yaml`（#28 配置：v2 + 100ep + cosine lr）。选它而非 #27 的 40ep 配置，因尾部最稳（p90 0.648±0.057、max 0.653 无近失效）且跨 seed 最可复现（median std 0.028 vs 0.043）；median 0.417 比 #27 的 0.406 高 0.011 但在两者 1 个标准差内，不显著。该 baseline 的**诚实外推水平**为 ~0.42 median / ~0.65 p90，非 A/B 的 0.376/0.553（后者为单 seed 偏优，3-seed 已证不可复现）；baseline 须可复现，故不押 lucky seed。维持本 ADR 既有的参数化指定（scattered + masked curl + λ=1e-4）。
 
**配置归档**：本阶段结束，按"阶段末指定 baseline、归档其余"（ADR-0017）将 12 份非 baseline 训练配置 `git mv` 至 `configs/archive/`；`configs/` 仅留 baseline 与 FDTD 生成/调试配置。测试与文档引用已同步至 `configs/archive/`；每个 run 目录自带的 `config_source.yaml` 快照（ADR-0006）保证历史可复现性不受影响。
 
**后续**：#27/#28 关闭；下一杠杆转数据/标定侧（70° β 标定修正）或模型侧（容量/正则），另开 issue。
