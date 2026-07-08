# 把训练输出记录为唯一的 Training run

每次训练 CLI 调用都创建一个唯一、不覆盖的 Training run 目录，而不是写入可复用的 `checkpoint_dir` 与 `metrics_path` 输出槽位。一个 Training run 记录源配置与解析后配置、manifest 元数据、按 epoch 的 split 级指标、最终 summary、`best_validation.pt`、`final.pt` 与派生图，使结果在代码、数据集、模型与损失权重变化后仍可追溯。

## 备选方案

- 保留原有的固定 `checkpoint_dir` 与 `metrics_path` 输出。
- 每次训练调用写一个唯一的 Training run 目录。
- 默认保存逐样本指标。
- 默认只保存 split 级指标。

## 后果

训练配置指定 run root，而非显式的 checkpoint 与 metrics 文件；旧的输出字段不属于新契约。best checkpoint 按 validation `relative_field_error` 选取，而 test 指标仅用于 `best_validation.pt` 与 `final.pt` 的最终报告，不得驱动模型选择。默认保存 split 级指标；第一版不保存逐样本指标文件，以使 Training run 在大规模 FDTD 数据集下保持轻量。
