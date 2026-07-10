# 训练实验配置保持自包含；阶段末归档非 baseline 配置
 
训练实验配置（`configs/train_unet_*.yaml`）保持每份自包含、可直接完整阅读；不为参数扫描引入 `extends:`/继承/重载机制。`load_train_config` 维持纯单文件解析。每个实验阶段结束时，按 ADR-0016 指定 baseline 配置，将其余扫描配置移入 `configs/archive/`。
 
## 背景
 
一次参数扫描（如对 `lambda_physics` 取 1e-5/1e-4/3e-4/1e-3）会产生多份近乎相同的配置：`inputs.channels`、`model`、`split`、`loss.masked_physics_residual` 等块在整族里逐字节相同，只有 `lambda_physics`/`epochs`/`dataset`/`lr_schedule` 等少数值不同。架构评审曾据此建议引入配置继承（base + override）以消除重复。
 
## 决定
 
拒绝配置继承。实验配置保持自包含。
 
## 备选方案
 
- 给 `load_train_config` 加 `extends:`/继承，把共享块收进一个 base 配置，每份只留 override。
- 用扫描生成器从一个参数化定义批量生成多份完整配置。
- 保持自包含；阶段末指定 baseline 并将其余归档（采纳）。
 
## 理由
 
实验配置是逐份读的历史记录：审查某次 Training run 时应在一个文件里看完其全部设定，而非去对 base + override 拼凑。继承会把完整画面推到 base 文件背后，降低单份配置的清晰度。重复是 clarity 优先于 DRY 的有意 trade-off：扫描族数量有限（十余份）、且在阶段末冻结。可复现性由每个 run 目录自带的 `config_source.yaml`/`config_resolved.yaml` 快照保证（ADR-0006），不依赖源码树里的配置文件继续可被执行。
 
## 后果
 
- `load_train_config` 不变；未来架构评审不应再把"配置重复"作为 friction 重新提议配置继承。
- 共享变更（如新增一个输入通道）需逐份编辑当前阶段的配置；该成本被接受。
- 阶段末须显式指定 baseline（ADR-0016）并将其余配置归档至 `configs/archive/`，避免 `configs/` 累积过期配置。
- 关联 ADR-0006（run 快照保证可复现）、ADR-0016（baseline 指定）。
