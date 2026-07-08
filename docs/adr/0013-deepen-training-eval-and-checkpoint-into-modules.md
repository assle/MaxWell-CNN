# 把训练评估与检查点路径从 train.py 深化出来

训练 CLI 的评估路径、checkpoint I/O 与物理损失上下文原先作为私有函数留在 `train.py` 中，物理上下文（`wavelength_um`、`resolution`、`lambda_*`、`physics_loss`、mask）要透传 4 个签名，checkpoint payload dict 在 save 与 load 两处分别重新定义类型。我们把它们拆成两个深模块——`Evaluator`（持有物理上下文一次，并拥有评估/损失接口）与 `checkpoint`（拥有 checkpoint payload schema，负责 save/load/重建）——让 `train.py` 退化为编排层。

## 备选方案

- 把评估、checkpoint I/O 与损失作为私有函数留在 `train.py`，物理上下文透传每个签名，payload 在 save 与 load 两处分别重新定义类型。
- 把它们深化成两个模块：`Evaluator`（物理上下文 + 评估/损失）与 `checkpoint`（payload schema），让 `train.py` 只做编排。

## 后果

在训练侧，`loss_components` 现在只通过 `Evaluator.compute_loss` 调用，损失上下文（`lambda_*`、`wavelength_um`、`resolution`、`physics_loss`）只在一处定义，而非四处。checkpoint 是自描述的：`load_model_from_checkpoint` 从 checkpoint 自带的 `model_config` 重建模型，不再接受外部 config。拦截损失计算的白盒测试须 patch `evaluation` 模块而非 `train`。这是一次内部重构：Training run 输出契约（ADR-0006）与 train/FDTD 边界（ADR-0005）保持不变。
