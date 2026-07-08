# checkpoint 选择仍用 relative field error

masked-residual 训练里程碑仍按最低的 validation `relative_field_error_median` 选取 `best_validation.pt`。masked residual 可用于训练损失，且必须作为物理一致性指标报告，但它不会成为首个 checkpoint 选择指标，因为替代模型的首要任务仍是在导出场通道上做场预测。
