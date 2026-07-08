# 第一版 masked-residual 报告保持最小

第一次 masked-residual 消融只报告 `relative_field_error_median`、`relative_field_error_p90`、`full_domain_physics_residual`、`masked_pred_residual` 与 `masked_target_residual`。暂不引入派生的 masked-residual 比值或硬性 acceptance 阈值，因为下一个里程碑应先验证 clean-interior residual 是否有用，而不是把报告变成另一次指标设计练习。

## 备选方案

- 报告最小的一组场误差与残差指标。
- 把 `masked_pred_residual / masked_target_residual` 作为派生比值加入。
- 在第一个里程碑就定义硬性 masked-residual acceptance 阈值。

## 后果

第一版实现应让 summary 与图聚焦于直接测得的量。派生比值或硬性阈值需要等 masked target residual 分布被理解之后再做决策。
