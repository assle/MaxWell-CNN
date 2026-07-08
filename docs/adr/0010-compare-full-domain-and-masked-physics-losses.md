# 对比 full-domain 与 masked physics loss

下一个 physics-informed 训练里程碑将对比三族损失，而不是继续只在现有 full-domain residual 上调 `lambda_physics`：纯监督 `L_data`、full-domain physics-informed `L_data + lambda_full * L_full_domain_physics`、masked physics-informed `L_data + lambda_masked * L_masked_physics`。这样在合并 full-domain 与 masked residual 损失之前，先单独隔离出 clean-interior masking 是否能改善物理约束，使实验保持可解释。
