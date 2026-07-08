# 先评估 masked residual 再用它训练

第一个 masked physics residual 里程碑会先把 clean-interior residual 作为评估指标加入，再将其用作 `lambda_physics` 训练损失。这把两个否则会被混淆的关注点分开：full-domain residual 是否被 source 平面、监视区域边缘或材料界面的伪影主导，以及改变训练目标是否能改进替代模型。应先用 masked 指标比较既有的监督与 physics-informed checkpoint；只有该指标证明有用，才让它替换或增强训练侧物理损失。
