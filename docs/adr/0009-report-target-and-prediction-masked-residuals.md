# 同时报告 target 与 prediction 的 masked residual

masked physics residual 报告将同时包含模型预测残差与 FDTD target 场残差，二者使用同一个 clean-interior 掩膜。target 场残差是当前有限差分残差实现的数值下限，因此预测残差应相对它来解读，而不是当作绝对零目标。
