# 把训练代码与 FDTD 生成分离

训练侧代码将位于与 FDTD 数据生成代码分离的 package/module 边界之后。FDTD 侧负责仿真配置、几何、Meep 执行与 HDF5 数据集生成；训练侧负责 HDF5 加载、输入通道构造、替代模型、监督损失、物理残差与评估。这沿用 FDTD 环境与训练环境既有的分离，使 PyTorch 训练流程不依赖 PyMeep backend。

## 备选方案

- 把 FDTD 生成与替代训练放在同一个 package。
- 把训练代码放在独立的 package/module 边界之后。

## 后果

训练测试与 CLI 不应 import Meep backend。两侧共享的契约应通过 HDF5 schema 与文档化的数据集元数据传递，而非直接耦合到仿真构造内部。
