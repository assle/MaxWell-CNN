"""训练侧替代模型包。

与 FDTD 数据生成代码分离（ADR-0005）：本包不得 import Meep 后端；
两侧共享契约通过 HDF5 schema 传递。
"""
