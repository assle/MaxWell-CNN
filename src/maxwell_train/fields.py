"""场通道契约：导出场通道的固定顺序与数量（训练侧单一来源）。

整个训练侧通过本模块获取 6 个 field channel 的顺序与数量，避免在
standardization、metrics、dataset、config 等多个模块里重复声明同一组常量。

场通道顺序的权威来源仍是 HDF5 文件属性 ``field_component_order``（由
``maxwell_fdtd.hdf5`` 写入、``maxwell_train.dataset`` 读取）；本模块的常量
作为代码侧默认值与回退值。两侧通过该 HDF5 属性传递契约，不直接耦合（ADR-0005）。

本模块是零依赖的叶子模块（仅依赖标准库），不引入 YAML 或 PyTorch，因此
standardization / metrics 等模块引用它时不会被迫拉入配置加载或训练依赖。
不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

# field channel 顺序：与 FDTD 侧 maxwell_fdtd.hdf5.FIELD_COMPONENT_ORDER 一致。
# 顺序为 [hx_real, hx_imag, hy_real, hy_imag, ez_real, ez_imag]，对应 TMz 极化
# 导出的 Hx/Hy/Ez 复数稳态场的实部与虚部。
FIELD_COMPONENT_ORDER: tuple[str, ...] = (
    "hx_real",
    "hx_imag",
    "hy_real",
    "hy_imag",
    "ez_real",
    "ez_imag",
)

# field channel 数量，等于 len(FIELD_COMPONENT_ORDER)。
# 集中定义，避免魔法数 6 散落在 dataset / standardization / metrics / config 中。
NUM_FIELD_CHANNELS = len(FIELD_COMPONENT_ORDER)


# 散射场 Ez（2 通道）预测目标（issue #31）的通道顺序与数量。
EZ_FIELD_COMPONENT_ORDER: tuple[str, ...] = ("ez_real", "ez_imag")
NUM_EZ_CHANNELS = len(EZ_FIELD_COMPONENT_ORDER)
