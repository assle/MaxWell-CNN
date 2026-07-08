"""fields 契约常量的直接单测（架构 #2：导出场通道顺序与数量的单一来源）。

fields.py 是零依赖叶子模块，集中定义 6 个 field channel 的固定顺序与数量，
供 standardization / metrics / dataset / config 复用，避免魔法数与重复声明。
"""
from __future__ import annotations

import ast
from pathlib import Path

from maxwell_train.fields import FIELD_COMPONENT_ORDER, NUM_FIELD_CHANNELS


def test_field_component_order_is_the_six_tmz_channels():
    # 与 FDTD 侧 maxwell_fdtd.hdf5 写入的 field_component_order 属性一致：
    # TMz 极化导出的 Hx/Hy/Ez 复数稳态场的实部与虚部，共 6 个通道。
    assert FIELD_COMPONENT_ORDER == (
        "hx_real",
        "hx_imag",
        "hy_real",
        "hy_imag",
        "ez_real",
        "ez_imag",
    )


def test_num_field_channels_matches_order_length():
    # 数量与顺序元组长度一致，且为导出场通道契约的 6。
    assert NUM_FIELD_CHANNELS == len(FIELD_COMPONENT_ORDER) == 6


def test_fields_module_is_a_zero_dependency_leaf():
    # fields.py 是零依赖叶子模块：不得 import YAML / PyTorch / NumPy / h5py / Meep，
    # 这样 standardization / metrics 等引用它时不会被迫拉入配置加载或训练依赖。
    import maxwell_train.fields as fields_module

    source = Path(fields_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    forbidden = ("yaml", "torch", "numpy", "h5py", "meep")
    leaks = [
        name
        for name in imported
        if name in forbidden or any(name.startswith(f"{f}.") for f in forbidden)
    ]
    assert not leaks, f"fields.py is not a zero-dependency leaf: imports {leaks}"
