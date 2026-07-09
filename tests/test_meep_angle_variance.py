"""真实 Meep 角度方差冒烟测试（ADR-0014）。

fake-meep 构造契约测试能钉住"源带相位坡度 amp_func"，但只有真实 Meep 运行能
证明导出的 steady-state complex field 确实随入射角改变。这是守护角度修正的唯一
可靠 seam：没有它，旧的 0->70 度角度不变回归（场 rel_L2 约 0.4%）可能悄无声息地
回来。无 PyMeep 时跳过；标记 slow（用 ``-m "not slow"`` 取消选择）。
"""
from __future__ import annotations

import dataclasses
import importlib.util

import numpy as np
import pytest

from maxwell_fdtd.config import load_config
from maxwell_fdtd.meep_backend import run_and_extract_fields


pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("meep") is None, reason="PyMeep is not installed"
    ),
    pytest.mark.slow,
]


def _relative_field_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    diff = np.linalg.norm((candidate - reference).ravel())
    denom = np.linalg.norm(reference.ravel()) + 1e-12
    return float(diff / denom)


def _run_angle(angle_deg: float) -> np.ndarray:
    base = load_config("configs/debug/fdtd_lens_small.yaml")
    config = dataclasses.replace(
        base,
        source=dataclasses.replace(base.source, incident_angle_deg=float(angle_deg)),
    )
    _epsilon, fields = run_and_extract_fields(config)
    return fields


def test_exported_field_varies_with_incident_angle():
    """0° 与 60° 导出场必须有显著相对差异，证明入射角真正生效。

    旧的均匀源构造使场对角度不变（0->70° rel_L2 约 0.37%）。加相位坡度
    amp_func 后偏转应表现为远大于该不变性的相对变化（实测约 1.4）。阈值取 0.1，
    既远高于旧的 0.004 不变性、又远低于新的 ~1.4 偏转，留出安全裕度。
    """
    fields_0 = _run_angle(0.0)
    fields_60 = _run_angle(60.0)

    rel_l2 = _relative_field_l2(fields_60, fields_0)
    assert rel_l2 > 0.1, f"field barely varies with angle (rel_l2={rel_l2:.4f})"
