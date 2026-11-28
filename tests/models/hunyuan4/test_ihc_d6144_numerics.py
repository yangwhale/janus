"""iHC d=6144 重标定判据的纯逻辑测试（不要 jax / maxtext）：2026-11-24 三个种子的实测读数在新判据下过、在原阈值下不过，
kernel 比 XLA float32 路径差、或超过上限时判不过。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_P = Path(__file__).resolve().parents[3] / "models/hunyuan4/analysis/ihc_d6144_numerics.py"
_spec = importlib.util.spec_from_file_location("ihc_d6144_numerics", _P)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)

# (项, kernel, XLA float32)：种子 11 的实测读数（结果 JSON 同值）
SEED11 = [
    ("post", 4.69e-06, 9.57e-06),
    ("layer_input", 2.167, 3.893),
    ("dx", 1.866, 1117.9),
    ("dalpha", 3.70e-06, 5.44e-06),
    ("dscale", 1.56e-06, 2.98e-06),
    ("dbeta", 1.29e-06, 2.44e-06),
]


@pytest.mark.parametrize(("name", "kern", "xla"), SEED11)
def test_measured_readings_pass_recalibrated_gate(name, kern, xla):
    assert m.judge(name, kern, xla)[0]


def test_measured_readings_fail_legacy_d256_gate():
    failed = {n for n, k, x in SEED11 if not m.legacy(n, k, x)}
    assert failed == {"post", "layer_input", "dx"}


@pytest.mark.parametrize(
    ("name", "kern", "xla"),
    [
        ("post", 1.2e-05, 9.57e-06),  # 比 XLA float32 差
        ("post", 2.5e-05, 3.0e-05),  # 超过 1e-6 × 24
        ("layer_input", 4.0, 3.9),  # 比 XLA 差
        ("layer_input", 3.1, 5.0),  # 超过 3 ulp
        ("dx", 3.2, 1000.0),  # 超过 3 ulp，XLA 读数大也不放行
        ("dalpha", 2e-05, 3e-05),  # 单测原阈值 1e-5
    ],
)
def test_negative_controls_fail(name, kern, xla):
    assert not m.judge(name, kern, xla)[0]


def test_width_factor_is_reduction_length_ratio():
    assert m.WIDTH_FACTOR == 24 and m.POST_ABS == pytest.approx(2.4e-05)


def test_unknown_item_rejected():
    with pytest.raises(ValueError):
        m.judge("dfoo", 0.0, 0.0)
