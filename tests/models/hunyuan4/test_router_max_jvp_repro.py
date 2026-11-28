"""analysis/router_max_jvp_repro.py（案例 18）：CPU 复现四段的断言都成立。没装 jax 时跳过。"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("jax")

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "models" / "hunyuan4" / "analysis"))

import router_max_jvp_repro as r  # noqa: E402


def test_max_grad_follows_float_equality():
  out = r.part1_semantics()
  assert out["bwd_jaxpr_max_where"]["float_eq_or_ne"] >= 1
  assert out["bwd_jaxpr_dense_vjp"]["float_eq_or_ne"] == 0


def test_one_ulp_clone_drops_exactly_the_perturbed_slots_and_dense_vjp_does_not():
  out, ctx = r.part2_drop(tokens=512, experts=64, k=4, frac=0.05)
  assert out["count_original_mask_clone"]["perturbed_slots_grad_zero"] == out["slots_perturbed"] > 0
  assert all(r.part3_dense(ctx).values())
