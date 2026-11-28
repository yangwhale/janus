"""analysis/scatter_race_stats.py（案例 19）：案例里引用的几个概率与门槛和脚本算出的一致。"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "models" / "hunyuan4" / "analysis"))

import scatter_race_stats as s  # noqa: E402


def test_rates_and_luck_probabilities_quoted_in_case19():
    r = s.compute()
    assert r["current"]["early"]["run_steps"] == 4418 and r["current"]["early"]["divergences"] == 3
    assert r["current"]["pooled"]["run_steps"] == 10011 and r["current"]["pooled"]["divergences"] == 4
    assert r["current"]["early"]["rate"] == pytest.approx(6.8e-4, rel=0.01)
    assert r["current"]["pooled"]["rate"] == pytest.approx(4.0e-4, rel=0.01)
    assert r["fixed"]["fence"]["p_zero_by_luck"]["pooled"] == pytest.approx(0.057, abs=0.005)
    assert r["fixed"]["fence"]["run_steps"] == 7148 and r["fixed"]["vec"]["run_steps"] == 8670
    assert r["fixed"]["fence"]["p_zero_by_luck"]["early"] == pytest.approx(0.008, abs=0.001)
    assert r["fixed"]["vec"]["p_zero_by_luck"]["early"] == pytest.approx(0.003, abs=0.001)
    assert r["fixed"]["vec"]["p_zero_by_luck"]["pooled"] == pytest.approx(0.031, abs=0.005)


def test_thresholds():
    t = s.compute()["thresholds"]
    assert 4200 <= t["steps_to_bound_7e-4"] <= 4400
    assert t["t1"]["p_detect_rate_1pct"] == pytest.approx(0.95, abs=0.005)
    assert t["t2"]["p_detect"]["early"] == pytest.approx(0.95, abs=0.01)
    assert t["t2"]["upper95_if_zero"] < 7e-4


def test_committed_result_matches():
    committed = json.loads((ROOT / "models" / "hunyuan4" / "results" / "case19-scatter-race-stats.json").read_text())
    assert committed == json.loads(json.dumps(s.compute(), ensure_ascii=False))
