"""analysis/smem_handoff_gate.py（案例 20）：在手写的小 HLO 上，门禁能数出 S(4) 生产者、混合输出与读者距离。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "models" / "hunyuan4" / "analysis"))

import smem_handoff_gate as g  # noqa: E402

HLO_BAD = """HloModule m

%fused_computation.1 (p0: f32[2,8]) -> (f32[2], f32[2,8]) {
  %p0 = f32[2,8]{1,0} parameter(0)
  ROOT %t = (f32[2]{0:S(4)}, f32[2,8]{1,0}) tuple(%p0, %p0)
}

ENTRY %main (a: f32[2,8]) -> f32[2,8] {
  %a = f32[2,8]{1,0} parameter(0)
  %fusion.1 = (f32[2]{0:S(4)}, f32[2,8]{1,0}) fusion(%a), kind=kLoop, calls=%fused_computation.1
  %gte.0 = f32[2]{0:S(4)} get-tuple-element(%fusion.1), index=0
  %gte.1 = f32[2,8]{1,0} get-tuple-element(%fusion.1), index=1
  %fusion.2 = f32[2,8]{1,0} fusion(%gte.1, %gte.0), kind=kLoop, calls=%fused_computation.1
  ROOT %r = f32[2,8]{1,0} copy(%fusion.2)
}
"""

HLO_OK = HLO_BAD.replace("{0:S(4)}", "{0}")

BA = """allocation 0: size 64, color 4
 value: <1 fusion.1{0} @0> (size=8,offset=0)
 value: <2 all-gather.1.call-start{} @0> (size=8,offset=8)
allocation 1: size 128, color 0
 value: <3 fusion.1{1} @0> (size=64,offset=0)
"""


def test_counts_s4_producer_mixed_and_reader_distance():
    h = g.scan_hlo_text(HLO_BAD)
    assert len(h) == 1
    x = h[0]
    assert x["name"] == "fusion.1" and x["outputs"] == 2 and x["mixed"]
    assert x["reader"] == 1  # 第一个读 index=0 的是紧跟的 get-tuple-element


def test_clean_program_passes_hlo_count():
    assert g.scan_hlo_text(HLO_OK) == []


def test_ba_counts_fusion_values_in_smem_only():
    assert g.scan_ba_text(BA) == 1  # call-start 定义的控制字不计，颜色 0 不计


def test_check_on_files(tmp_path):
    bad = tmp_path / "module_0000.jit_train_step.after_optimizations.txt"
    bad.write_text(HLO_BAD)
    (tmp_path / "module_0000.jit_train_step.after_optimizations-buffer-assignment.txt").write_text(BA)
    ok, msg = g.check(str(tmp_path))
    assert not ok and msg.startswith("FAIL")
    good = tmp_path / "ok"
    good.mkdir()
    (good / "module_0000.jit_train_step.after_optimizations.txt").write_text(HLO_OK)
    ok, msg = g.check(str(good))
    assert ok and msg.startswith("PASS")
