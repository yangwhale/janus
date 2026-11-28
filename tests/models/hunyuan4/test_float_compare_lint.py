"""analysis/float_compare_lint.py（案例 18）：浮点相等掩码两边来自同一个值的不同克隆时报 ERROR，同一份时不报。

用例照出事程序的结构写（删到最小）：路由 logits 由一颗多输出融合算出（矩阵乘 + 一个兄弟归约），
前向答案 max 从它读；反向的掩码融合读的是 XLA 重算出的单输出克隆 `.remat.1`，融合体不同。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "models" / "hunyuan4" / "analysis"))

import float_compare_lint as fcl  # noqa: E402

COMPS = """\
HloModule jit_train_step, is_scheduled=true

%region_add (a: f32[], b: f32[]) -> f32[] {
  %a = f32[] parameter(0)
  %b = f32[] parameter(1)
  ROOT %add.1 = f32[] add(%a, %b)
}

%region_max (c: f32[], d: f32[]) -> f32[] {
  %c = f32[] parameter(0)
  %d = f32[] parameter(1)
  ROOT %maximum.1 = f32[] maximum(%c, %d)
}

%fused_logits_mo (p0.1: f32[16,8], p1.1: f32[8,4]) -> (f32[16,4], f32[16]) {
  %p0.1 = f32[16,8]{1,0} parameter(0)
  %p1.1 = f32[8,4]{1,0} parameter(1)
  %dot.1 = f32[16,4]{1,0} dot(%p0.1, %p1.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %zero.1 = f32[] constant(0)
  %reduce.1 = f32[16]{0} reduce(%dot.1, %zero.1), dimensions={1}, to_apply=%region_add
  ROOT %tuple.1 = (f32[16,4]{1,0}, f32[16]{0}) tuple(%dot.1, %reduce.1)
}

%fused_logits_clone (p0.2: f32[16,8], p1.2: f32[8,4]) -> f32[16,4] {
  %p0.2 = f32[16,8]{1,0} parameter(0)
  %p1.2 = f32[8,4]{1,0} parameter(1)
  ROOT %dot.2 = f32[16,4]{1,0} dot(%p0.2, %p1.2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

%fused_logits_same_body (p0.4: f32[16,8], p1.4: f32[8,4]) -> (f32[16,4], f32[16]) {
  %p0.4 = f32[16,8]{1,0} parameter(0)
  %p1.4 = f32[8,4]{1,0} parameter(1)
  %dot.4 = f32[16,4]{1,0} dot(%p0.4, %p1.4), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %zero.4 = f32[] constant(0)
  %reduce.4 = f32[16]{0} reduce(%dot.4, %zero.4), dimensions={1}, to_apply=%region_add
  ROOT %tuple.4 = (f32[16,4]{1,0}, f32[16]{0}) tuple(%dot.4, %reduce.4)
}

%fused_max (p0.3: f32[16,4]) -> f32[16] {
  %p0.3 = f32[16,4]{1,0} parameter(0)
  %ninf.3 = f32[] constant(-inf)
  ROOT %reduce.3 = f32[16]{0} reduce(%p0.3, %ninf.3), dimensions={1}, to_apply=%region_max
}

%fused_bwd (s.5: f32[16,4], m.5: f32[16], g.5: f32[16]) -> f32[16,4] {
  %s.5 = f32[16,4]{1,0} parameter(0)
  %m.5 = f32[16]{0} parameter(1)
  %bm.5 = f32[16,4]{1,0} broadcast(%m.5), dimensions={0}
  %eq.5 = pred[16,4]{1,0} compare(%s.5, %bm.5), direction=EQ, metadata={op_name="jit(train_step)/transpose(jvp())/eq"}
  %g.5 = f32[16]{0} parameter(2)
  %bg.5 = f32[16,4]{1,0} broadcast(%g.5), dimensions={0}
  %zero.5 = f32[] constant(0)
  %bz.5 = f32[16,4]{1,0} broadcast(%zero.5), dimensions={}
  ROOT %select.5 = f32[16,4]{1,0} select(%eq.5, %bg.5, %bz.5)
}
"""


def _module(entry_body):
  return COMPS + "\nENTRY %main (x: f32[16,8], w: f32[8,4], g: f32[16]) -> f32[16,4] {\n" + entry_body + "}\n"


_HEAD = """\
  %x = f32[16,8]{1,0} parameter(0)
  %w = f32[8,4]{1,0} parameter(1)
  %g = f32[16]{0} parameter(2)
  %fusion.10 = (f32[16,4]{1,0}, f32[16]{0}) fusion(%x, %w), kind=kOutput, calls=%fused_logits_mo
  %fusion.11 = f32[16]{0} fusion(%fusion.10#0), kind=kLoop, calls=%fused_max
"""


def _lint(tmp_path, text):
  p = tmp_path / "m.after_optimizations.txt"
  p.write_text(text)
  return fcl.lint(str(p))


def test_mask_from_remat_clone_with_different_body_is_error(tmp_path):
  r = _lint(tmp_path, _module(_HEAD + """\
  %fusion.10.remat.1 = f32[16,4]{1,0} fusion(%x, %w), kind=kOutput, calls=%fused_logits_clone
  ROOT %fusion.12 = f32[16,4]{1,0} fusion(%fusion.10.remat.1, %fusion.11, %g), kind=kLoop, calls=%fused_bwd
"""))
  assert r["sites"] == 1
  (f,) = r["findings"]
  assert f["level"] == "ERROR" and f["base"] == "fusion.10" and f["site"] == "fusion.12"
  assert {f["lhs"]["instance"], f["rhs"]["instance"]} == {"fusion.10", "fusion.10.remat.1"}


def test_mask_and_answer_from_the_same_fusion_is_clean(tmp_path):
  r = _lint(tmp_path, _module(_HEAD + """\
  ROOT %fusion.12 = f32[16,4]{1,0} fusion(%fusion.10#0, %fusion.11, %g), kind=kLoop, calls=%fused_bwd
"""))
  assert r["sites"] == 1 and r["findings"] == []


def test_pure_recompute_with_identical_body_is_warn(tmp_path):
  r = _lint(tmp_path, _module(_HEAD + """\
  %fusion.10.remat = (f32[16,4]{1,0}, f32[16]{0}) fusion(%x, %w), kind=kOutput, calls=%fused_logits_same_body
  ROOT %fusion.12 = f32[16,4]{1,0} fusion(%fusion.10.remat#0, %fusion.11, %g), kind=kLoop, calls=%fused_bwd
"""))
  (f,) = r["findings"]
  assert f["level"] == "WARN"


def test_cli_exit_status(tmp_path):
  bad = tmp_path / "bad"
  bad.mkdir()
  (bad / "m.after_optimizations.txt").write_text(_module(_HEAD + """\
  %fusion.10.remat.1 = f32[16,4]{1,0} fusion(%x, %w), kind=kOutput, calls=%fused_logits_clone
  ROOT %fusion.12 = f32[16,4]{1,0} fusion(%fusion.10.remat.1, %fusion.11, %g), kind=kLoop, calls=%fused_bwd
"""))
  ok = tmp_path / "ok.after_optimizations.txt"
  ok.write_text(_module(_HEAD + """\
  ROOT %fusion.12 = f32[16,4]{1,0} fusion(%fusion.10#0, %fusion.11, %g), kind=kLoop, calls=%fused_bwd
"""))
  assert fcl.main([str(bad), "--quiet"]) == 1
  assert fcl.main([str(ok), "--quiet"]) == 0
