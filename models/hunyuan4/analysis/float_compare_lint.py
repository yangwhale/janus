"""案例 18：在优化后的 HLO 里找「浮点相等掩码的两边来自同一个值的两份不同拷贝」。

JAX 对 max / reduce_max / maximum（以及 clip、`max(where(onehot))` 这类写法）求导时，用掩码
`operand == 前向答案` 决定梯度落在哪个位置。这只在 `==` 两边是逐位相同的同一次计算时才对。XLA 可能用一个
重算克隆（名字带 `.remat`、`.remat.N`、`.clone`）算其中一边；克隆的融合体和原融合不同（多输出融合的单输出拷贝
切块不同），两边末位可能不同，`==` 判假，那个位置的梯度被静默丢掉（案例 18）。

判据：对每个浮点 `compare`（默认只看 EQ / NE；`--all-directions` 连 LT / LE / GT / GE），两边各自在融合体内追到
用到的浮点参数，出融合后往上追 `--depth` 跳，记下经过的 fusion / dot / convolution / custom-call / reduce，
按「去掉 .remat / .clone 后缀的基名 + 读的那个输出的形状」归类。某个基名两边都碰到、但碰到的实例不相交，记一条：

  ERROR  被读的输出里有与次序有关的运算（归约 / 矩阵乘 / 卷积 / 不透明调用），且两实例的整个融合体不同
         （克隆切块不同，值不保证逐位相同）
  WARN   同上但融合体相同（纯重算）；或只有逐元素运算、但读的生产者不同（要往上游看）
  INFO   只有逐元素运算、经拷贝 / bitcast / 异步包装读的是同一个生产者（逐位相同；--verbose 才打印）

有 ERROR 退出码 1（`--strict` 时有 WARN 为 2）。用法：

  python float_compare_lint.py <*.after_optimizations.txt | 目录> [...] [--json 输出.jsonl] [--depth N]

目录：先找 `xla/*jit_train_step*after_optimizations.txt`（AOT 导出的布局），没有就递归找 `*after_optimizations.txt`。
janus 运行目录用 `<运行目录>/hlo/train_step.after_optimizations.txt`。

局限：只认名字带 `.remat` / `.clone` 的 XLA 克隆；JAX 层的重算（`jax.checkpoint` 存下答案、反向重算比较值）不带这种名字，
跨 while 循环边界也追不过去，这两种会漏。判据是结构推断：ERROR 表示「不保证逐位相同」，不是数值证明。
"""

import argparse
import collections
import glob
import json
import os
import re
import sys

_INST = re.compile(r"^\s*(ROOT\s+)?%([\w.\-]+)\s*=\s*(.*?)\s([\w\-]+)\((.*)$", re.S)
_COMP = re.compile(r"^(ENTRY\s+)?%([\w.\-]+)\s.*\{\s*$")
_NEWI = re.compile(r"^\s+(ROOT\s+)?%[\w.\-]+\s*=")
_REF = re.compile(r"%([\w.\-]+)(?:#(\d+))?")
_CLONE_SUFFIX = re.compile(r"(\.(remat|clone)\d*)(\.\d+)?$")
_FLOAT = re.compile(r"^\(?\s*(f64|f32|bf16|f16|f8\w*)\[")
_LINEAGE_OPS = ("fusion", "convolution", "dot", "custom-call", "reduce", "reduce-window")


def _split_operands(s):
  depth = 1
  for i, ch in enumerate(s):
    if ch in "([{":
      depth += 1
    elif ch in ")]}":
      depth -= 1
      if depth == 0:
        return s[:i], s[i + 1 :]
  return s, ""


class Inst:
  __slots__ = ("name", "shape", "op", "operands", "refs", "attrs", "calls", "root", "raw_operands")

  def __init__(self, name, shape, op, raw_operands, attrs, root):
    self.name, self.shape, self.op, self.attrs, self.root = name, shape, op, attrs, root
    self.raw_operands = raw_operands
    self.refs = [(r.group(1), int(r.group(2)) if r.group(2) else None) for r in _REF.finditer(raw_operands)]
    self.operands = [n for n, _ in self.refs]
    m = re.search(r"calls=%([\w.\-]+)", attrs)
    self.calls = m.group(1) if m else None

  def out_shape(self, idx=None):
    """Element type and dims of output `idx` (None: the whole, non-tuple result), layouts stripped."""
    flat = re.sub(r"\{[^{}]*\}", "", self.shape).strip()
    if not flat.startswith("("):
      return flat
    elems = re.findall(r"\w+\[[^\]]*\]", flat)
    return elems[idx] if idx is not None and idx < len(elems) else flat

  def is_float(self):
    return bool(_FLOAT.match(self.shape))

  def op_name(self):
    m = re.search(r'op_name="([^"]*)"', self.attrs)
    return m.group(1) if m else ""

  def direction(self):
    m = re.search(r"direction=(\w+)", self.attrs)
    return m.group(1) if m else ""

  def param_index(self):
    m = re.match(r"\s*(\d+)", self.raw_operands)
    return int(m.group(1)) if m else None


def parse(path):
  """computations: name -> {inst name -> Inst}; also the entry name and parameter numbers of fused bodies."""
  comps, cur, entry, buf = {}, None, None, None

  def flush():
    nonlocal buf
    if buf is not None and cur is not None:
      m = _INST.match(buf)
      if m:
        root, name, shape, op, rest = m.groups()
        ops, attrs = _split_operands(rest)
        comps[cur][name] = Inst(name, shape.strip(), op, ops, attrs, bool(root))
    buf = None

  with open(path, errors="replace", encoding="utf-8") as f:
    for line in f:
      if not line.startswith(" ") and _COMP.match(line):
        flush()
        m = _COMP.match(line)
        cur = m.group(2)
        comps[cur] = {}
        if m.group(1):
          entry = cur
        continue
      if line.rstrip() == "}":
        flush()
        cur = None
        continue
      if _NEWI.match(line):
        flush()
        buf = line.rstrip("\n")
        continue
      if buf is not None:
        buf += line.rstrip("\n")
  flush()
  return comps, entry


def base_name(name):
  prev = None
  while prev != name:
    prev, name = name, _CLONE_SUFFIX.sub("", name)
  return name


def _side_params(body, start):
  """Float parameters of a fused body that the value `start` depends on (only through float-valued instructions:
  a select's predicate or an integer index is not part of the compared value)."""
  out, seen, stack = set(), set(), [start]
  while stack:
    x = stack.pop()
    if x in seen or x not in body:
      continue
    seen.add(x)
    i = body[x]
    if not i.is_float():
      continue
    if i.op == "parameter":
      out.add(i.param_index())
      continue
    stack.extend(i.operands)
  return out


def _lineage(comps, comp, starts, depth):
  """(base name, output shape) -> {instance: hops} for the lineage instructions reachable from `starts` (operand
  references (name, tuple index)) within `depth` hops. Keyed by the output read, so a side that reads one output of
  a multi-output fusion and another value of its clone is told apart."""
  out = collections.defaultdict(dict)
  frontier, seen = [(n, i, 0) for n, i in starts], set()
  while frontier:
    x, idx, k = frontier.pop()
    if (x, idx) in seen or x not in comp or k > depth:
      continue
    seen.add((x, idx))
    i = comp[x]
    if i.op in _LINEAGE_OPS:
      key = (base_name(x), i.out_shape(idx))
      if x not in out[key] or out[key][x][0] > k:
        out[key][x] = (k, idx)
    if i.op in ("parameter", "constant", "iota"):
      continue
    frontier.extend((y, j, k + 1) for y, j in _used_refs(comps, i, idx))
  return out


def _used_refs(comps, inst, idx):
  """Operand references output `idx` of the instruction depends on (for a multi-output fusion, only the parameters
  of that output's expression; otherwise all operands)."""
  if inst.op != "fusion" or idx is None:
    return inst.refs
  insts = _closure(comps, inst, idx)
  if insts is None:
    return inst.refs
  params = {i.param_index() for i in insts if i.op == "parameter"}
  return [r for k, r in enumerate(inst.refs) if k in params]


_ORDER_DEPENDENT = ("reduce", "dot", "convolution", "reduce-window", "scatter", "select-and-scatter", "custom-call",
                    "all-reduce", "reduce-scatter", "all-reduce-start", "reduce-precision")


def _closure(comps, inst, idx):
  """Instructions of inst's called body that compute output `idx` (the whole body if it is not a tuple root)."""
  body = comps.get(inst.calls) if inst.calls else None
  if body is None:
    return None
  root = next((i for i in body.values() if i.root), None)
  if root is None:
    return list(body.values())
  start = root.operands[idx] if (root.op == "tuple" and idx is not None and idx < len(root.operands)) else root.name
  seen, stack = {}, [start]
  while stack:
    x = stack.pop()
    if x in seen or x not in body:
      continue
    seen[x] = body[x]
    stack.extend(body[x].operands)
  return list(seen.values())


def _order_dependent(comps, inst, idx=None, _depth=0):
  """Whether output `idx` of the instruction is computed with an op whose result can depend on how the instance is
  tiled or scheduled (reductions, contractions, opaque calls), looking inside fused / called bodies. Elementwise-only
  expressions give bitwise the same values from the same inputs in any instance."""
  if inst.op in _ORDER_DEPENDENT:
    return True
  insts = _closure(comps, inst, idx)
  if insts is None or _depth > 4:
    return False
  return any(_order_dependent(comps, i, None, _depth + 1) for i in insts)


def _body_key(comps, inst, idx=None):
  """The body (or the expression of output `idx`) without names, layouts and metadata (equal: a pure recomputation)."""
  insts = _closure(comps, inst, idx)
  if insts is None:
    return (inst.op, inst.attrs.split(", metadata=")[0])
  canon = [(i.op, re.sub(r"\{[^}]*\}", "", i.shape), i.attrs.split(", metadata=")[0].split(", backend_config=")[0])
           for i in insts if i.op != "tuple"]
  return (inst.op, tuple(sorted(canon)))


_TRANSPARENT = ("copy", "copy-start", "copy-done", "bitcast", "reshape", "transpose", "async-start", "async-update",
                "async-done", "tuple", "get-tuple-element", "optimization-barrier")


def _sources(comps, comp, inst, idx=None, limit=64):
  """The producers output `idx` of an instruction reads (only the operands its expression uses), looking through
  bit-exact data movement (copies, bitcasts, async wrappers)."""
  out, stack, seen = set(), list(_used_refs(comps, inst, idx if idx is not None else 0)), set()
  while stack and len(seen) < limit:
    x, idx = stack.pop()
    if (x, idx) in seen:
      continue
    seen.add((x, idx))
    i = comp.get(x)
    if i is None or i.op not in _TRANSPARENT:
      out.add((x, idx))
      continue
    stack.extend(i.refs)
  return out


def _classify(comps, comp, xa, ia, xb, ib):
  """ERROR: an order-dependent computation cloned with a different body; WARN: order-dependent with the same body, or
  elementwise but reading different producers; INFO: elementwise from the same producers (bitwise equal)."""
  if not (_order_dependent(comps, comp[xa], ia) or _order_dependent(comps, comp[xb], ib)):
    same = _sources(comps, comp, comp[xa], ia) == _sources(comps, comp, comp[xb], ib)
    return "INFO" if same else "WARN"
  # whole bodies: siblings in a multi-output fusion change how the shared loop nest is tiled (and so a reduction's or
  # contraction's order) even when the expression of the output read is the same
  return "WARN" if _body_key(comps, comp[xa]) == _body_key(comps, comp[xb]) else "ERROR"


def lint(path, depth=8, all_directions=False):
  comps, entry = parse(path)
  fused = {i.calls for c in comps.values() for i in c.values() if i.op == "fusion" and i.calls}
  sites = []  # (computation, instruction carrying the compare, compare inst, lhs starts, rhs starts)
  for cname, comp in comps.items():
    if cname in fused:
      continue
    for inst in comp.values():
      if inst.op == "fusion" and inst.calls in comps:
        body = comps[inst.calls]
        for ci in body.values():
          if ci.op != "compare" or len(ci.operands) != 2:
            continue
          a, b = (body.get(o) for o in ci.operands)
          if a is None or b is None or not (a.is_float() and b.is_float()):
            continue
          if not all_directions and ci.direction() not in ("EQ", "NE"):
            continue
          if ci.operands[0] == ci.operands[1]:
            continue  # x != x: a NaN test
          pa, pb = _side_params(body, ci.operands[0]), _side_params(body, ci.operands[1])
          la = [inst.refs[p] for p in pa if p is not None and p < len(inst.refs)]
          lb = [inst.refs[p] for p in pb if p is not None and p < len(inst.refs)]
          if la and lb:
            sites.append((cname, inst, ci, la, lb))
      elif inst.op == "compare" and len(inst.operands) == 2:
        a, b = (comp.get(o) for o in inst.operands)
        if a is None or b is None or not (a.is_float() and b.is_float()) or inst.operands[0] == inst.operands[1]:
          continue
        if all_directions or inst.direction() in ("EQ", "NE"):
          sites.append((cname, inst, inst, [inst.refs[0]], [inst.refs[1]]))
  findings = []
  for cname, carrier, ci, la, lb in sites:
    comp = comps[cname]
    ga, gb = _lineage(comps, comp, la, depth), _lineage(comps, comp, lb, depth)
    for b in sorted(set(ga) & set(gb)):
      ia, ib = ga[b], gb[b]
      if set(ia) & set(ib):
        continue  # both sides read (at least one) common instance
      xa = min(ia, key=lambda n: ia[n][0])
      xb = min(ib, key=lambda n: ib[n][0])
      findings.append(
          {
              "level": _classify(comps, comp, xa, ia[xa][1], xb, ib[xb][1]),
              "computation": "ENTRY" if cname == entry else cname,
              "site": carrier.name,
              "compare": ci.name,
              "direction": ci.direction(),
              "op_name": ci.op_name() or carrier.op_name(),
              "base": b[0],
              "value": b[1],
              "lhs": {"instance": xa, "hops": ia[xa][0], "output": ia[xa][1], "calls": comp[xa].calls},
              "rhs": {"instance": xb, "hops": ib[xb][0], "output": ib[xb][1], "calls": comp[xb].calls},
          }
      )
  # one finding per (site, compare): the most severe base, then the nearest (smallest hops on the farther side)
  rank = {"ERROR": 0, "WARN": 1, "INFO": 2}
  best = {}
  for f in findings:
    k = (f["computation"], f["site"], f["compare"])
    score = (rank[f["level"]], max(f["lhs"]["hops"], f["rhs"]["hops"]))
    if k not in best or score < best[k][0]:
      best[k] = (score, f)
  return {"module": path, "sites": len(sites), "findings": [f for _, f in sorted(best.values(), key=lambda t: t[0])]}


def _modules(arg):
  if os.path.isdir(arg):
    got = sorted(glob.glob(os.path.join(arg, "xla", "*jit_train_step*after_optimizations.txt")))
    got = got or sorted(glob.glob(os.path.join(arg, "**", "*after_optimizations.txt"), recursive=True))
    return [g for g in got if re.search(r"after_optimizations\.txt$", g)]
  return [arg]


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("paths", nargs="+")
  ap.add_argument("--depth", type=int, default=8, help="producer hops followed outside the fusion (default 8)")
  ap.add_argument("--all-directions", action="store_true", help="also LT / LE / GT / GE compares")
  ap.add_argument("--json", help="append one JSON line per module")
  ap.add_argument("--strict", action="store_true", help="exit 2 on WARN findings too")
  ap.add_argument("--quiet", action="store_true")
  ap.add_argument("--verbose", action="store_true", help="also print INFO findings")
  a = ap.parse_args(argv)
  worst = 0
  for p in a.paths:
    mods = _modules(p)
    if not mods:
      print(f"{p}: no after_optimizations module found", file=sys.stderr)
      worst = max(worst, 3)
      continue
    for m in mods:
      r = lint(m, a.depth, a.all_directions)
      n_err = sum(f["level"] == "ERROR" for f in r["findings"])
      n_warn = sum(f["level"] == "WARN" for f in r["findings"])
      n_info = sum(f["level"] == "INFO" for f in r["findings"])
      label = p if os.path.isdir(p) else m
      print(f"{'FAIL' if n_err else 'WARN' if n_warn else 'OK  '} {label}: {r['sites']} float EQ/NE mask sites, "
            f"{n_err} ERROR, {n_warn} WARN, {n_info} INFO (bit-exact clones)")
      if not a.quiet:
        for f in r["findings"]:
          if f["level"] == "INFO" and not a.verbose:
            continue
          print(f"  {f['level']} {f['computation']} {f['site']} ({f['compare']} {f['direction']}): base {f['base']}: "
                f"{f['lhs']['instance']} [{f['lhs']['hops']} hops, {f['lhs']['calls']}] vs "
                f"{f['rhs']['instance']} [{f['rhs']['hops']} hops, {f['rhs']['calls']}]\n      {f['op_name'][:160]}")
      if a.json:
        with open(a.json, "a", encoding="utf-8") as f:
          f.write(json.dumps({"label": label, **r}) + "\n")
      worst = max(worst, 1 if n_err else (2 if (n_warn and a.strict) else 0))
  return worst


if __name__ == "__main__":
  sys.exit(main())
