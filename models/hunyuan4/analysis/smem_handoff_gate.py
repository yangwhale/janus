"""离线门禁（混元 4 案例 20）：最终程序里「fusion 写进 SMEM、跨指令交给下一条」的值必须为 0。

TPU 最终 HLO 里，形状带 `S(4)` 的值放在 SMEM（标量存储）。fusion 把一个小标量写进 SMEM、下一条 fusion 用标量读取它，
这是一次「向量侧写 → 标量侧读」的跨指令交接。案例 20 查明：生产者 fusion 同时还有别的输出、几个输出的 DMA 共用一个
完成信号时，标量读可能越过第二次等待读到旧值。打开 `--xla_tpu_impure_disable_force_scalars_to_smem=true` 后这类
交接从构造上消失，本门禁核的就是它。

两种口径，都必须为 0：
  hlo：入口与各计算体里（不含 fusion 的融合体）输出形状带 S(4) 的 fusion 指令个数；
  ba ：缓冲分配里颜色 4（SMEM）分配下、由 fusion 定义的值个数（给了缓冲分配文件才算；
       SparseCore 集合通信的控制字由 call-start 定义，不计）。
另外列出「还有别的输出」的那几条，以及它们的第一个 S(4) 读者隔了几条指令（越近越危险）。

用法：
    python models/hunyuan4/analysis/smem_handoff_gate.py <dump 目录或 *.after_optimizations.txt> [...]
退出码 0 = 全部通过。
"""

from __future__ import annotations

import glob
import os
import re
import sys

INSTR = re.compile(r"\s*(?:ROOT )?%([\w.\-]+) = (\(.*?\)|\S+) ([\w\-]+)\(")
HEAD = re.compile(r"(?:ENTRY )?%([\w.\-]+) ")
ELEM = re.compile(r"[a-z0-9]+\[[^\]]*\](?:\{[^}]*\})?")


def hlo_file(p: str) -> str | None:
    if os.path.isdir(p):
        c = sorted(glob.glob(os.path.join(p, "module_*train_step*.after_optimizations.txt")))
        c = c or sorted(glob.glob(os.path.join(p, "module_*.after_optimizations.txt")))
        return c[0] if c else None
    return p


def elements(ty: str) -> list[str]:
    return ELEM.findall(ty) if ty.startswith("(") else [ty]


def scan_hlo_text(text: str) -> list[dict]:
    """返回每条输出带 S(4) 的 fusion：所在计算、名字、输出个数、是否混合输出、到第一个 S(4) 读者的指令数。"""
    comps: list[tuple[str, list]] = []
    cur = None
    for line in text.splitlines():
        if line.startswith(("%", "ENTRY")):
            m = HEAD.match(line)
            cur = (m.group(1) if m else "?", [])
            comps.append(cur)
            continue
        if line.strip() == "}":
            cur = None
            continue
        if cur is None:
            continue
        m = INSTR.match(line)
        if m:
            cur[1].append((m.group(1), m.group(2), m.group(3), line))
    out = []
    for cname, ins in comps:
        if cname.startswith(("fused_computation", "fused_")):
            continue
        for i, (name, ty, op, _) in enumerate(ins):
            if op != "fusion":
                continue
            els = elements(ty)
            s4 = [k for k, e in enumerate(els) if "S(4)" in e]
            if not s4:
                continue
            if ty.startswith("("):
                refs = [re.compile(rf"get-tuple-element\(%{re.escape(name)}\), index={k}\b") for k in s4]
                refs += [re.compile(rf"%{re.escape(name)}#{k}\b") for k in s4]
            else:
                refs = [re.compile(rf"%{re.escape(name)}[,)\s]")]
            dist = next((j - i for j in range(i + 1, len(ins)) if any(r.search(ins[j][3]) for r in refs)), None)
            out.append(
                {"computation": cname, "name": name, "outputs": len(els), "mixed": len(els) > len(s4), "reader": dist}
            )
    return out


def scan_ba_text(text: str) -> int:
    n, in_smem = 0, False
    for line in text.splitlines():
        if line.startswith("allocation "):
            in_smem = bool(re.search(r"color 4\b", line))
            continue
        if in_smem and line.startswith(" value:"):
            m = re.match(r" value: <\d+ ([\w.\-]+)", line)
            if m and "fusion" in m.group(1) and "call-" not in m.group(1):
                n += 1
    return n


def check(path: str) -> tuple[bool, str]:
    f = hlo_file(path)
    if not f or not os.path.exists(f):
        return False, f"{path}: 找不到 after_optimizations HLO"
    h = scan_hlo_text(open(f, encoding="utf-8", errors="replace").read())
    ba_path = f[:-4] + "-buffer-assignment.txt"
    b = scan_ba_text(open(ba_path, encoding="utf-8", errors="replace").read()) if os.path.exists(ba_path) else None
    ok = not h and not b
    mixed = [x for x in h if x["mixed"]]
    lines = [
        f"{'PASS' if ok else 'FAIL'} {path}: fusion 的 S(4) 输出 {len(h)} 条（其中还有别的输出 {len(mixed)} 条）；"
        f"缓冲分配里由 fusion 定义的 SMEM 值 {b if b is not None else '未给'}"
    ]
    lines += [
        f"   {x['computation']}: {x['name']} 输出 {x['outputs']} 个，第一个 S(4) 读者 +{x['reader']}" for x in mixed
    ]
    return ok, "\n".join(lines)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    bad = False
    for p in argv:
        ok, msg = check(p)
        print(msg)
        bad |= not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
