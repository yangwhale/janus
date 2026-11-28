"""案例 19：DSA SparseCore 散射 add-DMA 时序竞争的长跑统计。

输入是案例 19 各节记下的上卡计数（运行数、运行步数、分叉次数），这里不读原始指纹文件，只把
「发生率是多少」「0 次分叉有多大概率只是运气」「验收门槛 T1 / T2 为什么取这个数」三件事的算术
写成可复现的形式。分叉按每个运行步独立、发生率 p 恒定来算（二项分布）。

  1 现行版的发生率：
      - 早期口径（案例 19 第 1 节与第 3 节第 2、3 步：24 步运行 92 次 + 300 步指纹长跑 2210 步）3 次 / 4418 运行步 ≈ 7e-4；
      - 合计口径（再加第 3 节第 8 步与第 7 节现行版的 5593 运行步、1 次）4 次 / 10011 运行步 ≈ 4.0e-4。
  2 修复版 0 次分叉的「运气概率」= (1 − p)^n，fence 7148 步、vec 8670 步，两种口径各算一遍。
  3 门槛：
      - 0 次分叉时发生率的 95% 上界 = 1 − 0.05^(1/n) ≈ 3 / n（三法则）；要压到 7e-4 以下需要的 n；
      - T1（3 份 × 100 步）对发生率 1% 的竞争至少碰上一次的概率；
      - T2（4400 运行步）对两种口径的发生率至少碰上一次的概率。

第 7 节的计数是最终统计（2026-11-27 下午那批补跑已并入；长跑每份比 343 个指纹步，即第 0–342 步，之后训练数据读完）。

用法：
  python scatter_race_stats.py --out ../results/case19-scatter-race-stats.json
"""

from __future__ import annotations

import argparse
import json
import math

# 现行版（`dsa_scatter_inplace + dsa_scatter_prefetch`，不加 fence）的计数，出处见案例 19 各节
CURRENT = {
    "24 步运行（第 1 节、第 3 节第 2 步）": {"runs": 92, "run_steps": 92 * 24, "divergences": 2},
    "300 步指纹长跑（第 3 节第 3 步）": {"runs": 8, "run_steps": 1200 + 1010, "divergences": 1},
    "现行对照长跑（第 7 节）": {"runs": 22, "run_steps": 5215, "divergences": 0},
    "24 步同作业组（第 3 节第 8 步、第 5 节）": {"runs": 16, "run_steps": 378, "divergences": 1},
}
EARLY_KEYS = ("24 步运行（第 1 节、第 3 节第 2 步）", "300 步指纹长跑（第 3 节第 3 步）")

# 修复版的计数（案例 19 第 7 节）：fence = 长跑 6860（20 份）+ 24 步组即时 / 延后等待版 288（12 份）；
# vec = 长跑 8622（33 份）+ 24 步组 48（2 份）。24 步组里其余 fence 变体格 11 份 264 步也是 0 次，没计入
FIXED = {
    "fence": {"run_steps": 6860 + 288, "divergences": 0},
    "vec": {"run_steps": 8622 + 48, "divergences": 0},
}

T1_RUN_STEPS = 3 * 100
T2_RUN_STEPS = 4400
T1_TARGET_RATE = 0.01


def p_zero(n: int, p: float) -> float:
    """发生率 p 时 n 个运行步里一次都碰不上的概率。"""
    return (1.0 - p) ** n


def upper95_zero(n: int) -> float:
    """n 个运行步 0 次分叉时，发生率的单侧 95% 上界（精确值；≈ 3 / n）。"""
    return 1.0 - 0.05 ** (1.0 / n)


def steps_to_bound(p: float) -> int:
    """要让「0 次分叉」的 95% 上界低于 p，至少要多少运行步。"""
    return math.ceil(math.log(0.05) / math.log(1.0 - p))


def compute() -> dict:
    early = [CURRENT[k] for k in EARLY_KEYS]
    early_n = sum(c["run_steps"] for c in early)
    early_k = sum(c["divergences"] for c in early)
    all_n = sum(c["run_steps"] for c in CURRENT.values())
    all_k = sum(c["divergences"] for c in CURRENT.values())
    rates = {"early": early_k / early_n, "pooled": all_k / all_n}

    fixed = {}
    for name, c in FIXED.items():
        n = c["run_steps"]
        fixed[name] = {
            **c,
            "p_zero_by_luck": {k: p_zero(n, p) for k, p in rates.items()},
            "upper95": upper95_zero(n),
        }

    return {
        "current": {
            "groups": CURRENT,
            "early": {"run_steps": early_n, "divergences": early_k, "rate": rates["early"]},
            "pooled": {"run_steps": all_n, "divergences": all_k, "rate": rates["pooled"]},
        },
        "fixed": fixed,
        "thresholds": {
            "steps_to_bound_early_rate": steps_to_bound(rates["early"]),
            "steps_to_bound_7e-4": steps_to_bound(7e-4),
            "t1": {
                "run_steps": T1_RUN_STEPS,
                "p_detect_rate_1pct": 1.0 - p_zero(T1_RUN_STEPS, T1_TARGET_RATE),
            },
            "t2": {
                "run_steps": T2_RUN_STEPS,
                "p_detect": {k: 1.0 - p_zero(T2_RUN_STEPS, p) for k, p in rates.items()},
                "upper95_if_zero": upper95_zero(T2_RUN_STEPS),
            },
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="结果 JSON 路径；不给就只打印")
    args = ap.parse_args()
    res = compute()
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
