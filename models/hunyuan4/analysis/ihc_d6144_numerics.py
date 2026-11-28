"""iHC Pallas kernel 在 hy4-preview 宽度 d=6144 下的数值门：按 XLA float32 路径重标定的阈值（CPU，0 张卡）。

为什么重标定：maxtext tests/unit/ihc_kernel_test.py 的绝对阈值（post 门 < 1e-6、层输入与 dx 的 bf16 ulp 加常数项）
是在 d=256（门的归约长度 k·d = 1024）下登记的。hy4-preview 的 d=6144（归约长度 24576，24 倍），float32 累加误差随归约长度变大，
XLA float32 参照路径自己在这三项上也超出原阈值（2026-11-24 实测，三个种子），所以原阈值在这个宽度下区分不了 kernel 好坏。

新判据（d=6144、s=256、bwd 块 128，同 run_l9c64 配方；种子 11 / 12 / 13）：
- post 门：kernel 对 float64 的最大绝对误差 ≤ XLA float32 路径的误差，且 < 1e-6 × 24（原常数按归约长度放大）。
- 层输入：kernel 误差（bf16 ulp 单位，|参照|·2^-8 + 1e-6）≤ XLA float32 路径舍成 bf16 后的同单位误差，且 < 3。
- dx：kernel 误差（bf16 ulp 单位，|参照|·2^-8 + 1e-5）< 3，dtype bf16。XLA 同单位读数只作诊断。
- dalpha / dscale / dbeta：沿用单测原阈值（d=6144 下 kernel 与 XLA 都过，不改）。
三个种子读数与重标定前后的判定都写进结果 JSON。

在 MaxText 环境里跑（maxtext 源码树根目录作当前目录，PYTHONPATH=<maxtext>/src:<maxtext>）：

  JAX_PLATFORMS=cpu python ihc_d6144_numerics.py --out <结果.json>

退出码：0 全部过、1 有一项不过。Mosaic 编译后的 kernel 数值要 TPU，不在这里。
"""

from __future__ import annotations

import argparse
import json
import sys

D = 6144
SEEDS = (11, 12, 13)
# 原单测阈值登记在 d=256：门的归约长度 k·d = 4 × 256；d=6144 时是 4 × 6144
WIDTH_FACTOR = D // 256
POST_ABS = 1e-6 * WIDTH_FACTOR
ULP_CAP = 3.0
PARAM_REL = 1e-5


def judge(name: str, kern: float, xla: float) -> tuple[bool, str]:
    """重标定后的单项判定；kern / xla 是同一单位下 kernel 与 XLA float32 路径的读数（dx 的 xla 只作诊断）。"""
    if name == "post":
        return kern <= xla and kern < POST_ABS, f"≤ XLA float32 且 < {POST_ABS:g}"
    if name == "layer_input":
        return kern <= xla and kern < ULP_CAP, f"≤ XLA float32（舍成 bf16）同单位且 < {ULP_CAP:g} 个 bf16 ulp"
    if name == "dx":
        return kern < ULP_CAP, f"< {ULP_CAP:g} 个 bf16 ulp，dtype bf16"
    if name in ("dalpha", "dscale", "dbeta"):
        return kern < PARAM_REL and kern <= 2 * xla + 1e-6, f"相对误差 < {PARAM_REL:g} 且 ≤ 2×XLA + 1e-6（单测原阈值）"
    raise ValueError(name)


def legacy(name: str, kern: float, xla: float) -> bool:
    """单测在 d=256 登记的原阈值，只为对照打出来。"""
    return {
        "post": kern < 1e-6 and kern <= 2 * xla + 1e-7,
        "layer_input": kern < 1,
        "dx": kern < 1,
    }.get(name, kern < PARAM_REL and kern <= 2 * xla + 1e-6)


def readings(seed: int) -> dict:
    """一个种子下 kernel 与 XLA float32 路径对 float64 参照的读数。"""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from maxtext.kernels import ihc as ihc_kernel
    from tests.unit import ihc_kernel_test as it

    cfg = ihc_kernel.IhcKernelConfig(
        rms_epsilon=it.EPS, hc_eps=it.HC_EPS, post_magnitude=it.MAG, block_size=128, bwd_block_size=128, interpret=True
    )
    x, alpha, scale, beta, d_li, d_x, d_post, _ = it._inputs(b=1, s=256, d=D, seed=seed)
    prim, cts = (x, alpha, scale, beta), (d_li, d_x, d_post)
    kern = it._pre_vjp(lambda *p: ihc_kernel.ihc_pre(cfg, *p), prim, cts)
    xla = it._pre_vjp(
        lambda *p: it._pre_reference(*p, jnp.float32), prim, (d_li.astype(jnp.float32), d_x.astype(jnp.float32), d_post)
    )
    with jax.enable_x64(True):
        out, grads = it._pre_vjp(
            lambda *p: it._pre_reference(*p, jnp.float64),
            tuple(t.astype(jnp.float64) for t in prim),
            tuple(t.astype(jnp.float64) for t in cts),
        )
        ref = (jax.tree.map(np.asarray, out), jax.tree.map(np.asarray, grads))
    assert kern[0][0].dtype == jnp.bfloat16 and kern[1][0].dtype == jnp.bfloat16

    def ulp(t, r, floor):
        return float(np.max(np.abs(it._f64(t) - r) / (np.abs(r) * 2.0**-8 + floor)))

    r = {
        "post": (it._err(kern[0][2], ref[0][2]), it._err(xla[0][2], ref[0][2])),
        "layer_input": (ulp(kern[0][0], ref[0][0], 1e-6), ulp(xla[0][0].astype(jnp.bfloat16), ref[0][0], 1e-6)),
        "dx": (ulp(kern[1][0], ref[1][0], 1e-5), ulp(xla[1][0], ref[1][0], 1e-5)),
    }
    for idx, n in ((1, "dalpha"), (2, "scale"), (3, "beta")):
        sc = float(np.max(np.abs(ref[1][idx])))
        r[n if n == "dalpha" else "d" + n] = (
            it._err(kern[1][idx], ref[1][idx]) / sc,
            it._err(xla[1][idx], ref[1][idx]) / sc,
        )
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="iHC kernel d=6144 数值门（按 XLA float32 路径重标定）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import jax

    rows = []
    for seed in SEEDS:
        for name, (k, x) in readings(seed).items():
            ok, gate = judge(name, k, x)
            rows.append(
                {
                    "seed": seed,
                    "item": name,
                    "verdict": "pass" if ok else "fail",
                    "legacy_d256_verdict": "pass" if legacy(name, k, x) else "fail",
                    "kernel": k,
                    "xla_f32": x,
                    "gate": gate,
                }
            )
    res = {
        "jax": jax.__version__,
        "shape": {"b": 1, "s": 256, "k": 4, "d": D, "block": 128, "bwd_block": 128},
        "rows": rows,
        "verdict": "pass" if all(r["verdict"] == "pass" for r in rows) else "fail",
    }
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    for r in rows:
        print(
            f"[{r['verdict']}] seed{r['seed']} {r['item']}: kernel={r['kernel']:.3g} xla_f32={r['xla_f32']:.3g} "
            f"(d=256 原阈值 {r['legacy_d256_verdict']})"
        )
    print(f"VERDICT {res['verdict']}")
    return 0 if res["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
