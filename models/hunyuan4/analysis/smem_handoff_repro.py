"""混元 4 案例 20 的最小复现：单 device 只编一个 Muon 步，生成和整模型同形的「4 输出 fusion + SMEM 交接」。

专家维切 FSDP 以后，不扫描层的路由专家在每个 device 上是两个整专家，Muon 在本机做：
    mu' = b·mu + g；X = bf16(g + b·mu')（Nesterov）；n = Σ X²（每专家一个数，f32[2]，编译器把它放进 SMEM）；
    另有 Σ g²（全局梯度范数的一项，和上面共用输入 g，被合进同一个多输出 fusion）；
    然后 X / (√n + eps) 和几步 Newton–Schulz（下一条 fusion 用标量读取 n）。

只编译（离线，不占卡）：
    python models/hunyuan4/analysis/smem_handoff_repro.py
  在 TPU 训练镜像里跑；LIBTPU_INIT_ARGS 加 dump 参数可以看最终 HLO 与 LLO。0.0.53.1 上能看到：一条 4 输出的 fusion，
  其中一个输出带 S(4)，第一个 S(4) 读者紧跟在 2 条之后；它的 LLO 结尾是两个共用完成信号的输出 DMA、两次等待、
  栅栏只在第一次等待之后（案例第 15 节）。加 `--xla_tpu_impure_disable_force_scalars_to_smem=true` 后 S(4) 输出消失。
在一颗 v7x 上执行并逐位比较输出（N 次，默认 2000）：
    N=2000 python models/hunyuan4/analysis/smem_handoff_repro.py --run
  这个小程序只用来看编译产物的形状；单卡孤立执行的时序和整模型不同，不分叉不说明没有问题。

用 smem_handoff_gate.py 检查 dump 出的最终 HLO，打开上面那个开关后应当 PASS。
"""

from __future__ import annotations

import os
import sys

E, R, C = 2, 2816, 768  # 每 device 两个整专家，wo 的形状
BETA = 0.95
NS_COEF = (3.4445, -4.7750, 2.0315)


def step(g, mu):
    import jax.numpy as jnp

    mu2 = BETA * mu + g
    x = (g + BETA * mu2).astype(jnp.bfloat16)
    n = jnp.sum(jnp.square(x.astype(jnp.float32)), axis=(1, 2))
    gsq = jnp.sum(g * g)
    x = x / (jnp.sqrt(n) + 1e-7).astype(jnp.bfloat16)[:, None, None]
    a, b, c = NS_COEF
    for _ in range(5):
        aa = jnp.einsum("erc,esc->ers", x, x, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        bb = b * aa + c * jnp.einsum("ers,est->ert", aa, aa, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        x = a * x + jnp.einsum("ers,esc->erc", bb, x, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return x, mu2, gsq


def main(argv: list[str]) -> int:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    run = "--run" in argv
    if run:
        devs = jax.devices()[:1]
    else:
        from jax.experimental.topologies import get_topology_desc

        devs = get_topology_desc(
            platform="tpu",
            topology_name="tpu7x:1x1x1",
            chip_config_name="default",
            chips_per_host_bounds=(1, 1, 1),
            num_slices=1,
        ).devices[:1]
    mesh = Mesh(np.array(devs), ("x",))
    spec = jax.ShapeDtypeStruct((E, R, C), jnp.float32, sharding=NamedSharding(mesh, P()))
    comp = jax.jit(step, donate_argnums=(1,)).lower(spec, spec).compile()
    print("compiled", flush=True)
    if not run:
        return 0
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    g0 = jax.random.normal(k1, (E, R, C), jnp.float32)
    mu0 = np.asarray(jax.random.normal(k2, (E, R, C), jnp.float32) * 0.1)
    ref, diff = None, 0
    for t in range(int(os.environ.get("N", "2000"))):
        x, _, _ = comp(g0, jnp.array(mu0))
        h = np.asarray(x.astype(jnp.float32)).tobytes()
        if ref is None:
            ref = h
        elif h != ref:
            diff += 1
            print(f"第 {t} 次和第 0 次不逐位", flush=True)
    print(f"done，不逐位 {diff} 次")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
