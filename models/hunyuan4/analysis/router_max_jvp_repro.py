"""案例 18：MoE 路由 top-k 权重用 `max(where(onehot))` 取值时，max 的反向靠浮点相等定位，在 CPU 上的最小复现。

不需要 TPU。四段：

  1 语义   `jax.grad(jnp.max)` 的梯度落在「等于前向答案」的位置上：并列时平分，差 1 ulp 就不给。
           用 `make_jaxpr` 数默认写法和 dense-vjp 写法反向里的浮点相等比较各有几个。
  2 丢梯度 照 TPU 最终 HLO 的结构写出 max 的反向（案例 18「定位」第 3 步读到的两颗融合）：
             计数 counts 读原值、散回的掩码读重算克隆。先核对「两份都读原值」时与 `jax.grad` 逐位相同，
             再把克隆在随机 5% 的 (token, k) 槽位上加 1 ulp：这些槽位的梯度恰好变成 0，其余逐位不变，没有 NaN。
             计数也读克隆时（计数 0、g/0 = inf），散回用的是 select 而不是乘法，结果同样是 0，也不报 NaN。
  3 修法   MaxText 的 `take_along_last_axis_dense_vjp`（原样抄来）：反向只读整数下标，
           同样的扰动下梯度逐位不变，且与默认写法在未扰动输入上的梯度逐位相同。
  4 量级   一个 DeepSeek 式路由（sigmoid、带偏置选专家、不带偏置的分数当权重、归一化）的 gate 梯度：
           丢 5% 槽位后，gate 梯度在正确方向上的投影缩到约 0.95 倍（TPU 上看到 0.948 倍）。
           残差的大小取决于各 token 的贡献有多一致：这里余切是随机数，各 token 互不相关，残差约 √p ≈ 22%；
           真实训练的 gate 梯度有很强的主方向，TPU 上残差是 1.7%。这一段只用来说明「相干缩小」的来历，不复现残差。

用法：
  python router_max_jvp_repro.py --out ../results/case18-router-max-jvp-repro.json

全部断言通过时退出码 0，否则 1。
"""

import argparse
import functools
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_default_matmul_precision", "highest")


# ---- 被测的三种写法（moe.py `deepseek_routing`） ----------------------------------------------


def weights_max_where(scores, idx):
  """fork 默认分支（router_topk_matmul_vjp=false）：one-hot 选中、其余填 -inf、按专家维取 max。"""
  selected = idx[..., None] == jnp.arange(scores.shape[-1], dtype=idx.dtype)
  return jnp.max(jnp.where(selected, scores[..., None, :], -jnp.inf), axis=-1)


def weights_take_along(scores, idx):
  """上游默认分支：按下标取值；转置是 scatter-add。"""
  return jnp.take_along_axis(scores, idx, axis=-1)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def take_along_last_axis_dense_vjp(x, indices, num_classes):
  """MaxText `take_along_last_axis_dense_vjp`（上游 8dee22d64 / fork 68ac1b52a 引入），原样抄来。"""
  del num_classes
  return jnp.take_along_axis(x, indices, axis=-1)


def _dense_fwd(x, indices, num_classes):
  del num_classes
  return jnp.take_along_axis(x, indices, axis=-1), indices


def _dense_bwd(num_classes, indices, g):
  iota = jax.lax.broadcasted_iota(indices.dtype, (1,) * indices.ndim + (num_classes,), indices.ndim)
  hit = indices[..., None] == iota  # [..., k, num_classes]
  return jnp.sum(jnp.where(hit, g[..., None], jnp.zeros((), g.dtype)), axis=-2), None


take_along_last_axis_dense_vjp.defvjp(_dense_fwd, _dense_bwd)


def weights_dense_vjp(scores, idx):
  return take_along_last_axis_dense_vjp(scores, idx, scores.shape[-1])


# ---- 照 TPU 最终 HLO 写出的 max 反向 ------------------------------------------------------------


def max_where_bwd_tpu_layout(g, ans, scores_for_count, scores_for_mask, idx):
  """reduce_max 的 JVP（jax `_reduce_chooser_jvp_rule`）转置后，XLA 在出事程序里把它拆成两颗融合：

  - 计数融合：counts = sum_e [select(onehot, scores, -inf) == ans]，读的是原始 logits 融合的输出；
  - 散回融合：d scores[e] = sum_k onehot[k, e] * [select(onehot, scores, -inf) == ans] * (g / counts)，
    读的是 XLA 内存压力下重算出来的克隆。

  两份 scores 相同时就是 jax.grad 的结果；不同时，末位不同的槽位比较判假。
  """
  sel = idx[..., None] == jnp.arange(scores_for_count.shape[-1], dtype=idx.dtype)  # [T, k, E]
  neg = jnp.full((), -jnp.inf, scores_for_count.dtype)
  hit_count = jnp.where(sel, scores_for_count[..., None, :], neg) == ans[..., None]
  counts = jnp.sum(hit_count.astype(g.dtype), axis=-1)  # [T, k]
  hit_mask = jnp.where(sel, scores_for_mask[..., None, :], neg) == ans[..., None]
  per = jnp.where(sel & hit_mask, (g / counts)[..., None], jnp.zeros((), g.dtype))
  return jnp.sum(per, axis=-2)  # [T, E]


# ---- 工具 -------------------------------------------------------------------------------------


def bitwise_equal(a, b):
  a, b = np.asarray(a), np.asarray(b)
  return bool(a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def float_eq_count(jaxpr):
  """jaxpr（含子 jaxpr）里两边都是浮点的 eq / ne 个数，以及整数 eq 个数。"""
  n_float, n_int = 0, 0

  def walk(jp):
    nonlocal n_float, n_int
    for eqn in jp.eqns:
      if eqn.primitive.name in ("eq", "ne"):
        dt = eqn.invars[0].aval.dtype
        if jnp.issubdtype(dt, jnp.floating):
          n_float += 1
        else:
          n_int += 1
      for v in eqn.params.values():
        for sub in v if isinstance(v, (tuple, list)) else (v,):
          inner = getattr(sub, "jaxpr", None)  # ClosedJaxpr -> Jaxpr
          if hasattr(sub, "eqns"):
            walk(sub)
          elif inner is not None and hasattr(inner, "eqns"):
            walk(inner)

  walk(jaxpr.jaxpr)
  return n_float, n_int


def make_inputs(key, tokens, experts, k):
  """DeepSeek 式：sigmoid 分数；选专家用 分数 + 偏置，权重用不带偏置的分数。"""
  k1, k2 = jax.random.split(key)
  scores = jax.nn.sigmoid(jax.random.normal(k1, (tokens, experts), jnp.float32))
  bias = 0.05 * jax.random.normal(k2, (experts,), jnp.float32)
  _, idx = jax.lax.top_k(scores + bias, k)
  return scores, bias, idx


# ---- 四段 -------------------------------------------------------------------------------------


def part1_semantics():
  out = {}
  x = jnp.array([1.0, 3.0, 3.0], jnp.float32)
  out["grad_max_tie"] = np.asarray(jax.grad(jnp.max)(x)).tolist()
  x2 = jnp.array([1.0, 3.0, float(np.nextafter(np.float32(3.0), np.float32(-np.inf)))], jnp.float32)
  out["grad_max_one_ulp_below"] = np.asarray(jax.grad(jnp.max)(x2)).tolist()
  assert out["grad_max_tie"] == [0.0, 0.5, 0.5], out
  assert out["grad_max_one_ulp_below"] == [0.0, 1.0, 0.0], out

  scores, _, idx = make_inputs(jax.random.PRNGKey(0), 16, 32, 4)
  ct = jax.random.normal(jax.random.PRNGKey(1), idx.shape, jnp.float32)
  for name, f in (("max_where", weights_max_where), ("take_along", weights_take_along), ("dense_vjp", weights_dense_vjp)):
    jp = jax.make_jaxpr(jax.grad(lambda s, f=f: jnp.sum(f(s, idx) * ct)))(scores)
    n_float, n_int = float_eq_count(jp)
    out[f"bwd_jaxpr_{name}"] = {"float_eq_or_ne": n_float, "int_eq_or_ne": n_int,
                                "has_scatter_add": "scatter-add" in str(jp) or "scatter_add" in str(jp)}
  assert out["bwd_jaxpr_max_where"]["float_eq_or_ne"] >= 1, out
  assert out["bwd_jaxpr_dense_vjp"]["float_eq_or_ne"] == 0, out
  assert out["bwd_jaxpr_take_along"]["float_eq_or_ne"] == 0, out
  return out


def part2_drop(tokens=4096, experts=256, k=8, frac=0.05):
  scores, _, idx = make_inputs(jax.random.PRNGKey(2), tokens, experts, k)
  g = jax.random.normal(jax.random.PRNGKey(3), idx.shape, jnp.float32)
  ans = weights_max_where(scores, idx)
  ref = jax.grad(lambda s: jnp.sum(weights_max_where(s, idx) * g))(scores)

  same = max_where_bwd_tpu_layout(g, ans, scores, scores, idx)
  assert bitwise_equal(same, ref), "照 HLO 写的反向与 jax.grad 不逐位相同"

  # 「克隆」：在随机 frac 的 (token, k) 槽位上，把被选中的那个分数往上挪 1 ulp
  drop = np.asarray(jax.random.uniform(jax.random.PRNGKey(4), idx.shape) < frac)
  t_idx, k_idx = np.nonzero(drop)
  e_idx = np.asarray(idx)[t_idx, k_idx]
  s_np = np.asarray(scores).copy()
  s_np[t_idx, e_idx] = np.nextafter(s_np[t_idx, e_idx], np.float32(np.inf))
  clone = jnp.asarray(s_np)
  ulps = np.abs(s_np.view(np.int32).astype(np.int64) - np.asarray(scores).view(np.int32).astype(np.int64))

  mixed = np.asarray(max_where_bwd_tpu_layout(g, ans, scores, clone, idx))
  both = np.asarray(max_where_bwd_tpu_layout(g, ans, clone, clone, idx))
  ref_np = np.asarray(ref)

  got_at_slot = mixed[t_idx, e_idx]
  untouched = np.ones_like(mixed, dtype=bool)
  untouched[t_idx, e_idx] = False
  out = {
      "shape_tokens_experts_k": [tokens, experts, k],
      "slots_total": int(drop.size),
      "slots_perturbed": int(drop.sum()),
      "max_perturbation_ulp": int(ulps.max()),
      "tpu_layout_vs_jax_grad_bitwise": True,
      "count_original_mask_clone": {
          "perturbed_slots_grad_zero": int(np.sum(got_at_slot == 0.0)),
          "perturbed_slots_grad_was_nonzero": int(np.sum(ref_np[t_idx, e_idx] != 0.0)),
          "other_entries_bitwise_unchanged": bitwise_equal(mixed[untouched], ref_np[untouched]),
          "any_nan": bool(np.isnan(mixed).any()),
      },
      "count_and_mask_both_clone": {
          "perturbed_slots_grad_zero": int(np.sum(both[t_idx, e_idx] == 0.0)),
          "any_nan_or_inf": bool(not np.isfinite(both).all()),
          "other_entries_bitwise_unchanged": bitwise_equal(both[untouched], ref_np[untouched]),
      },
  }
  c = out["count_original_mask_clone"]
  assert c["perturbed_slots_grad_zero"] == out["slots_perturbed"], out
  assert c["other_entries_bitwise_unchanged"] and not c["any_nan"], out
  b = out["count_and_mask_both_clone"]
  assert b["perturbed_slots_grad_zero"] == out["slots_perturbed"] and not b["any_nan_or_inf"], out
  return out, (scores, clone, idx, g, ref)


def part3_dense(ctx):
  scores, clone, idx, g, ref_max_where = ctx
  _, pull = jax.vjp(lambda s: weights_dense_vjp(s, idx), scores)
  _, pull_clone = jax.vjp(lambda s: weights_dense_vjp(s, idx), clone)
  d, = pull(g)
  d_clone, = pull_clone(g)
  d_take = jax.grad(lambda s: jnp.sum(weights_take_along(s, idx) * g))(scores)
  fwd_equal = bitwise_equal(weights_dense_vjp(scores, idx), weights_max_where(scores, idx))
  out = {
      "forward_dense_vs_max_where_bitwise": fwd_equal,
      "grad_dense_vs_max_where_bitwise_unperturbed": bitwise_equal(d, ref_max_where),
      "grad_dense_vs_take_along_bitwise": bitwise_equal(d, d_take),
      "grad_dense_scores_vs_clone_bitwise": bitwise_equal(d, d_clone),
  }
  assert all(out.values()), out
  return out


def part4_gate(tokens=4096, d_model=64, experts=256, k=8, frac=0.05, scaling=2.5):
  kx, kw, kb, kc, kd = jax.random.split(jax.random.PRNGKey(5), 5)
  x = jax.random.normal(kx, (tokens, d_model), jnp.float32)
  w = 0.1 * jax.random.normal(kw, (d_model, experts), jnp.float32)
  bias = 0.05 * jax.random.normal(kb, (experts,), jnp.float32)
  ct = jax.random.normal(kc, (tokens, k), jnp.float32)  # 代表 dL/d(归一化后的权重)：专家输出 · dy

  logits = x @ w
  s = jax.nn.sigmoid(logits)
  _, idx = jax.lax.top_k(s + bias, k)

  def after_pick(top):  # deepseek_scale_weights：归一化再乘缩放
    return top / (jnp.sum(top, -1, keepdims=True) + 1e-20) * scaling

  top = weights_max_where(s, idx)
  _, pull_after = jax.vjp(after_pick, top)
  g_top, = pull_after(ct)

  drop = np.asarray(jax.random.uniform(kd, idx.shape) < frac)
  t_idx, k_idx = np.nonzero(drop)
  e_idx = np.asarray(idx)[t_idx, k_idx]
  s_np = np.asarray(s).copy()
  s_np[t_idx, e_idx] = np.nextafter(s_np[t_idx, e_idx], np.float32(np.inf))
  clone = jnp.asarray(s_np)

  def dw_from(ds):
    return x.T @ (ds * s * (1 - s))

  ds_ok = max_where_bwd_tpu_layout(g_top, top, s, s, idx)
  ds_bad = max_where_bwd_tpu_layout(g_top, top, s, clone, idx)
  dw_ok, dw_bad = np.asarray(dw_from(ds_ok)), np.asarray(dw_from(ds_bad))
  dw_ref = np.asarray(jax.grad(lambda ww: jnp.sum(after_pick(weights_max_where(jax.nn.sigmoid(x @ ww), idx)) * ct))(w))

  coef = float(np.sum(dw_bad * dw_ok) / np.sum(dw_ok * dw_ok))
  resid = float(np.linalg.norm(dw_bad - coef * dw_ok) / np.linalg.norm(dw_ok))
  out = {
      "slots_dropped_fraction": float(drop.mean()),
      "dw_ok_vs_end_to_end_grad_max_rel": float(np.max(np.abs(dw_ok - dw_ref)) / np.max(np.abs(dw_ref))),
      "dw_bad_projection_coef_on_dw_ok": coef,
      "dw_bad_residual_rel": resid,
      "dw_rel_l2_diff": float(np.linalg.norm(dw_bad - dw_ok) / np.linalg.norm(dw_ok)),
      "total_grad_norm_rel_diff": float(abs(np.linalg.norm(dw_bad) - np.linalg.norm(dw_ok)) / np.linalg.norm(dw_ok)),
  }
  assert out["dw_ok_vs_end_to_end_grad_max_rel"] < 1e-5, out
  assert 0.90 < coef < 0.99, out
  return out


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--out", default="-", help="结果 JSON；- 表示只打到 stdout")
  a = ap.parse_args(argv)
  res = {"jax": jax.__version__, "backend": jax.default_backend()}
  try:
    res["part1_semantics"] = part1_semantics()
    res["part2_drop"], ctx = part2_drop()
    res["part3_dense_vjp"] = part3_dense(ctx)
    res["part4_gate"] = part4_gate()
    res["ok"] = True
  except AssertionError as e:  # 打出已有部分，便于看哪一段没过
    res["ok"] = False
    res["assertion"] = str(e)[:2000]
  text = json.dumps(res, ensure_ascii=False, indent=1)
  print(text)
  if a.out != "-":
    with open(a.out, "w", encoding="utf-8") as f:
      f.write(text + "\n")
  return 0 if res["ok"] else 1


if __name__ == "__main__":
  sys.exit(main())
