[janus](../../../README.md) › [混元 4](../README.md) ｜ [案例](README.md) 18

# 案例 18：MoE 路由 top-k 权重的 max 反向，在 XLA 重算克隆下静默丢掉约 5% 的 gate 梯度

两份只差前向带不带 KD 的 32K 程序，第 0 步主干梯度差 2.34e-4，总梯度范数却只差约 9e-6。逐叶对比才看到：第一处不同是一层 MoE 的路由 gate，差了 5.2%。查下来是一个写法和一个编译行为凑在一起：路由权重用 `max(where(onehot, 分数, -inf))` 取值，JAX 对 max 求导时按「哪个位置**等于**前向答案」决定梯度给谁；XLA 在显存紧张时把算路由 logits 的那颗融合**克隆重算**了一份，克隆的值和原值末位不同，相等判断失败，约 5% 的 (token, k) 槽位梯度变成 0。没有报错，没有 NaN，loss 也看不出来。

> **状态：机理已查明（2026-11-27）。** 修法是现成开关 `router_topk_matmul_vjp=true`（反向按整数下标定位，不比浮点值），已在 v7x 上验证，代价约每步 +2%。这个写法只在 `maxtext` 这个 fork 里；上游 `AI-Hypercomputer/maxtext` 的 main 默认用 `take_along_axis`，没有这个问题（见[影响范围](#影响范围)）。

所有数字的出处：CPU 复现由 [`analysis/router_max_jvp_repro.py`](../analysis/router_max_jvp_repro.py) 算出，结果在 [`results/case18-router-max-jvp-repro.json`](../results/case18-router-max-jvp-repro.json)；janus 存档程序的扫描由 [`analysis/float_compare_lint.py`](../analysis/float_compare_lint.py) 算出，结果在 [`results/case18-float-compare-lint-janus-archive.json`](../results/case18-float-compare-lint-janus-archive.json)。TPU 上的逐叶对比、HLO 和上卡 A/B 来自生产尺寸的离线编译与上卡运行，运行条件写在各节里。复现命令：

```bash
python models/hunyuan4/analysis/router_max_jvp_repro.py --out /tmp/case18.json   # 只要 CPU，约 10 s
python models/hunyuan4/analysis/float_compare_lint.py <运行目录>/hlo/train_step.after_optimizations.txt
```

## 先看结论

- **是真错，不是舍入。** 出事那层 gate 的梯度等于正确值的 0.948 倍再加 1.7% 的残差；两边的差值 82% 集中在一个方向上，这个方向和正确梯度自己的主方向余弦 0.99。这是「丢掉了一部分 token 的贡献」的形状；舍入噪声方向随机、量级 1e-7。
- **写法。** `maxtext` 的 `deepseek_routing` 默认分支（`router_topk_matmul_vjp=false`）这样取 top-k 权重：

  ```python
  selected = top_k_indices[..., None] == jnp.arange(pre_bias_logits.shape[-1], dtype=top_k_indices.dtype)
  top_k_weights = jnp.max(jnp.where(selected, pre_bias_logits[..., None, :], -jnp.inf), axis=-1)
  ```

  前向值和 `take_along_axis` 逐位相同（每行只有一个有限值）。问题在反向：JAX 不知道这一行是「按下标取」，只知道是 max，就按 max 的规则求导。
- **JAX 的 max 反向靠浮点相等定位。** `reduce_max` 的导数规则把梯度给 `operand == 前向答案` 的位置（并列就平分）。前向里明明知道是第几个专家，这个编号信息在 max 之后丢了，反向只能靠「值相等」把它找回来。
- **XLA 让「相等」不再成立。** 出事程序的最终 HLO 里，前向答案（max）读的是原始 logits 融合，反向参与比较的分数读的是 XLA 重算出的克隆（`.remat.1`）。克隆是单输出融合，原融合是多输出融合，两者切块不同（代码生成的窗口 416 行对 410 行），推断末位不同。比较失败的槽位梯度被选成 0；计数那一边读的是原值，所以不是 0/0，也就没有 NaN。
- **修法。** 打开 `router_topk_matmul_vjp=true`：前向还是 `take_along_axis`，反向是 `Σ_k g_k · [idx_k == e]`，只比较整数下标。v7x 上把两份程序都换成开关版再比，gate 的残差从 1.7e-2（外加 5.2% 缩放）降到 3.7e-8，那一层 gate、专家、共享专家、MTP 等叶逐元素逐位。代价：32K–256K 四个长度每步 +105 / +124 / +121 / +123 ms（+1.9%–2.5%），显存几乎不变；前向末位会变，换上要重定基线。
- **影响面。**
  - 上游 `AI-Hypercomputer/maxtext` main：DeepSeek V3 / Kimi K2 / GLM5 走 `deepseek_routing`，默认 `take_along_axis`；Qwen3 MoE、Mixtral、Llama4、GPT-OSS 走 `lax.top_k`，它的导数按整数下标 gather。**都不靠浮点相等，不受影响。**
  - `maxtext`：写法由 `48eb8d07a`（2026-11-09，随混元 4 模型支持一起进来）引入，是 fork 自己的改动。fork 的 `main` 上，凡是走 `deepseek_routing` 的模型（混元 3 / 混元 4，以及 DeepSeek V3、DeepSeek V4、Kimi K2、Kimi K3、Ming、GLM5）在默认配置下都用这个写法。`hunyuan` 分支（`5d1b0e95a`）没有。
  - 编译产物普查：生产尺寸离线编译的 1222 份训练步程序里 33 份中招，全是参照格和旧实验；推荐配置的程序全部没中。janus 自己存档的 161 份训练步程序 0 份中招。**没中只代表那次编译碰巧没把 logits 融合克隆开**，换配置、换 libtpu、显存压力一变都可能中。

## 1. 起点：一个对不上的梯度

| 项 | 值 |
|---|---|
| 模型 | 混元 4 的一个内部配置（带稀疏注意力 DSA，不在公开版内），32K。出事的是扫描体之外单独展开的一层 MoE（第 33 层） |
| 平台 | TPU v7x 128 片（`tpu7x-128`，FSDP 64 × 上下文并行 2，每 device 每步 0.5 行），jax 0.12.1，libtpu 0.0.53.1（构建 `cl/1023598134`），`remat_policy=custom`、`moe_routing_maps=device` |
| 被比较的两份程序 | 「KD 程序」与「对照程序」：只差前向带不带 KD（一项蒸馏辅助损失）。两边主干梯度在数学上相同 |
| 健康参照 | 同一批的其他 32K 程序两两比较，主干逐叶相同或 ≤1.1e-7；64K / 128K / 256K 上 KD 程序和其他程序两两比较，逐叶相同或 ≤6e-8 |
| 现象 | 第 0 步主干梯度相对 L2 差 2.34e-4；第 0 步所有纯前向量（主 loss、MTP loss、负载统计、辅助损失）两边逐位相同 |

**总梯度范数看不出来。** 两边裁剪前的总梯度范数（raw grad norm）只差约 9.0e-6（相对）。gate 只是全模型参数里很小的一块，它差 5%，摊到总范数上就只剩 1e-5 量级，落在「换个融合就会有」的范围里。这个数单独拿出来，没人会觉得有问题。

**主干总的相对 L2 也不够。** 2.34e-4 比同结构健康参照大三个数量级，所以引起了注意；但它和「结构不同的健康程序」之间的差（约 2e-4）是同一量级（修好以后这对程序还剩 2.1e-4 的良性差，见[第 4 节第 6 步](#4-定位过程)）。光看总量分不出「真错」和「融合变了的末位差」，要逐叶看形状。

## 2. 原算法：DeepSeek 式路由为什么要「按下标取分数」

DeepSeek V3 那一类路由（混元 3、混元 4 都是）有一个特点：**挑专家用一套分数，当权重用另一套分数。**

- 挑专家：用 `分数 + 偏置`。偏置只用来做负载均衡，不参与求导。
- 当权重：用**不带偏置**的分数，再归一化、乘缩放系数。

举个例子：4 个专家，每个 token 选 k = 2 个。

| | 专家 0 | 专家 1 | 专家 2 | 专家 3 |
|---|---|---|---|---|
| 分数 s（sigmoid 之后） | 0.60 | 0.30 | 0.55 | 0.10 |
| 偏置 b | 0 | +0.20 | −0.10 | 0 |
| s + b（用来挑） | **0.60** | **0.50** | 0.45 | 0.10 |

- 按 `s + b` 挑出专家 0 和专家 1。如果按 `s` 挑，会挑专家 0 和专家 2，所以挑选结果确实被偏置改了。
- 权重取**原分数**：专家 0 取 0.60，专家 1 取 0.30（不是 0.50）。归一化后是 0.667 和 0.333，再乘缩放系数。

所以权重这一步必须「拿着挑出来的下标 [0, 1]，回到不带偏置的分数里取值」，不能直接用 `top_k` 返回的值（那是 `s + b` 的值）。

这一步有三种写法：

| 写法 | 前向 | 反向 | 在 TPU 上 |
|---|---|---|---|
| ① `take_along_axis(s, idx)`（上游默认） | 按下标 gather | JAX 自动转置成 scatter-add：把 [token, k] 的梯度按下标加回 [token, 专家] | MaxText 代码注释的说法：XLA 先对展平的下标排序，再逐元素 scatter；DeepSeek 路由（[token, 8] 散回 [token, 256]）的这一步是整步里最大的向量单元算子 |
| ② `max(where(onehot, s, -inf))`（fork 默认） | 造一个 [token, k, 专家] 的 one-hot，选中位置放分数、其余放 −inf，按专家维取 max | JAX 按 max 的规则自动求导 | 前向反向都是整块的「比较 → 选择 → 归约」，能和前后的逐元素运算融合，不用排序也不用 scatter，而且不用自己写反向 |
| ③ `take_along_last_axis_dense_vjp`（开关 `router_topk_matmul_vjp=true`） | 同 ① | 自定义：`d s[e] = Σ_k g_k · [idx_k == e]` | 和 ② 一样是整块比较选择归约，但比较的是整数下标 |

上面的例子里，token 的第 1 个槽位（k = 0，下标 0）在写法 ② 下是：

```
onehot 行：  [  1,    0,    0,    0  ]
where 之后： [ 0.60, -inf, -inf, -inf ]
max：         0.60
```

前向完全没问题。② 的问题全在反向怎么找回「是专家 0」。

③ 是上游提交 `8dee22d64`（fork 里是 `68ac1b52a`，2026-09-25）为了去掉 ① 的 scatter 加的，默认关。② 是 fork 在 `48eb8d07a` 里把 ① 的默认分支换成的，目的同样是去掉 scatter（那行注释写的是 "Select the scores without the TPU gather/scatter pair in the stock autodiff path"）。

## 3. JAX 的 max 反向：梯度靠「等于前向答案」找位置

jax 0.12.1（以及 0.11.0）`jax/_src/lax/lax.py` 里 `reduce_max` 的导数规则：

```python
def _reduce_chooser_jvp_rule(g, ans, operand, *, axes, ...):
  location_indicators = convert_element_type(_eq_meet(operand, reshape(ans, shape)), g.dtype)
  counts = reduce_sum(location_indicators, axes)
  return div(reduce_sum(mul(g, location_indicators), axes), counts)
```

也就是：

- 位置指示 = `operand == 前向答案`（浮点相等）；
- 梯度平分给所有等于答案的位置（`counts` 是并列个数）。

最小的例子（复现脚本第 1 段，CPU 实测）：

| 输入 x | `jax.grad(jnp.max)(x)` |
|---|---|
| [1, 3, 3] | [0, 0.5, 0.5]：两个 3 并列，平分 |
| [1, 3, 3 − 1 ulp] | [0, 1, 0]：差 1 ulp 就一点不给 |

如果规则是「按 argmax 的下标给」，并列时只会有一个位置拿到梯度。平分说明它看的是值相等，不是编号。

套到写法 ② 上：前向知道「这一槽是专家 0」，one-hot 就是这个信息；但 max 只输出 0.60，编号丢了。反向要重新算一遍 `where(onehot, s, -inf) == 0.60`，靠「专家 0 那一格的值还等于 0.60」把位置找回来。只要参与比较的 `s` 和算出答案的 `s` 是**同一份数据**，这个比较恒真，梯度就对。`make_jaxpr` 数出来：② 的反向里有 1 个浮点相等比较；① 和 ③ 是 0 个（③ 只有 1 个整数比较 `idx == iota`，① 是一次 scatter-add）。

**XLA 让「同一份数据」不再成立。** 训练程序在显存紧张时，XLA 会做 HLO 级的重算（rematerialization）：某个中间结果不留在显存里，到反向要用时再算一遍，生成的指令名带 `.remat` 后缀。出事的程序里，路由 logits 那颗融合被克隆了：

- 前向答案 max 读的是原融合（多输出：它还顺带算了一个归约）；
- 反向比较用的分数读的是克隆（单输出）。

两颗融合的融合体不同，切块也不同：代码生成后的配置里，原融合输入窗口 `[416,22]`、输出窗口 `[416,2]`，克隆是 `[410,22]`、`[410,2]`（kernel 窗口 `[352,2]`、迭代次数相同）。**推断**：切块不同改变了 logits 里矩阵乘的累加顺序，克隆的值和原值末位不同。这是从上卡 A/B 反推的（见第 4 节第 5、6 步）：HLO 上看不到逐元素数值，也没有读到编译器内部源码。

末位不同的槽位，`==` 判假，那个槽位的梯度变成 0。为什么不是 NaN：

- 计数 `counts` 是另一颗融合算的，它读的是**原值**，比较恒真，`counts = 1`；
- 散回那颗融合用 `select(比较结果, g / counts, 0)`，比较失败就选 0。

即使计数也读克隆（`counts = 0`，`g / 0 = inf`），`select` 也会选 0，不会把 inf 乘进去（复现脚本第 2 段实测）。所以这类错**永远是静默的**。

## 4. 定位过程

| # | 问题 | 做了什么 | 结果 |
|---|---|---|---|
| 1 | 差在哪一叶 | 第 0 步优化器状态逐叶对比。先去掉全局裁剪缩放的影响（两边裁剪系数差 9.0e-6），再逐元素看 | logits、最终 norm、MTP 的非索引器叶、第 33 层专家 `wi_0` / `wi_1` / `wo`、共享专家：**逐元素逐位**（偏离超过 2.5 ulp 的元素 0 个）。所以第 33 层 MoE 的输入 x、输出的余切 dy、专家重算两边都相同 |
| 2 | 差在 MoE 的哪条路 | 看第 33 层 MoE 之前的超连接（iHC）参数：后半（只经过 MoE 输出）逐位，前半（经过 gate 反传的 dx）不同 | 不同只出在「经 gate 的 dx」那条路 |
| 3 | 第一处不同长什么样 | 第 33 层 gate kernel 两边做最小二乘分解 | KD 程序 = **0.94798 ×** 对照程序 + 1.7% 残差；差值 82% 集中在第一奇异方向，与对照程序自己主方向的余弦 0.99 / 0.97；每个专家列缩 2–6%，每行缩 3–7.5%。这是「丢了一部分 token 的贡献」的形状。这一叶在所有 32K 程序里只取三个离散值：正确值 A、0.94798 × A（三份不同提交、不同开关的 KD 程序一模一样）、前向路由本来就不同的 C。确定性、可重复，不是竞争 |
| 4 | 编译产物里有什么 | 读最终 HLO（`after_optimizations`），找第 33 层路由 max 梯度那颗融合（形如 `compare(select(onehot, scores, -inf), max) EQ`），把比较的两边各自往上追到含矩阵乘的融合 | KD 程序：max 来自原融合，比较的分数来自它的克隆 `.remat.1`（下面贴了这两颗融合）。对照程序和其余程序：两边来自同一颗融合。查了 20 份程序（32K 为主，另有 64K / 128K / 256K），两边来源不同的恰好是 gate 叶取值 B 的那几份，没有例外 |
| 5 | 修掉相等比较行不行 | 上卡 A/B：KD 程序、对照程序各编一份只加 `router_topk_matmul_vjp=true` 的，同一作业里跑 | 开关版的两份程序前向指标全部逐位；第 33 层 gate、专家、共享专家、全部 MTP 非索引器叶、logits、最终 norm **逐元素逐位**；gate 残差 3.7e-8（原来是 1.7e-2 加 5.2% 缩放）。只把「按浮点相等定位」换成「按整数下标定位」，差就没了 |
| 6 | 修完还剩什么 | 开关版两份程序的主干逐叶 | 主干相对 L2 仍有 2.1e-4（raw grad norm 相对差 2.9e-6），但形态完全不同：从第 33 层注意力起是末位级的差，向下逐层放大，和结构不同的健康程序同一量级。来源在 HLO 里看得到：路由 dx 那一支（`dlogits · s(1−s) · W_gateᵀ`），一份读克隆、一份读原融合。**克隆值和原值不同**这件事在这里第二次露面：进了相等比较就是丢梯度，只进乘法就只是末位舍入 |

第 4 步读到的两颗融合（KD 程序；删去布局和元数据，broadcast 写进行内，便于阅读）：

```
# 散回融合：param_2 = 比较用的分数，param_1 = 前向答案 max，param_0 = g / counts，param_3 = top-k 下标
%fused_computation.4558 (param_0: f32[16384,8], param_1: f32[16384,8], param_2: f32[16384,256], param_3: s32[16384,8]) {
  %eq.4172     = pred[1,16384,8,256] compare(broadcast(param_3), iota), direction=EQ           # one-hot（整数）
  %select_n    = f32[1,16384,8,256]  select(%eq.4172, broadcast(param_2), broadcast(-inf))
  %eq.4103     = pred[1,16384,8,256] compare(%select_n, broadcast(param_1)), direction=EQ       # 浮点相等
  %select.1501 = f32[1,16384,8,256]  select(%eq.4103, broadcast(param_0), 0)
  ROOT reduce(select(%eq.4172, %select.1501, 0)), dimensions={0,2}
}
%fusion.1982 = fusion(%add_divide_fusion.7, %select_reduce_fusion.24, %multiply_divide_fusion.10.remat#1, ...)
#                     g / counts             max ← 原融合              分数 ← 克隆 fusion.18423.remat.1

# 计数融合：读的是原融合（multiply_divide_fusion.10#1 ← fusion.18423）
%convert_reduce_fusion.77 = fusion(%select_reduce_fusion.24, %multiply_divide_fusion.10#1, ...)
  counts = reduce_sum(convert(compare(select(onehot, scores, -inf), max), EQ))
```

排除过的方向：

| 假设 | 做了什么 | 结果 |
|---|---|---|
| 同一位置的分片预取（把一个张量分两片搬进片上内存）出错 | 加 `--xla_tpu_sliced_prefetch_max_slices=1` 关掉全部 37 处分片预取，重编上卡 | HLO 里克隆照旧，gate 差原样（主干 2.34e-4，gate 5.48e-2）。而且 128K 的 KD 程序也有这处分片预取，两边却来自同一颗融合、gate 逐位 |
| 梯度的 reduce-scatter 不同 | 比较两份程序里合并的 reduce-scatter 和 gate 梯度融合 | 两边逐字相同 |
| 跨作业 / 硬件偶发 | 对照程序在两个作业里各跑一次 | 473 / 473 叶逐位 |
| 编译不确定 | 同一配置重编一次 | 最终 HLO（去元数据）逐字相同 |
| CPU 上能复现吗 | CPU 逐算子跑同一模型 | 复现不了：CPU 上没有这种显存压力下的 HLO 克隆。所以下面的最小复现是「照 HLO 的结构」写的，不是原样重现 |

## 5. 最小复现（CPU）

[`analysis/router_max_jvp_repro.py`](../analysis/router_max_jvp_repro.py)，纯 JAX，不需要 TPU。jax 0.11.0 CPU 上全部断言通过，结果 [`results/case18-router-max-jvp-repro.json`](../results/case18-router-max-jvp-repro.json)：

| 段 | 做什么 | 结果 |
|---|---|---|
| 1 语义 | `jax.grad(jnp.max)` 的并列与 1 ulp；`make_jaxpr` 数三种写法反向里的浮点相等比较 | [1,3,3] → [0, 0.5, 0.5]；[1,3,3−1ulp] → [0,1,0]。反向浮点相等比较：② 1 个，① 0 个（有 scatter-add），③ 0 个（1 个整数比较） |
| 2 丢梯度 | 照第 4 节那两颗融合写出 max 的反向：计数读原分数，散回读「克隆」。4096 token × 256 专家 × k = 8，随机挑 5% 的 (token, k) 槽位，把克隆里被选中的那个分数往上挪 1 ulp | 先核对：两份都读原分数时，和 `jax.grad` **逐位相同**。挪了 1 ulp 的 1517 个槽位，梯度**全部**变成 0（原来全都非 0），其余元素逐位不变，没有 NaN。计数也读克隆时结果一样，也没有 NaN / inf |
| 3 修法 | MaxText 的 `take_along_last_axis_dense_vjp`（原样抄来），同样的扰动 | 反向只读整数下标：读原分数和读克隆的梯度逐位相同；和 ② 在未扰动输入上的梯度逐位相同；和 ① 逐位相同；前向和 ② 逐位相同 |
| 4 量级 | 一个 DeepSeek 式路由（sigmoid、带偏置挑专家、不带偏置的分数当权重、归一化乘缩放），4096 token、隐层 64；丢 5.1% 槽位后看 gate 梯度 | 丢之后的 gate 梯度在正确梯度方向上的投影是 **0.952 倍**（TPU 上 0.948 倍）；gate 这一叶的范数只差 2.4% |

第 4 段的残差（21.6%）比 TPU 上的 1.7% 大得多，这是预期的：这里每个 token 的余切是随机数，各 token 的贡献互不相关，丢掉 p 的槽位，残差约 √p ≈ 22%；真实训练里各 token 对 gate 梯度的贡献大体同向（第 4 节第 3 步：差值 82% 在第一奇异方向上，和正确梯度主方向的余弦 0.99），丢掉一部分主要表现为整体缩小。这一段只用来说明「相干缩小 ≈ 1 − 丢掉的比例」，不复现残差。反过来，TPU 上「约 5% 槽位被丢」是按 0.948 倍反推的，前提是被丢的槽位随机分布。

```bash
python models/hunyuan4/analysis/router_max_jvp_repro.py --out /tmp/case18.json
# 全部断言通过退出码 0；单测 tests/models/hunyuan4/test_router_max_jvp_repro.py 跑缩小版的第 1–3 段
```

## 6. 修法

| # | 办法 | 怎么做 | 数值类别 | 代价 |
|---|---|---|---|---|
| ① 推荐 | 打开现成开关 | `router_topk_matmul_vjp=true` | 前向：开关改了路由那段的融合，第 0 步前向就差末位（例如 32K 的主 loss 第 0 步差 2e-6），之后按「改舍入」那一类漂移。**换上要重定基线**，不能拿开关前的基线逐位比。同一份产物重跑逐位（32K 跑了 24 步，64K / 128K / 256K 也逐位） | 见下 |
| ② | 默认分支改回 `jnp.take_along_axis` | 改 `deepseek_routing` 的 else 分支（上游就是这样） | 同 ① 类：融合会变 | 反向变回 scatter-add；按 MaxText 代码注释，在 TPU 上它是要排序再逐元素写的慢算子。这次没量 |
| 不建议 | 关 XLA 重算 | — | — | 出事的程序本来就贴着显存上限，关了可能 OOM；而且治标，克隆是 XLA 合法的优化 |

开关 ① 在 v7x 128 片、上面那个内部配置（带稀疏注意力）上的实测（同一作业里开关前后各一份，jax 0.12.1，libtpu 0.0.53.1）：

| 长度 | 开关前每步 | 开关后每步 | 代价 | 同一产物重跑 |
|---|---:|---:|---:|---|
| 32K | 4.756 s | 4.861 s | +105 ms（+2.2%） | 4.867 s，24 步逐位 |
| 64K | 4.931 s | 5.055 s | +124 ms（+2.5%） | 5.058 s，逐位 |
| 128K | 5.432 s | 5.553 s | +121 ms（+2.2%） | 5.557 s，逐位 |
| 256K | 6.383 s | 6.506 s | +123 ms（+1.9%） | 6.506 s，逐位 |

- 每步多出约 0.11–0.12 s，四个长度几乎相同；另一个内部配置上测的是 +1.2%。
- 显存（这几份产物自己编出来的峰值，32K / 64K / 128K / 256K）：上表那组候选配置 +0.02 / 0 / 0 / 0 GiB；同一作业里的参照（真值）配置 −0.09 / +0.23 / +0.24 / +0.23 GiB。
- 另一批离线估算（同一开关、其他配置）：另外五个内部配置的合计显存在 +0.01 到 −0.70 GiB 之间；但有一份 128K 候选配置合计涨了 2.06 GiB。和上面实测对不上的原因没查。**显存要按自己的配置编一次看。**
- 开了开关以后，所有查过的程序里「浮点相等掩码」整个消失（max 梯度融合 0 处）。

## 影响范围

### 中招要同时满足三条

1. **代码用了写法 ②。** 也就是 `maxtext` 里走 `deepseek_routing`、`router_topk_matmul_vjp=false`（默认）。
2. **在训练。** 只有反向会用到这个相等比较，推理不受影响。
3. **XLA 把算路由 logits 的融合克隆开了，而且克隆的融合体和原来不同。** 这取决于显存压力、配置、libtpu 版本，事先看代码判断不了，只能看编译产物。这次只在 32K 的 KD 程序里出现：64K / 128K / 256K 的同一对程序都没有。

### 上游 `AI-Hypercomputer/maxtext` main：不受影响

读的是 `999478b97`（2026-11-26）的 `src/maxtext/layers/moe.py`，行号指这个提交：

- `get_topk` 不走强制路由时的分派（2618–2669 行）：
  - 哈希路由：`jnp.take_along_axis(pre_bias_logits, top_k_indices, axis=-1)`（2638 行）；
  - `_uses_deepseek_routing(model_name, decoder_block)`（2640 行）为真：进 `deepseek_routing`。判断条件（1100–1105 行）是 `model_name` 以 `deepseek3`、`deepseek4`、`kimi-k2`、`ming`、`hy4`、`kimi-k3` 开头（`common/common_types.py` 的 `DEEPSEEK_V3_ROUTING_MODEL_PREFIXES`），或 `decoder_block` 是 GLM5；
  - Gemma 4：`take_along_axis(router_probs, ...)`；
  - 其余（2660–2669 行）：默认 `jax.lax.top_k(gate_logits, k)` 直接出权重。
- `deepseek_routing`（2758–2791 行）默认分支是 `top_k_weights = jnp.take_along_axis(pre_bias_logits, top_k_indices, axis=-1)`（2790 行），开关打开才用 dense VJP（2787–2788 行）。
- `take_along_axis` 的反向是按整数下标的 scatter-add；`lax.top_k` 的 JVP（jax 0.12.1 `lax.py` 的 `_top_k_jvp`）用输出的下标 `k_idxs` 对切线做 gather。**两者都按整数下标定位，不比浮点值。**
- `deepseek_batchsplit.py`（1887–1891 行）、`deepseek_batchsplit_fp8.py`（863–867 行）里另写的 DeepSeek 路由同样是 `take_along_axis`。
- `_top_2_in_group_sum`（536–578 行）里有 `jnp.max(jnp.where(lane == argmax_1, -inf, ...))`，同样是靠 max 求导的写法；但它只用来挑**专家组**，结果经 `lax.top_k` 只取下标、再 `one_hot` 成掩码，梯度不从这里走，不受影响。

逐个模型（model 配置是 `src/maxtext/configs/models/` 下的同名 yml；路由分支看 `model_name` 和 `decoder_block`）：

| 模型 | `decoder_block` | 走哪条 | 默认取权重 | 反向怎么定位 | 受影响 |
|---|---|---|---|---|---|
| DeepSeek V3（`deepseek3-671b`） | `deepseek` | `deepseek_routing`（`model_name` 前缀 `deepseek3`） | `take_along_axis` | 整数下标 scatter-add | 否 |
| Kimi K2（`kimi-k2-1t`） | `deepseek` | 同上（前缀 `kimi-k2`） | 同上 | 同上 | 否 |
| GLM5（`glm5.*`） | GLM5 | 同上（按 `decoder_block`） | 同上 | 同上 | 否 |
| Qwen3 MoE（`qwen3-30b-a3b` 等） | `qwen3_moe` | 默认 `lax.top_k` | top-k 的值 | 整数下标 gather | 否 |
| Mixtral（`mixtral-8x7b`） | `mixtral` | 同上 | 同上 | 同上 | 否 |
| Llama4（`llama4-17b-16e`） | `llama4` | 同上 | 同上 | 同上 | 否 |
| GPT-OSS（`gpt-oss-20b`） | `gpt_oss` | 同上 | 同上 | 同上 | 路由否；见下 |

GPT-OSS 另有一处**同类**写法，不在路由里：专家 FFN 激活前的 `jnp.clip(layer_w0, max=limit)`、`jnp.clip(layer_w1, -limit, limit)`（`apply_ffn_activation`，2797–2801 行）。`jnp.clip` 由 `maximum` / `minimum` 组成，它们的导数（jax `_balanced_eq`）同样是「输入 == 前向答案」才给梯度。如果 XLA 把产生 `layer_w0` 的计算克隆、融合体又不同，这里也会丢梯度。这次**没有**在 GPT-OSS 的编译产物里查过，是否真会发生不知道；要查就用下面的 lint。

上游还有一个相关但不同的问题：默认 `moe_routing_maps: 'remat'` 时反向会重跑 `top_k`，近并列的 token 可能选到和前向不同的专家（挑选是整数，问题在重算的输入不逐位相同）。见[案例 05](05-full-remat-routing-reselect.md)。

### `maxtext`：fork 自己引入

- `git log -S'jnp.max(jnp.where(selected, pre_bias_logits'` 在全部分支的历史里只找到一个提交：`48eb8d07a`「Add Hunyuan V4 text and vision-language model support」（2026-11-09）。它把 `deepseek_routing` 默认分支的 `jnp.take_along_axis(...)` 换成了写法 ②。上游从没有过这行。
- 开关 `router_topk_matmul_vjp` 和 dense VJP 是 `68ac1b52a`（2026-09-25）从上游 `8dee22d64` 带过来的，默认 `false`（`configs/base.yml`）。
- 现在带这个写法的分支（核过的）：`main`（`fb04ddf26`，`moe.py` 3125–3127 行），以及两个混元 4 开发分支（在提交 `d4441eae4` 的 2081–2082 行、`afeae81c0` 的 2363–2364 行核过）；含 `48eb8d07a` 的远端分支共 47 个。`hunyuan`（`5d1b0e95a`）不含，那里还是 `take_along_axis`。
- fork `main` 上走 `deepseek_routing` 的条件（`_uses_deepseek_routing`，1400–1405 行）比上游多了 `_uses_hunyuan_routing`（`model_name` 以 `hunyuan3` 开头，或 `decoder_block` 是 HUNYUAN4）。所以在 fork `main` 上，**混元 3、混元 4，以及 DeepSeek V3 / V4、Kimi K2 / K3、Ming、GLM5，默认配置下都用写法 ②**；Qwen3 MoE、Mixtral、Llama4、GPT-OSS 走 `lax.top_k`，不受影响。

### 我们的程序查了什么

**生产尺寸的离线编译产物。** 两个独立判据各扫了一遍全部带 dump 的训练步程序：

| 判据 | 份数 | 中招 | 说明 |
|---|---|---|---|
| HLO lint（[`float_compare_lint.py`](../analysis/float_compare_lint.py)） | 1222 | 33 份 ERROR，0 份 WARN | 全部 8976 个浮点 EQ / NE 掩码位置 |
| 浮点比较普查（所有方向，同一份数据的判断用「生产者是否同源」） | 1218（去重） | 54 份可疑，其中 33 份是这个问题 | 另外 21 份是别的写法，逐个看过：12 份数学上无害、1 份比较器误报、7 份是与路由无关的其他写法（不在本案例范围）、1 份旧程序没深追 |

- 两个判据在 1222 份里 1220 份结论一致；不一致的 2 份是旧实验，lint 判干净、另一个判据误报（推断，没有上卡验证）。
- 33 份中招的全是**参照格和旧实验**：32K 的 KD 程序族 11 份、早期实验程序 20 份、两份其他实验版。中招位置都是同一层路由的 max 梯度。
- **推荐配置全部没中**：内部实践（不在公开版内）各尺寸、各长度的推荐格和真值格都在里面。开了开关的程序里浮点相等掩码整个消失。
- 这些配置本身**都没开**修复开关。它们现在干净，只是因为那次编译 XLA 恰好没把 logits 融合克隆开。

**janus 存档的训练步程序。** 运行目录和自动回归工作目录里存了优化后 HLO 的全部 161 份（混元 3 截 4 层 57 份、混元 4 mini 104 份；另一项内部实践的 4 份不在公开版内），用 lint 扫：**0 份 ERROR，0 份 WARN**（[`results/case18-float-compare-lint-janus-archive.json`](../results/case18-float-compare-lint-janus-archive.json)）。其中 132 份确实带有形如路由 max 反向的浮点相等掩码（反向里、融合体带 −inf 选择），两边都来自同一份数据。

### 怎么自查自己的程序

1. **看代码。** 在你用的 MaxText 里搜：

   ```bash
   grep -n "jnp.max(jnp.where(selected" src/maxtext/layers/moe.py
   grep -n "^router_topk_matmul_vjp" src/maxtext/configs/base.yml
   ```

   有这行、开关是 `false`、模型走 `deepseek_routing`，就有风险。最省事的是直接开 `router_topk_matmul_vjp=true`。
2. **扫编译产物。** 训练加 `XLA_DUMP=1`（janus 运行目录 `hlo/` 下就有），或者自己加 `--xla_dump_to=<目录> --xla_dump_hlo_as_text`，然后：

   ```bash
   python models/hunyuan4/analysis/float_compare_lint.py <运行目录>/hlo/train_step.after_optimizations.txt
   python models/hunyuan4/analysis/float_compare_lint.py <AOT 输出目录>            # 自动找 xla/*jit_train_step*after_optimizations.txt
   python models/hunyuan4/analysis/float_compare_lint.py <目录> --json lint.jsonl --quiet
   ```

   - 判据：对每个浮点 EQ / NE 比较，两边各自往上追，若碰到同一颗计算的**两个不同实例**（一个是原融合，一个是 `.remat` / `.clone` 克隆），记一条。克隆里有归约 / 矩阵乘 / 卷积 / 不透明调用、且融合体不同 → **ERROR**（值不保证逐位相同）；融合体相同（纯重算），或只有逐元素运算但读的生产者不同 → WARN；只有逐元素运算且读同一个生产者 → INFO（逐位相同，默认不打印）。
   - 退出码：有 ERROR 为 1，`--strict` 时有 WARN 为 2。可以接在离线编译之后、上卡之前：ERROR 就不上卡。
   - 开销：生产尺寸约 90 MB 的模块平均 1.6 s，最长 3.5 s，内存 < 250 MB。
   - 自检：在 KD 程序上报 1 条 ERROR，位置就是第 4 节那颗融合；对照程序 0 条；开了开关的程序 0 个比较位置。
3. **逐叶对比，不要只看总梯度范数。** 怀疑某个改动改了梯度时，比第 0 步逐叶（或逐层）梯度，看第一处不同在哪、是不是「整体缩小 + 噪声」的形状。这次总范数只差 9e-6。

lint 的局限：

- 只认 XLA 起名带 `.remat` / `.clone` 的克隆。JAX 层的重算（`jax.checkpoint` 存下答案、反向重算比较值）不带这种名字，跨 while 循环边界（答案从循环参数进来）也追不过去，这两种会漏。
- 只查 EQ / NE。`--all-directions` 能查 `<` / `>`，但大小比较在并列处翻转多数是良性的，噪声会大。
- 是结构判断，不是数值证明：ERROR 表示「不保证逐位相同」。

## 防范

1. **梯度里不靠浮点相等定位。** 前向已经知道下标时，反向就按下标走：用 `take_along_axis`、gather，或者像 `take_along_last_axis_dense_vjp` 那样自定义反向、只比较整数。`max` / `min` / `clip` / `maximum` 的自动求导、`max(where(onehot))` 这类「用选择代替索引」的写法，前向省事，反向都依赖「两次计算逐位相同」，而 XLA 不保证这一点。
2. **编译后 lint。** 离线编译完先跑 `float_compare_lint.py`，有 ERROR 不上卡。参照程序也要过：这次出错的恰好是拿来当参照的那份程序。
3. **逐叶对比，不看总量。** 总梯度范数和主干总相对 L2 都会把一叶 5% 的错摊薄到看不出来。逐叶看，并且看差值的**形状**：相干缩小是丢了贡献，随机方向的末位差才是舍入。

## 拿不准的

- 克隆为什么算出不同的值：没有读到编译器内部源码，只有「原融合窗口 416 行、克隆 410 行」这个观测，加上 A/B 反推（修掉相等比较后差消失；只进乘法的那一支剩下末位差）。逐元素的值没有直接比过。
- 「约 5% 的槽位被丢」是按 gate 的 0.948 倍反推的，假设被丢的槽位随机分布。
- XLA 什么时候会克隆路由 logits 的融合，没有规律可循：这次只在 32K 的 KD 程序里出现，同一对程序换到 64K 以上就没有。
- GPT-OSS 的 `clip` 是否会被同样打断，没在编译产物里查过。
- 开关的显存代价：实测几乎不变，另一批离线估算里有一份 128K 配置涨了 2.06 GiB，原因没查。

## 这次排查用到的 janus 能力

| 能力 | 在本案例中的作用 |
|---|---|
| 第 0 步逐叶对比（优化器状态） | 总范数只差 9e-6 时找到第一处不同的叶，并看出「相干缩小」的形状 |
| 读最终 HLO、按数据流往上追 | 看到比较的两边来自原融合和它的克隆 |
| 只差一个开关的上卡 A/B | 坐实「按浮点相等定位」就是原因 |
| 离线编译 + 编译产物扫描（`float_compare_lint.py`） | 不上卡就查完 1222 份生产尺寸程序和 161 份 janus 存档程序的影响 |
| CPU 上照 HLO 结构写最小复现（`router_max_jvp_repro.py`） | 不依赖 TPU，把机理讲清楚并留成单测 |
