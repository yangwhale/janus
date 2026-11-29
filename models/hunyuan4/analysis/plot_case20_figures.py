"""混元 4 案例 20（专家维切 FSDP 后参数被随机写坏）的两张图。

图 1 case20-timeline.png：示意图，不是实测时间线；画的是排查中途提出、后来被否掉的候选机理（案例第 12–14 节）。上半是「本机还在读、对端提前写」：本机的 Newton–Schulz 中间量
      在调度第 t 位死掉，3 个时刻后同一段地址分给 SparseCore all-gather 的输出缓冲；对端先跑到这条 all-gather，
      在本机还在读中间量时就往这段地址写。下半是反方向：中间量放在输出缓冲刚死的地址上，对端的写来晚了。
      时刻差（3 / 8）取自案例第 10 节的缓冲分配读数，只用来标位置。
图 3 case20-smem-handoff.png：真正的机理示意（案例第 15 节）。同一颗 TensorCore 里，一条 4 输出的 fusion 把每专家范数
      写进 SMEM、把 Σg² 写回 HBM，两个 DMA 共用一个完成信号，分两次等待，栅栏只在第一次等待之后；HBM 那份先完成时，
      下一条 fusion 的标量读越过第二次等待，读到旧范数。横轴是示意的先后，不是实测时刻。
图 2 case20-pairs.png：每个变体两条更新链上的配对数（离线最终程序）和上卡结果，数据 results/case20-mef-race-pairs.json。

用法：
    python models/hunyuan4/analysis/plot_case20_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "case20-mef-race-pairs.json"
OUT = HERE.parent / "cases" / "figures"

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_NS = "#2a78d6"  # 本机 NS 中间量
C_AG = "#eb6834"  # SC all-gather 输出缓冲 / 对端写入
C_OK = "#1baf7a"
C_INK = "0.15"
C_MUTED = "0.45"


def _bar(ax, x0, x1, y, h, color, text, tx=None):
    ax.add_patch(Rectangle((x0, y), x1 - x0, h, facecolor=color, edgecolor="white", linewidth=2))
    ax.text((x0 + x1) / 2 if tx is None else tx, y + h / 2, text, ha="center", va="center", fontsize=9.5, color="white")


def fig_timeline():
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2))
    for ax in axes:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 10)
        ax.axis("off")

    # 上：对端提前写
    ax = axes[0]
    ax.set_title("① 对端提前写：本机中间量刚死 3 个时刻，地址就分给了 SC all-gather 的输出", fontsize=11, loc="left")
    ax.text(0, 8.6, "本机同一段地址", fontsize=9.5, color=C_INK)
    _bar(ax, 6, 52, 6.0, 1.8, C_NS, "NS 中间量（bf16[2,768,2816]）在读", tx=23)
    _bar(ax, 58, 96, 6.0, 1.8, C_AG, "SC all-gather 输出缓冲（本机视角）")
    ax.annotate("", xy=(58, 5.6), xytext=(52, 5.6), arrowprops=dict(arrowstyle="<->", color=C_MUTED))
    ax.text(55, 4.9, "3 个时刻", ha="center", fontsize=9, color=C_MUTED)
    ax.text(0, 3.2, "对端（跑得快一点）", fontsize=9.5, color=C_INK)
    _bar(ax, 30, 70, 1.0, 1.8, C_AG, "对端到达同一条 SC all-gather")
    ax.add_patch(FancyArrowPatch((38, 2.9), (44, 5.95), arrowstyle="-|>", mutation_scale=14, color=C_AG, linewidth=2))
    ax.add_patch(Rectangle((40, 6.0), 12, 1.8, facecolor="none", edgecolor="#c0392b", linewidth=2, hatch="///"))
    ax.text(46, 8.3, "被写坏", ha="center", fontsize=10, color="#c0392b")
    ax.text(72, 3.5, "编译器只按本机活区间复用缓冲，\n不知道对端什么时候写", fontsize=9, color=C_MUTED)

    # 下：对端来晚
    ax = axes[1]
    ax.set_title("② 对端来晚：中间量放在 SC all-gather 输出刚死几个时刻的地址上", fontsize=11, loc="left")
    ax.text(0, 8.6, "本机同一段地址", fontsize=9.5, color=C_INK)
    _bar(ax, 4, 40, 6.0, 1.8, C_AG, "SC all-gather 输出缓冲（本机视角）")
    _bar(ax, 48, 94, 6.0, 1.8, C_NS, "NS 中间量在写 / 读", tx=78)
    ax.annotate("", xy=(48, 5.6), xytext=(40, 5.6), arrowprops=dict(arrowstyle="<->", color=C_MUTED))
    ax.text(44, 4.9, "8 个时刻", ha="center", fontsize=9, color=C_MUTED)
    ax.text(0, 3.2, "对端（落后一点）", fontsize=9.5, color=C_INK)
    _bar(ax, 22, 62, 1.0, 1.8, C_AG, "对端的数据这时才送到")
    ax.add_patch(FancyArrowPatch((56, 2.9), (54, 5.95), arrowstyle="-|>", mutation_scale=14, color=C_AG, linewidth=2))
    ax.add_patch(Rectangle((48, 6.0), 14, 1.8, facecolor="none", edgecolor="#c0392b", linewidth=2, hatch="///"))
    ax.text(55, 8.3, "被写坏", ha="center", fontsize=10, color="#c0392b")
    ax.text(68, 3.5, "示意：横轴是本机的调度先后，\n不是实测时刻", fontsize=9, color=C_MUTED)

    fig.suptitle(
        "示意：排查中途提出、后来被否掉的候选机理（见案例第 12–14 节）",
        fontsize=10,
        color=C_MUTED,
        x=0.99,
        ha="right",
    )
    fig.tight_layout()
    fig.savefig(OUT / "case20-timeline.png", dpi=150)
    plt.close(fig)


OUTCOME_TXT = {
    "bad": ("坏（NaN）", "#c0392b"),
    "diverge": ("不 NaN 但分叉", "#d68910"),
    "ok": ("未触发", C_OK),
    "ok_bitwise": ("未触发，复跑逐位", C_OK),
}


def fig_pairs(d):
    vs = d["variants"]
    n = len(vs)
    fig, ax = plt.subplots(figsize=(10, 0.48 * n + 1.4))
    ys = list(range(n))[::-1]
    for y, v in zip(ys, vs):
        a, b = v["pairs"]
        ax.barh(y + 0.17, a, height=0.32, color=C_NS, edgecolor="white", linewidth=2)
        ax.barh(y - 0.17, b, height=0.32, color=C_AG, edgecolor="white", linewidth=2)
        ax.text(-0.25, y, v["label"], ha="right", va="center", fontsize=9.5, color=C_INK)
        txt, col = OUTCOME_TXT[v["outcome"]]
        ax.text(9.3, y, f"{a} / {b}", ha="right", va="center", fontsize=9.5, color=C_INK)
        ax.text(9.6, y, txt, ha="left", va="center", fontsize=9.5, color=col, fontweight="bold")
        if v["key"] in ("pl", "xu"):
            ax.axhspan(y - 0.45, y + 0.45, color="0.93", zorder=-1)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([])
    ax.set_xticks(range(0, 9))
    ax.set_xlabel(
        "配对数（输出缓冲在中间量死后 ≤10 个调度时刻内占用同址）。检测手段，配对为 0 不等于安全", fontsize=9.5
    )
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="0.9")
    ax.set_axisbelow(True)
    handles = [Rectangle((0, 0), 1, 1, color=C_NS), Rectangle((0, 0), 1, 1, color=C_AG)]
    ax.legend(
        handles,
        ["MTP 层 wi_1 链", "第 33 层 wo 链"],
        loc="lower right",
        bbox_to_anchor=(0.72, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    ax.text(9.3, n - 0.35, "两链", ha="right", fontsize=9, color=C_MUTED)
    ax.text(9.6, n - 0.35, "上卡结果", ha="left", fontsize=9, color=C_MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "case20-pairs.png", dpi=150)
    plt.close(fig)


def fig_smem():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 11)
    ax.axis("off")
    ax.set_title("同一颗 TensorCore：两个输出 DMA 共用一个完成信号，栅栏只跟在第一次等待后面", fontsize=11, loc="left")
    lanes = [
        (9.0, "DMA → HBM（Σg²，16 块）"),
        (7.2, "DMA → SMEM（每专家范数 f32[2]，16 块）"),
        (5.0, "向量侧"),
        (2.6, "标量侧"),
    ]
    for y, t in lanes:
        ax.text(0, y + 0.45, t, fontsize=9.5, color=C_INK)
    _bar(ax, 30, 44, 8.6, 0.9, C_AG, "先完成")
    _bar(ax, 30, 70, 6.8, 0.9, C_NS, "还在途中", tx=50)
    # 向量侧：两次 wait 与栅栏
    for x0, x1, t, col in [(44, 50, "等待 ①", C_MUTED), (50, 53, "栅栏", "#c0392b"), (53, 70, "等待 ②", C_MUTED)]:
        ax.add_patch(Rectangle((x0, 4.6), x1 - x0, 0.9, facecolor=col, edgecolor="white", linewidth=2))
        ax.text((x0 + x1) / 2, 5.05, t, ha="center", va="center", fontsize=9, color="white")
    ax.text(44, 4.0, "① 放行的是先完成的 HBM 那份", fontsize=8.5, color=C_MUTED)
    # 标量侧：下一条 fusion 的读
    _bar(ax, 54, 80, 2.2, 0.9, C_AG, "下一条 fusion：标量读范数")
    ax.add_patch(
        FancyArrowPatch((60, 3.15), (60, 6.75), arrowstyle="-|>", mutation_scale=14, color="#c0392b", linewidth=2)
    )
    ax.text(62, 3.6, "越过等待 ②，SMEM 还没写好 → 读到旧范数", fontsize=9, color="#c0392b")
    ax.text(
        0,
        0.6,
        "等待只卡向量侧；栅栏让标量侧等向量侧排空。修好的写法：所有等待之后再放栅栏；"
        "或者不把小标量跨指令放进 SMEM（本案的修法）",
        fontsize=8.8,
        color=C_MUTED,
    )
    fig.tight_layout()
    fig.savefig(OUT / "case20-smem-handoff.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads(RES.read_text(encoding="utf-8"))
    fig_timeline()
    fig_pairs(d)
    fig_smem()


if __name__ == "__main__":
    main()
