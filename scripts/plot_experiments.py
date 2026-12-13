#!/usr/bin/env python3
"""Render the three experiment figures from the committed CSV/JSON (no simulation)."""

from __future__ import annotations

import csv
import json
from math import isclose
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

DOCS = Path(__file__).resolve().parents[1] / "docs"
BENCH = DOCS / "benchmarks"
BLUE, TEAL, RUST = "#355f86", "#087669", "#ad4934"


def report(name):
    return json.loads((BENCH / f"piper-act-{name}.json").read_text(encoding="utf-8"))


def figure(title, height):
    fig = Figure(figsize=(8.4, height), constrained_layout=True)
    FigureCanvasAgg(fig)
    fig.suptitle(title, fontsize=16, fontweight="bold")
    return fig


def grid(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#dce3e7", linewidth=0.8)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)


def paired_bars(title, groups, series):
    fig = figure(title, 3.4)
    ax = fig.subplots()
    grid(ax, "x")
    for offset, (name, color, values, labels) in zip(
        (-0.17, 0.17), series, strict=True
    ):
        centers = [i + offset for i in range(len(groups))]
        bars = ax.barh(centers, values, height=0.29, color=color, label=name)
        ax.bar_label(bars, labels=labels, padding=5, fontsize=11)
        for y, value in zip(centers, values, strict=True):
            if value == 0:
                ax.plot(0, y, "|", color=color, markersize=12, clip_on=False)
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(loc="upper right")
    return fig


def versions():
    reports = [
        report("v6"),
        report("v7-seeds80-99"),
        report("v7-finalists-seeds100-119"),
    ]
    names = ["v6 初测", "v7 基线", "v7 调优后"]
    roles = ["当时未见", "选参集", "独立测试"]
    groups = []
    for name, role, data in zip(names, roles, reports, strict=True):
        start = data["seed_start"]
        end = start + data["episodes_per_mode"] - 1
        groups.append(f"{name}\n种子 {start}–{end} · {role}")
    series = []
    for mode, name, color in [
        ("open_loop", "动作队列", BLUE),
        ("temporal_ensemble", "逐步融合", TEAL),
    ]:
        rows = [d[mode] for d in reports]
        rates = [100 * r["success_rate"] for r in rows]
        labels = [
            f"{v:.0f}% ({r['successes']}/{r['episodes']})"
            for v, r in zip(rates, rows, strict=True)
        ]
        series.append((name, color, rates, labels))
    return paired_bars("换到各自的测试起点，Piper 能放好几次？", groups, series)


def queues():
    steps = [10, 15, 25, 35, 50]
    rows = [report(f"v7-queue{n}-seeds80-99")["open_loop"] for n in steps[:-1]]
    rows.append(report("v7-seeds80-99")["open_loop"])
    rates = [100 * row["success_rate"] for row in rows]
    fig = figure("多久重新看一次画面？  v7 队列 · 同一批种子 80–99", 3.9)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.25]})
    grid(left, "y")
    left.set_title("成功率", loc="left")
    left.plot(steps, rates, "o-", color=TEAL, linewidth=2.3)
    for n, rate in zip(steps, rates, strict=True):
        left.annotate(
            f"{rate:.0f}%",
            (n, rate),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=TEAL,
        )
    left.set(xlim=(6, 54), ylim=(0, 100), xlabel="队列执行步数")
    left.set_xticks(steps)
    left.set_yticks([0, 25, 50, 75, 100])
    left.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))

    grid(right, "x")
    right.set_title("失败在哪一步（回合数）", loc="left")
    offsets = [0] * len(steps)
    for key, label, color, ink in [
        ("grasp_miss", "没抓住", RUST, "white"),
        ("lift_miss", "没抬起来", "#efbc65", "#30271b"),
        ("place_error", "放偏了", BLUE, "white"),
        ("slip", "没放稳", "#84678a", "white"),
    ]:
        counts = [r["failure_reasons"].get(key, 0) for r in rows]
        bars = right.barh(
            range(len(steps)),
            counts,
            left=offsets,
            height=0.64,
            color=color,
            label=label if any(counts) else f"{label}（均为 0）",
        )
        right.bar_label(
            bars,
            labels=[str(k) if k else "" for k in counts],
            label_type="center",
            color=ink,
            fontsize=10,
        )
        offsets = [i + k for i, k in zip(offsets, counts, strict=True)]
    assert all(
        f + r["successes"] == r["episodes"] for f, r in zip(offsets, rows, strict=True)
    )
    right.set_yticks(range(len(steps)), [f"{n} 步" for n in steps])
    right.invert_yaxis()
    right.set_xlim(0, max(r["episodes"] for r in rows))
    right.set_xticks([0, 5, 10, 15, 20])
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
    return fig


def diagnosis():
    with (BENCH / "piper-act-v6-seen-offline.csv").open(encoding="utf-8") as f:
        rows = {
            r["phase"]: r
            for r in csv.DictReader(f)
            if r["scope"] == "0-4" and r["mode"] == "wrap_te"
        }
    total = rows.pop("all")
    frames = [0, 0, 0]
    error = [0.0, 0.0, 0.0]
    for phase, row in rows.items():
        group = {"close": 0, "lift": 1}.get(phase, 2)
        n = int(row["n"])
        frames[group] += n
        # MSE is averaged over the same seven actions; their factor cancels in shares.
        error[group] += n * float(row["mse"])
    assert sum(frames) == int(total["n"])
    assert isclose(sum(error) / sum(frames), float(total["mse"]))
    series = []
    for name, color, values in [
        ("专家帧数占比", BLUE, frames),
        ("动作平方误差占比", RUST, error),
    ]:
        shares = [100 * v / sum(values) for v in values]
        series.append((name, color, shares, [f"{p:.1f}%" for p in shares]))
    return paired_bars(
        f"v6 的 {sum(frames)} 帧里，时间花在哪，误差又在哪？",
        ["闭爪等待", "抬升", "其他阶段"],
        series,
    )


def main():
    available = {font.name for font in font_manager.fontManager.ttflist}
    choices = (
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK JP",
    )
    font = next((name for name in choices if name in available), None)
    if not font:
        raise SystemExit(
            "Install a Chinese font such as Noto Sans CJK to render these figures."
        )
    with mpl.rc_context(
        {
            "font.family": font,
            "font.size": 11,
            "text.color": "#203341",
            "axes.labelcolor": "#203341",
            "legend.frameon": False,
        }
    ):
        for name, plot in [
            ("act-versions", versions),
            ("act-queue", queues),
            ("act-v6-diagnosis", diagnosis),
        ]:
            path = DOCS / "assets" / f"{name}.png"
            plot().savefig(path, dpi=150, facecolor="white")
            print(path.relative_to(DOCS.parent))


if __name__ == "__main__":
    main()
