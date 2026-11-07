# B28 figures: cell differences and the decomposition.
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = ("s99", "s7", "s42", "s123")
PC, BP = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ORDER = ["pipeline BB - PP", "rule on PC base: PC-bprule - PP", "rule on BP base: BB - BP-pcrule", "base under PC rule: BP-pcrule - PP",
         "base under BP rule: BB - PC-bprule", "gate on PC base: PC-bprule - PC-bppool", "gate on BP base: BB - BP-pcpool",
         "features, PC pool: BP-pcpool - PC-bprule", "features, BP pool: BB - PC-bppool"]
LABELS = {"pipeline BB - PP": "Whole pipeline (BP − PC)", "rule on PC base: PC-bprule - PP": "Rule, on PC base",
          "rule on BP base: BB - BP-pcrule": "Rule, on BP base", "base under PC rule: BP-pcrule - PP": "Base, under PC rule",
          "base under BP rule: BB - PC-bprule": "Base, under BP rule", "gate on PC base: PC-bprule - PC-bppool": "Gate (pool), on PC base",
          "gate on BP base: BB - BP-pcpool": "Gate (pool), on BP base", "features, PC pool: BP-pcpool - PC-bprule": "Features, PC pool fixed",
          "features, BP pool: BB - PC-bppool": "Features, BP pool fixed"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, pc, bp, title, ylabel, ylim):
    x = np.arange(len(SEEDS))
    w = 0.36
    for off, vals, col, lab in ((-w / 2 - 0.01, pc, PC, "PC"), (w / 2 + 0.01, bp, BP, "BP")):
        ax.bar(x + off, vals, w, color=col, label=lab)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + (ylim[1] - ylim[0]) * 0.012, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, [s.replace("s", "seed ") for s in SEEDS])
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    style(ax)


def main(run_dir):
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "evaluation" / "metrics.json").read_text())
    det, res = m["detection"], m["results"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    bars(axes[0], [100 * det[s]["pcbase_pcscore"]["auroc"] for s in SEEDS], [100 * det[s]["bpbase_bpscore"]["auroc"] for s in SEEDS],
         "(a) Novelty detection, own gate", "AUROC (%), familiar test vs held-out unseen", (80, 100))
    bars(axes[1], [100 * res[s]["PP"]["identification"] for s in SEEDS], [100 * res[s]["BB"]["identification"] for s in SEEDS],
         "(b) Unseen-category identification", "All-ten identification (%), n = 14,702", (0, 80))
    bars(axes[2], [100 * res[s]["PP"]["familiar_accuracy"] for s in SEEDS], [100 * res[s]["BB"]["familiar_accuracy"] for s in SEEDS],
         "(c) Familiar accuracy after discovery", "Familiar test accuracy (%), n = 1,530", (90, 100))
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(run_dir / "evaluation" / "b28_comparison.png", dpi=200)
    fig.savefig(run_dir / "evaluation" / "b28_comparison.pdf")
    plt.close(fig)

    summ = m["seed_summary"]
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    names = [n for n in ORDER if n in summ]
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        r = summ[n]["identification"]
        sign = -1.0 if n == "gate on PC base: PC-bprule - PC-bppool" else 1.0
        vals = [sign * r["per_seed_pp"][s] for s in SEEDS]
        ax.scatter(vals, [yi] * len(vals), s=22, color=MUTED, alpha=0.6, zorder=2)
        lo, hi = sorted(sign * v for v in r["seed_mean"]["t95"])
        ax.plot([lo, hi], [yi, yi], color=INK, linewidth=2, zorder=3)
        ax.scatter([sign * r["seed_mean"]["mean"]], [yi], s=46, color=INK, zorder=4)
    ax.axvspan(-1, 1, color=GRID, alpha=0.7, zorder=0)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(y, [LABELS[n] for n in names])
    ax.set_xlabel("Difference in all-ten identification, BP side minus PC side (pp)", color=INK, fontsize=9)
    ax.set_title("Where the BP − PC difference comes from", color=INK, fontsize=10, loc="left")
    style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.savefig(run_dir / "evaluation" / "b28_decomposition.png", dpi=200)
    fig.savefig(run_dir / "evaluation" / "b28_decomposition.pdf")
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main(sys.argv[1])
