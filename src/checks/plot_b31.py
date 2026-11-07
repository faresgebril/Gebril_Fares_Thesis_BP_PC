# B31 figures: base training curves and discovery results.
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "phase9_cifar10" / "B31_corrected_multiseed"
B30T = ROOT / "results" / "phase9_cifar10" / "B30_pc_bias_fix_and_lr_budget" / "tuning"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
PC, BP = "#2f6fb3", "#d9822b"
SEEDS = ("s99", "s7", "s42", "s123")
MARK = {"s99": "o", "s7": "s", "s42": "^", "s123": "D"}


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)


def log_of(run, method, seed):
    if seed == "s99":
        lr = {"pc": 0.0001, "bp": 0.003}[method]
        return json.loads((B30T / f"{method}_s99_lr{lr}.json").read_text())
    return json.loads((run / "bases" / f"{method}_{seed}_training.json").read_text())


def bases(run):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for seed in SEEDS:
        for method, col in (("pc", PC), ("bp", BP)):
            ep = log_of(run, method, seed)["epochs_log"]
            x = [r["epoch"] for r in ep]
            lab = f"{method.upper()} {seed}" + (" (tuning seed)" if seed == "s99" else "")
            axes[0].plot(x, [100 * r["familiar_dev_accuracy"] for r in ep], color=col, marker=MARK[seed], ms=4, lw=1.5, label=lab)
            axes[1].plot(x, [r.get("feature_mean_sq_norm", float("nan")) for r in ep], color=col, marker=MARK[seed], ms=4, lw=1.5)
    axes[0].set_ylabel("Familiar-dev accuracy (%), n = 1,250")
    axes[1].set_ylabel("Mean squared norm of conv2 features (log)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Epoch (PC lr 0.0001 with exact conv-bias step; BP lr 0.003)")
        ax.set_xticks([1, 5, 10, 15, 20])
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.suptitle("B31 stage 1: corrected bases, four seeds, 20 epochs", x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"b31_bases.{ext}", dpi=150)


def discovery(run):
    m = json.loads((run / "evaluation" / "metrics.json").read_text())
    cells = (("PP", PC, "PC pipeline (PP)"), ("BB", BP, "BP pipeline (BB)"), ("BP-pcrule", "#8a6d3b", "BP base, PC rule"), ("PC-bprule", "#6b8fb3", "PC base, BP rule"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, tag, title in ((axes[0], "c0", "Original outputs (offset 0)"), (axes[1], "cstar", "Shared retention calibration (offset c*, 2-pp target on calibration split)")):
        for cell, col, lab in cells:
            first = True
            for seed in SEEDS:
                r = m["results_dev"][seed][cell][tag]
                if r is None:
                    continue
                ax.scatter(r["familiar_drop_pp"], 100 * r["identification"], color=col, marker=MARK[seed], s=45,
                           label=lab if first else None, edgecolor="white", linewidth=0.6, zorder=3)
                first = False
        ax.axvline(2.0, color=MUTED, ls="--", lw=1)
        ax.text(2.1, ax.get_ylim()[1] if False else 0.5, "2-pp limit", color=MUTED, fontsize=8)
        ax.set_xlabel("Familiar-dev accuracy lost after discovery (pp, vs own base)")
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        style(ax)
    axes[0].set_ylabel("All-ten identification on dev held-out (%), n = 12,500")
    for seed in SEEDS:
        axes[1].scatter([], [], color=MUTED, marker=MARK[seed], label=seed + (" (tuning)" if seed == "s99" else ""))
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=8)
    fig.suptitle("B31 stage 2: identification vs familiar loss, dev data only", x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"b31_discovery.{ext}", dpi=150)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    for w in (sys.argv[2:] or ["bases", "discovery"]):
        globals()[w](run)
    print("figures written")
