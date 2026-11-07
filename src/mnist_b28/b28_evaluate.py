# B28 evaluation: all ten outputs compete; per-seed differences between cells; detection differences.
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

import adaptation_data as ad
from mnist_b24 import b24_frozen_states as b24
from mnist_b28.b28_bp_base import B24_RUN, BOOT, BOOT_SEED, CELLS, COMPARISONS, K_GRAPH, SEEDS, base_path, load_model, save_json
from mnist_b28.b28_detection import detection, load_scores, pool_mask
from mnist_b28.b28_discovery import conv2_features


# --- Winners and scores ---
# Winner over all ten outputs (held-out, familiar) and over outputs 5–9 only (restricted)
@torch.no_grad()
def winners(model, data):
    sh = ad.forward_scores(model, data["held_x"])
    sf = ad.forward_scores(model, data["fam_x"])
    return sh.argmax(1).numpy(), sf.argmax(1).numpy(), sh[:, 5:].argmax(1).numpy()


# Identification: Hungarian matching of digits 5–9 to outputs 5–9 on the all-ten winner table
def ident_from(hw, digits):
    mat = np.bincount(digits * 10 + hw, minlength=50).reshape(5, 10)
    r, c = linear_sum_assignment(-mat[:, 5:])
    return mat, {int(i + 5): int(j + 5) for i, j in zip(r, c)}, int(mat[:, 5:][r, c].sum())


def restricted_from(rw, digits):
    rm = np.bincount(digits * 5 + rw, minlength=25).reshape(5, 5)
    r, c = linear_sum_assignment(-rm)
    return int(rm[r, c].sum())


def separated(mat):
    po = {d: int(np.argmax(mat[d - 5])) for d in range(5, 10)}
    pd = {k: int(np.argmax(mat[:, k]) + 5) for k in range(5, 10) if mat[:, k].sum() > 0}
    return [d for d in range(5, 10) if po[d] >= 5 and pd.get(po[d]) == d]


def summarise(hw, fw, rw, held_y, fam_y, base_fam_correct):
    digits = held_y - 5
    mat, match, ident = ident_from(hw, digits)
    nh, nf = len(held_y), len(fam_y)
    fam_correct = int((fw == fam_y).sum())
    new = mat[:, 5:]
    conc = float(new.sum(0).max() / max(new.sum(), 1))
    return {"identified": ident, "identification": ident / nh, "per_digit_identified": {str(d): int(mat[d - 5, match[d]]) for d in range(5, 10)},
            "matching": match, "familiar_correct": fam_correct, "familiar_accuracy": fam_correct / nf,
            "base_familiar_correct": base_fam_correct, "familiar_drop_pp": 100 * (base_fam_correct - fam_correct) / nf,
            "familiar_preserved_2pp": 100 * (base_fam_correct - fam_correct) / nf <= 2.0,
            "restricted_grouping": restricted_from(rw, digits) / nh, "new_win_rate": float((hw >= 5).mean()),
            "familiar_won_by_new": int((fw >= 5).sum()), "collapse_concentration": conc, "collapsed": conc > 0.8,
            "separated_digits": separated(mat), "pooled_overall": (fam_correct + ident) / (nf + nh),
            "balanced_overall": 0.5 * (fam_correct / nf + ident / nh), "unseen_matrix": mat.tolist()}


# Share of k-NN graph edges within the same digit (descriptive, uses labels)
def graph_quality(feats, pool_labels):
    g = b24.ncut_setup(feats, K_GRAPH)["W"].tocoo()
    a, b = pool_labels[g.row], pool_labels[g.col]
    uu = (a >= 5) & (b >= 5)
    out = {"within_digit_edge_share_unseen": float((a[uu] == b[uu]).mean()),
           "unseen_to_familiar_edge_share": float(((a >= 5) & (b < 5)).sum() / max((a >= 5).sum(), 1))}
    for d in range(5, 10):
        m = a == d
        out[f"digit{d}_within_share"] = float((b[m] == d).mean()) if m.any() else None
    out["digit9_to_7_share"] = float((b[a == 9] == 7).mean()) if (a == 9).any() else None
    return out


# --- Uncertainty and readings ---
# Image bootstrap of a cell difference (1,000 resamples)
def boot_diff(wa, wb, held_y, fam_y, gen):
    digits = held_y - 5
    nh, nf = len(held_y), len(fam_y)
    res = {"identification": [], "familiar_accuracy": [], "pooled_overall": [], "restricted_grouping": []}
    for _ in range(BOOT):
        ih = gen.integers(0, nh, nh)
        jf = gen.integers(0, nf, nf)
        vals = []
        for w in (wa, wb):
            _, _, ident = ident_from(w[0][ih], digits[ih])
            fc = int((w[1][jf] == fam_y[jf]).sum())
            vals.append((ident / nh, fc / nf, (fc + ident) / (nf + nh), restricted_from(w[2][ih], digits[ih]) / nh))
        for k, (x, y) in zip(res, zip(*vals)):
            res[k].append(100 * (x - y))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in res.items()}


def boot_auroc(sc, labels, gen, a=("pc", "pc"), b=("bp", "bp")):
    f1, h1 = sc[f"{a[0]}base_{a[1]}score_fam"], sc[f"{a[0]}base_{a[1]}score_held"]
    f2, h2 = sc[f"{b[0]}base_{b[1]}score_fam"], sc[f"{b[0]}base_{b[1]}score_held"]
    nf, nh = len(f1), len(h1)
    y = np.concatenate([np.zeros(nf), np.ones(nh)])
    d = []
    for _ in range(BOOT):
        jf, ih = gen.integers(0, nf, nf), gen.integers(0, nh, nh)
        d.append(100 * (roc_auc_score(y, np.concatenate([f2[jf], h2[ih]])) - roc_auc_score(y, np.concatenate([f1[jf], h1[ih]]))))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


# Fixed reading: all seeds > +1 pp, all < −1 pp, all within 1 pp, else mixed
def reading(diffs_pp):
    if all(v > 1 for v in diffs_pp):
        return "first higher (all > +1 pp)"
    if all(v < -1 for v in diffs_pp):
        return "second higher (all < -1 pp)"
    if all(abs(v) <= 1 for v in diffs_pp):
        return "within margin (all within 1 pp)"
    return "mixed"


# Seed mean, SD and t-interval
def interval(values):
    v = np.asarray(values, dtype=float)
    m, s = float(v.mean()), float(v.std(ddof=1))
    h = float(student_t.ppf(0.975, len(v) - 1) * s / math.sqrt(len(v)))
    return {"mean": m, "sd": s, "t95": [m - h, m + h]}


def cell_model_path(run_dir, base, cell):
    if cell == "PP":
        return B24_RUN / f"{base}_graph_a010" / "model.pth"
    return run_dir / "cells" / f"{base}_{cell}" / "model.pth"


# --- Evaluation of all cells ---
def evaluate(run_dir, data, labels):
    torch.set_num_threads(2)
    held_y, fam_y = labels["held_y"].numpy(), labels["fam_y"].numpy()
    res, arrays, det, graphs, boots, train = {}, {"held_y": held_y, "fam_y": fam_y}, {}, {}, {}, {}
    gen = np.random.default_rng(BOOT_SEED)
    for base in SEEDS:
        sc = load_scores(run_dir, base)
        det[base] = detection(sc, labels)
        base_fam, starts = {}, {}
        for bk in ("pc", "bp"):
            w0 = winners(load_model(base_path(base, bk)), data)
            base_fam[bk] = int((w0[1] == fam_y).sum())
            starts[bk] = summarise(*w0, held_y, fam_y, base_fam[bk])
        res[base], wins = {}, {}
        for cell, (bk, pk, rk) in CELLS.items():
            path = cell_model_path(run_dir, base, cell)
            if not path.exists():
                continue
            w = winners(load_model(path), data)
            wins[cell] = w
            res[base][cell] = summarise(*w, held_y, fam_y, base_fam[bk])
            for name, v in zip(("held", "fam", "restricted"), w):
                arrays[f"{base}_{cell}_{name}_winners"] = v
            tj = run_dir / "cells" / f"{base}_{cell}" / "train.json"
            train[f"{base}_{cell}"] = json.loads(tj.read_text()) if tj.exists() else {"reused": "B24", "valid": True}
        res[base]["base_familiar_correct"] = base_fam
        res[base]["base_start"] = starts
        graphs[base] = {}
        sy = labels["stream_y"]
        for bk, pk in (("pc", "pc"), ("bp", "bp"), ("bp", "pc"), ("pc", "bp")):
            mask = torch.as_tensor(pool_mask(sc, pk))
            feats = conv2_features(load_model(base_path(base, bk)), data["stream_x"][mask])
            graphs[base][f"{bk}base_{pk}pool"] = graph_quality(feats, sy[mask].numpy())
        boots[base] = {name: boot_diff(wins[a], wins[b], held_y, fam_y, gen) for name, (a, b) in COMPARISONS.items() if a in wins and b in wins}
        boots[base]["auroc native BP - PC"] = boot_auroc(sc, labels, gen)
        print(f"evaluated {base}", flush=True)
    summary = {}
    for name, (a, b) in COMPARISONS.items():
        if not all(a in res[s] and b in res[s] for s in SEEDS):
            continue
        row = {}
        for metric in ("identification", "familiar_accuracy", "pooled_overall", "restricted_grouping"):
            diffs = [100 * (res[s][a][metric] - res[s][b][metric]) for s in SEEDS]
            row[metric] = {"per_seed_pp": dict(zip(SEEDS, diffs)), "seed_mean": interval(diffs), "reading_first_vs_second": reading(diffs)}
        summary[name] = row
    native = {}
    for key, getter in (("auroc", lambda d: 100 * d["auroc"]), ("detection_at_0.05", lambda d: 100 * d["0.05"]["heldout_detection"]),
                        ("fpr_at_0.05", lambda d: 100 * d["0.05"]["familiar_test_fpr"])):
        diffs = [getter(det[s]["bpbase_bpscore"]) - getter(det[s]["pcbase_pcscore"]) for s in SEEDS]
        native[key] = {"per_seed_pp_bp_minus_pc": dict(zip(SEEDS, diffs)), "seed_mean": interval(diffs), "reading_bp_vs_pc": reading(diffs)}
    out = {"results": res, "detection": det, "graph_quality_descriptive": graphs, "bootstrap_95ci_pp": boots, "seed_summary": summary,
           "detection_native_bp_minus_pc": native, "training": train}
    (run_dir / "evaluation").mkdir(exist_ok=True)
    save_json(run_dir / "evaluation" / "metrics.json", out)
    np.savez_compressed(run_dir / "evaluation" / "winners.npz", **arrays)
    lines = []
    for s in SEEDS:
        for cell in CELLS:
            if cell in res[s]:
                r = res[s][cell]
                lines.append(f"{s} {cell:10s} ID {100 * r['identification']:6.2f}% fam {100 * r['familiar_accuracy']:6.2f}% (drop {r['familiar_drop_pp']:+.2f}) "
                             f"restricted {100 * r['restricted_grouping']:6.2f}% overall {100 * r['pooled_overall']:6.2f}% per digit {r['per_digit_identified']}")
    for name, row in summary.items():
        lines.append(f"{name}: ID mean {row['identification']['seed_mean']['mean']:+.2f} pp ({row['identification']['reading_first_vs_second']}); "
                     f"fam {row['familiar_accuracy']['seed_mean']['mean']:+.2f} ({row['familiar_accuracy']['reading_first_vs_second']})")
    for k, v in native.items():
        lines.append(f"detection {k} BP-PC: {v['seed_mean']['mean']:+.2f} pp ({v['reading_bp_vs_pc']})")
    (run_dir / "evaluation" / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
