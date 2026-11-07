# Recounts the B31 metrics from the saved per-image outputs.
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

SEEDS = ("s99", "s7", "s42", "s123")
CELLS = {"PP": "pc", "BB": "bp", "BP-pcrule": "bp", "PC-bprule": "pc", "BP-pcpool": "bp", "PC-bppool": "pc"}
PAIRS = {"pipeline BB - PP": ("BB", "PP"), "rule on PC base: PC-bprule - PP": ("PC-bprule", "PP"), "rule on BP base: BB - BP-pcrule": ("BB", "BP-pcrule"),
         "base under PC rule: BP-pcrule - PP": ("BP-pcrule", "PP"), "base under BP rule: BB - PC-bprule": ("BB", "PC-bprule"),
         "gate on BP base: BB - BP-pcpool": ("BB", "BP-pcpool"), "gate on PC base: PC-bprule - PC-bppool": ("PC-bprule", "PC-bppool"),
         "features, PC pool: BP-pcpool - PC-bprule": ("BP-pcpool", "PC-bprule"), "features, BP pool: BB - PC-bppool": ("BB", "PC-bppool")}


def best_sum(m):
    return max(sum(m[i, c] for i, c in enumerate(p)) for p in itertools.permutations(range(m.shape[1]), m.shape[0]))


def auroc(neg, pos):
    allv = np.concatenate([neg, pos])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def conformal(cal, alpha):
    s = np.sort(cal.astype(np.float64))
    k = math.ceil((len(s) + 1) * (1 - alpha) - 1e-12)
    return math.inf if k > len(s) else float(s[k - 1])


def reading(d):
    if all(v > 1 for v in d):
        return "first higher (all > +1 pp)"
    if all(v < -1 for v in d):
        return "second higher (all < -1 pp)"
    if all(abs(v) <= 1 for v in d):
        return "within margin (all within 1 pp)"
    return "mixed"


def decide(s, c):
    z = s.astype(np.float64).copy()
    z[:, 5:] += c
    return z.argmax(1)


def main(run_dir):
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "evaluation" / "metrics.json").read_text())
    offs = json.loads((run_dir / "evaluation" / "offsets.json").read_text())["cells"]
    o = np.load(run_dir / "evaluation" / "per_image_outputs.npz")
    cal = np.load(run_dir / "evaluation" / "calibration_outputs.npz")
    fy, hy, cy = o["fdev_y"], o["held_y"], cal["cal_y"]
    checks, vals = [], {}
    for s in SEEDS:
        for cell, bk in CELLS.items():
            sc_cal = cal[f"{s}_{cell}_cal_outputs"]
            n_base = int((cal[f"{s}_{bk}base_cal_outputs"].argmax(1) == cy).sum())
            k = n_base - 25
            ok_mask = sc_cal[:, :5].argmax(1) == cy
            t = np.sort(sc_cal[np.arange(len(cy)), cy][ok_mask] - sc_cal[ok_mask, 5:].max(1))[::-1]
            cstar = float(t[k - 1]) if 0 < k <= len(t) else None
            checks.append((f"{s} {cell} offset", cstar == offs[s][cell]["c_star"]))
            base_fc = int((o[f"{s}_{bk}base_fdev_outputs"].argmax(1) == fy).sum())
            for tag, c in (("c0", 0.0), ("cstar", cstar)):
                r = m["results_dev"][s][cell][tag]
                if c is None:
                    checks.append((f"{s} {cell} {tag} none", r is None))
                    continue
                hw = decide(o[f"{s}_{cell}_held_outputs"], c)
                fw = decide(o[f"{s}_{cell}_fdev_outputs"], c)
                rw = o[f"{s}_{cell}_held_outputs"][:, 5:].argmax(1)
                mat = np.zeros((5, 10), dtype=int)
                np.add.at(mat, (hy - 5, hw), 1)
                ident = best_sum(mat[:, 5:])
                rm = np.zeros((5, 5), dtype=int)
                np.add.at(rm, (hy - 5, rw), 1)
                fc = int((fw == fy).sum())
                new = mat[:, 5:]
                conc = float(new.sum(0).max() / max(new.sum(), 1))
                v = {"identification": ident / len(hy), "familiar_accuracy": fc / len(fy), "restricted_grouping": best_sum(rm) / len(hy),
                     "familiar_drop_pp": 100 * (base_fc - fc) / len(fy), "collapse_concentration": conc}
                vals[(s, cell, tag)] = v
                ok = mat.tolist() == r["unseen_matrix"] and all(abs(v[q] - r[q]) < 1e-9 for q in v) and r["base_familiar_correct"] == base_fc
                checks.append((f"{s} {cell} {tag}", bool(ok)))
    for tag in ("c0", "cstar"):
        for keys, block in ((SEEDS, "four_seeds"), (("s7", "s42", "s123"), "three_seeds_without_tuning_seed")):
            for name, (a, b) in PAIRS.items():
                for metric in ("identification", "familiar_accuracy", "restricted_grouping"):
                    if any((s, a, tag) not in vals or (s, b, tag) not in vals for s in keys):
                        continue
                    d = [100 * (vals[(s, a, tag)][metric] - vals[(s, b, tag)][metric]) for s in keys]
                    q = m["seed_summary"][tag][block][name][metric]
                    checks.append((f"{tag} {block} {name} {metric}", all(abs(x - q["per_seed_pp"][s]) < 1e-9 for x, s in zip(d, keys))
                                   and reading(d) == q["reading_first_vs_second"]))
    for s in SEEDS:
        sc = np.load(run_dir / "scores" / f"scores_{s}.npz")
        for bk in ("pc", "bp"):
            for sk in ("pc", "bp"):
                f, h, c = sc[f"{bk}base_{sk}score_fdev"], sc[f"{bk}base_{sk}score_held"], sc[f"{bk}base_{sk}score_cal"]
                q = m["detection_dev"][s][f"{bk}base_{sk}score"]
                ok = abs(auroc(f, h) - q["auroc"]) < 1e-9
                for a in ("0.05", "0.1"):
                    thr = conformal(c, float(a))
                    ok = ok and thr == q[a]["threshold"] and abs(float((f > thr).mean()) - q[a]["fpr"]) < 1e-12 and abs(float((h > thr).mean()) - q[a]["tpr"]) < 1e-12
                checks.append((f"{s} detection {bk} base {sk} score", bool(ok)))
    bad = [n for n, g in checks if not g]
    print(f"recount: {len(checks)} checks, mismatches: {bad if bad else 'none'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
