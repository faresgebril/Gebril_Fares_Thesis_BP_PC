# Recounts the B28 metrics from the saved winners (no model needed).
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

SEEDS = ("s99", "s7", "s42", "s123")
CELLS = ("PP", "BB", "BP-pcrule", "PC-bprule", "BP-pcpool", "PC-bppool")
PAIRS = {"pipeline BB - PP": ("BB", "PP"), "rule on PC base: PC-bprule - PP": ("PC-bprule", "PP"), "rule on BP base: BB - BP-pcrule": ("BB", "BP-pcrule"),
         "base under PC rule: BP-pcrule - PP": ("BP-pcrule", "PP"), "base under BP rule: BB - PC-bprule": ("BB", "PC-bprule"),
         "gate on BP base: BB - BP-pcpool": ("BB", "BP-pcpool"), "gate on PC base: PC-bprule - PC-bppool": ("PC-bprule", "PC-bppool"),
         "features, PC pool: BP-pcpool - PC-bprule": ("BP-pcpool", "PC-bprule"), "features, BP pool: BB - PC-bppool": ("BB", "PC-bppool")}


def best_sum(m):
    k = m.shape[0]
    return max(sum(m[i, c] for i, c in enumerate(p)) for p in itertools.permutations(range(m.shape[1]), k))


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
    rp = ranks[len(neg):].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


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


def main(run_dir):
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "evaluation" / "metrics.json").read_text())
    w = np.load(run_dir / "evaluation" / "winners.npz")
    hy, fy = w["held_y"], w["fam_y"]
    checks, vals = [], {}
    for s in SEEDS:
        for c in CELLS:
            key = f"{s}_{c}_held_winners"
            if key not in w.files:
                continue
            hw, fw, rw = w[key], w[f"{s}_{c}_fam_winners"], w[f"{s}_{c}_restricted_winners"]
            mat = np.zeros((5, 10), dtype=int)
            np.add.at(mat, (hy - 5, hw), 1)
            ident = best_sum(mat[:, 5:])
            rm = np.zeros((5, 5), dtype=int)
            np.add.at(rm, (hy - 5, rw), 1)
            fc = int((fw == fy).sum())
            r = m["results"][s][c]
            v = {"identification": ident / len(hy), "familiar_accuracy": fc / len(fy), "pooled_overall": (fc + ident) / (len(fy) + len(hy)),
                 "restricted_grouping": best_sum(rm) / len(hy)}
            vals[(s, c)] = v
            ok = (ident == r["identified"] and fc == r["familiar_correct"] and mat.tolist() == r["unseen_matrix"]
                  and all(abs(v[k] - r[k]) < 1e-12 for k in v)
                  and all(int(mat[int(d) - 5, int(o)]) == r["per_digit_identified"][str(d)] for d, o in r["matching"].items()))
            checks.append((f"{s} {c}", bool(ok)))
    for name, (a, b) in PAIRS.items():
        if name not in m["seed_summary"]:
            continue
        for metric in ("identification", "familiar_accuracy", "pooled_overall", "restricted_grouping"):
            d = [100 * (vals[(s, a)][metric] - vals[(s, b)][metric]) for s in SEEDS]
            q = m["seed_summary"][name][metric]
            checks.append((f"{name} {metric}", all(abs(x - q["per_seed_pp"][s]) < 1e-9 for x, s in zip(d, SEEDS))
                           and reading(d) == q["reading_first_vs_second"]))
    for s in SEEDS:
        sc = np.load(run_dir / "scores" / f"scores_{s}.npz")
        for bk in ("pc", "bp"):
            for sk in ("pc", "bp"):
                f, h, cal = sc[f"{bk}base_{sk}score_fam"], sc[f"{bk}base_{sk}score_held"], sc[f"{bk}base_{sk}score_cal"]
                q = m["detection"][s][f"{bk}base_{sk}score"]
                ok = abs(auroc(f, h) - q["auroc"]) < 1e-9
                for a in ("0.05", "0.1"):
                    thr = conformal(cal, float(a))
                    ok = ok and thr == q[a]["threshold"] and abs(float((f > thr).mean()) - q[a]["familiar_test_fpr"]) < 1e-12
                    ok = ok and abs(float((h > thr).mean()) - q[a]["heldout_detection"]) < 1e-12
                checks.append((f"{s} detection {bk} base {sk} score", bool(ok)))
    bad = [n for n, g in checks if not g]
    print(f"recount: {len(checks)} checks, mismatches: {bad if bad else 'none'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
