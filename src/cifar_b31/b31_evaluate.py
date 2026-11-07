# B31 evaluation: detection, bases, and the six cells without (c = 0) and with the shared retention offset c*.
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import adaptation_data as ad
from cifar_b31 import cifar_data as cd
from cifar_b31.b31_discovery import ALPHAS, load_scores, pool_mask, thresholds
from cifar_b31.b31_train_bases import SEEDS, WIDTH, base_log, base_path, save_new
from cifar_b31.cifar_models import load_model
from mnist_b28.b28_bp_base import CELLS, COMPARISONS, sha256
from mnist_b28.b28_discovery import conv2_features
from mnist_b28.b28_evaluate import graph_quality, interval, reading, summarise


# AUROC and TPR/FPR at α = 0.05, 0.10
def detection_on(f, h, thr, hy):
    y = np.concatenate([np.zeros(len(f)), np.ones(len(h))])
    r = {"auroc": float(roc_auc_score(y, np.concatenate([f, h])))}
    for a in ALPHAS:
        r[str(a)] = {"threshold": thr[a], "fpr": float((f > thr[a]).mean()), "tpr": float((h > thr[a]).mean()),
                     "tpr_per_class": {str(c): float((h[hy == c] > thr[a]).mean()) for c in range(5, 10)}}
    return r


# Ten output scores in float64
@torch.no_grad()
def outputs(model, x):
    return ad.forward_scores(model, x).numpy().astype(np.float64)


# --- Retention offset c* (from the calibration split only) ---
# Largest c on outputs 5–9 that keeps calibration accuracy ≥ base − 2 % of the split
def offset_star(s_cal, y_cal, n_base):
    k = n_base - int(0.02 * len(y_cal))
    fam_ok = s_cal[:, :5].argmax(1) == y_cal
    t = np.sort(s_cal[np.arange(len(y_cal)), y_cal][fam_ok] - s_cal[fam_ok, 5:].max(1))[::-1]
    return (float(t[k - 1]) if 0 < k <= len(t) else None), int(k)


# Decision with outputs 5–9 shifted by c
def decide(s, c):
    z = s.copy()
    z[:, 5:] += c
    return z.argmax(1)


def cell_path(run_dir, base, cell):
    return run_dir / "cells" / f"{base}_{cell}" / "model.pth"


# Calibration labels (familiar 0–4)
def calibration_labels():
    d = np.load(cd.PREP / "train_file.npz")
    return torch.tensor(d["y"][np.load(cd.PREP / "split.npz")["calibration"]])


def offsets(run_dir, data, labels):
    torch.set_num_threads(2)
    cal_x, cal_y = data["cal_x"], labels["cal_y"].numpy()
    out = {"rule": "D30: largest common offset c on outputs 5-9 with calibration accuracy >= base calibration accuracy - 25 images",
           "computed_from": "calibration split only (1,250 familiar images, labels 0-4)", "cells": {}}
    cal_arrays = {"cal_y": cal_y}
    for base in SEEDS:
        out["cells"][base] = {}
        base_cal = {bk: outputs(load_model(base_path(base, bk), WIDTH), cal_x) for bk in ("pc", "bp")}
        for bk in ("pc", "bp"):
            cal_arrays[f"{base}_{bk}base_cal_outputs"] = base_cal[bk]
        for cell, (bk, pk, rk) in CELLS.items():
            s = outputs(load_model(cell_path(run_dir, base, cell), WIDTH), cal_x)
            cal_arrays[f"{base}_{cell}_cal_outputs"] = s
            n_base = int((base_cal[bk].argmax(1) == cal_y).sum())
            c, k = offset_star(s, cal_y, n_base)
            out["cells"][base][cell] = {"c_star": c, "K": k, "n_base_cal": n_base,
                                        "cal_correct_at_c_star": None if c is None else int((decide(s, c) == cal_y).sum()),
                                        "cal_correct_at_0": int((s.argmax(1) == cal_y).sum())}
    out["written_at"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (run_dir / "evaluation").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "evaluation" / "calibration_outputs.npz", **cal_arrays)
    path = run_dir / "evaluation" / "offsets.json"
    save_new(path, out)
    (run_dir / "evaluation" / "offsets.sha256").write_text(f"{sha256(path)}  offsets.json\n")
    print(json.dumps({b: {c: v["c_star"] for c, v in d.items()} for b, d in out["cells"].items()}, indent=1))


# --- Evaluation ---
def summary_rows(res, keys, tag):
    rows = {}
    for name, (a, b_) in COMPARISONS.items():
        row = {}
        for metric in ("identification", "familiar_accuracy", "restricted_grouping"):
            diffs = {s: 100 * (res[s][a][tag][metric] - res[s][b_][tag][metric]) for s in keys}
            v = list(diffs.values())
            row[metric] = {"per_seed_pp": diffs, "seed_mean": interval(v), "reading_first_vs_second": reading(v)}
        rows[name] = row
    return rows


def evaluate(run_dir, data, labels):
    torch.set_num_threads(2)
    opath = run_dir / "evaluation" / "offsets.json"
    if not opath.exists():
        raise SystemExit("offsets.json missing: run the offsets command first")
    if sha256(opath) != (run_dir / "evaluation" / "offsets.sha256").read_text().split()[0]:
        raise SystemExit("offsets.json hash mismatch")
    offs = json.loads(opath.read_text())["cells"]
    fy, hy, sy = labels["fdev_y"].numpy(), labels["held_y"].numpy(), labels["stream_y"]
    res, det, bases, graphs, arrays = {}, {}, {}, {}, {"fdev_y": fy, "held_y": hy}
    for base in SEEDS:
        sc = load_scores(run_dir, base)
        det[base], bases[base], res[base], graphs[base] = {}, {}, {}, {}
        for bk in ("pc", "bp"):
            for sk in ("pc", "bp"):
                det[base][f"{bk}base_{sk}score"] = detection_on(sc[f"{bk}base_{sk}score_fdev"], sc[f"{bk}base_{sk}score_held"],
                                                                    thresholds(sc, bk, sk), hy)
            m0 = load_model(base_path(base, bk), WIDTH)
            sf, sh = outputs(m0, data["fdev_x"]), outputs(m0, data["held_x"])
            arrays[f"{base}_{bk}base_fdev_outputs"], arrays[f"{base}_{bk}base_held_outputs"] = sf, sh
            fc = int((sf.argmax(1) == fy).sum())
            bases[base][bk] = {"familiar_dev_accuracy": fc / len(fy), "familiar_dev_closed_set_accuracy": float((sf[:, :5].argmax(1) == fy).mean()),
                               "familiar_correct": fc, "start": summarise(sh.argmax(1), sf.argmax(1), sh[:, 5:].argmax(1), hy, fy, fc)}
        for cell, (bk, pk, rk) in CELLS.items():
            m = load_model(cell_path(run_dir, base, cell), WIDTH)
            sf, sh = outputs(m, data["fdev_x"]), outputs(m, data["held_x"])
            arrays[f"{base}_{cell}_fdev_outputs"], arrays[f"{base}_{cell}_held_outputs"] = sf, sh
            r = {"train": json.loads((run_dir / "cells" / f"{base}_{cell}" / "train.json").read_text()), "offset": offs[base][cell]}
            # c0: plain winners; cstar: winners with the retention offset
            for tag, c in (("c0", 0.0), ("cstar", offs[base][cell]["c_star"])):
                if c is None:
                    r[tag] = None
                    continue
                s = summarise(decide(sh, c), decide(sf, c), sh[:, 5:].argmax(1), hy, fy, bases[base][bk]["familiar_correct"])
                s["retention_failure"] = s["familiar_drop_pp"] > 2.0
                r[tag] = s
            res[base][cell] = r
        for bk, pk in (("pc", "pc"), ("bp", "bp"), ("bp", "pc"), ("pc", "bp")):
            mask = torch.as_tensor(pool_mask(sc, pk))
            feats = conv2_features(load_model(base_path(base, bk), WIDTH), data["stream_x"][mask])
            graphs[base][f"{bk}base_{pk}pool"] = graph_quality(feats, sy[mask].numpy())
        print(f"evaluate: {base} done", flush=True)
    summary = {tag: {"four_seeds": summary_rows(res, list(SEEDS), tag), "three_seeds_without_tuning_seed": summary_rows(res, ["s7", "s42", "s123"], tag)}
               for tag in ("c0", "cstar")}
    native = {}
    for key, getter in (("auroc", lambda d: 100 * d["auroc"]), ("tpr_at_0.05", lambda d: 100 * d["0.05"]["tpr"]),
                        ("fpr_at_0.05", lambda d: 100 * d["0.05"]["fpr"]), ("tpr_at_0.1", lambda d: 100 * d["0.1"]["tpr"]),
                        ("fpr_at_0.1", lambda d: 100 * d["0.1"]["fpr"])):
        diffs = [getter(det[s]["bpbase_bpscore"]) - getter(det[s]["pcbase_pcscore"]) for s in SEEDS]
        native[key] = {"per_seed_pp_bp_minus_pc": dict(zip(SEEDS, diffs)), "seed_mean": interval(diffs), "reading_bp_vs_pc": reading(diffs)}
    fam = {}
    for key in ("familiar_dev_accuracy", "familiar_dev_closed_set_accuracy"):
        diffs = [100 * (bases[s]["bp"][key] - bases[s]["pc"][key]) for s in SEEDS]
        fam[key] = {"per_seed_pp_bp_minus_pc": dict(zip(SEEDS, diffs)), "seed_mean": interval(diffs), "reading_bp_vs_pc": reading(diffs)}
    out = {"sets": {"familiar_dev": int(len(fy)), "dev_heldout": int(len(hy))}, "official_test_used": False, "bases": bases,
           "base_familiar_bp_minus_pc": fam, "detection_dev": det, "detection_native_bp_minus_pc": native, "results_dev": res,
           "seed_summary": summary, "graph_quality_descriptive": graphs, "runtime": runtime(run_dir)}
    save_new(run_dir / "evaluation" / "metrics.json", out)
    np.savez_compressed(run_dir / "evaluation" / "per_image_outputs.npz", **arrays)
    lines = []
    for s in SEEDS:
        lines.append(f"{s}{' (tuning seed)' if s == 's99' else ''} bases: PC fdev {100 * bases[s]['pc']['familiar_dev_accuracy']:.2f}% "
                     f"BP fdev {100 * bases[s]['bp']['familiar_dev_accuracy']:.2f}% | AUROC PC {100 * det[s]['pcbase_pcscore']['auroc']:.2f} "
                     f"BP {100 * det[s]['bpbase_bpscore']['auroc']:.2f}")
        for cell in CELLS:
            r = res[s][cell]
            a, b_ = r["c0"], r["cstar"]
            lines.append(f"{s} {cell:10s} c0: ID {100 * a['identification']:6.2f}% fam drop {a['familiar_drop_pp']:+.2f} | c*={r['offset']['c_star']}: "
                         + ("none" if b_ is None else f"ID {100 * b_['identification']:6.2f}% fam drop {b_['familiar_drop_pp']:+.2f} "
                                                      f"collapse {b_['collapse_concentration']:.2f} restr {100 * b_['restricted_grouping']:.2f}%"))
    for tag in ("c0", "cstar"):
        for name, row in summary[tag]["four_seeds"].items():
            lines.append(f"[{tag}] {name}: ID {row['identification']['seed_mean']['mean']:+.2f} ({row['identification']['reading_first_vs_second']}); "
                         f"fam {row['familiar_accuracy']['seed_mean']['mean']:+.2f} ({row['familiar_accuracy']['reading_first_vs_second']})")
    for k, v in native.items():
        lines.append(f"detection {k} BP-PC: {v['seed_mean']['mean']:+.2f} ({v['reading_bp_vs_pc']})")
    for k, v in fam.items():
        lines.append(f"base {k} BP-PC: {v['seed_mean']['mean']:+.2f} ({v['reading_bp_vs_pc']})")
    (run_dir / "evaluation" / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def runtime(run_dir):
    out = {}
    for base in SEEDS:
        r = {}
        for bk in ("pc", "bp"):
            ep = base_log(bk, base, run_dir)["epochs_log"]
            r[f"{bk}_base_training_seconds_20_epochs"] = round(sum(x["seconds"] for x in ep), 1)
            r[f"{bk}_base_seconds_per_epoch"] = round(float(np.mean([x["seconds"] for x in ep])), 1)
        tp = run_dir / "scores" / f"timing_{base}.json"
        if tp.exists():
            r.update(json.loads(tp.read_text()))
        for cell in CELLS:
            tj = run_dir / "cells" / f"{base}_{cell}" / "train.json"
            if tj.exists():
                r[f"{cell}_discovery_seconds"] = json.loads(tj.read_text())["train_seconds"]
        out[base] = r
    return out
