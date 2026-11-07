# B28 detection: PC-energy, BP-energy and max-softmax scores on PC and BP bases; conformal thresholds; adaptation pools.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import Subset

import adaptation_data as ad
import novelty_gate as ng
from data_mnist import ood_val_loader, train_loader, val_loader
from mnist_b28.b28_bp_base import ALPHAS, ALPHA_POOL, base_path, load_model


# Calibration, familiar test, held-out unseen, stream and replay images from the fixed split
def load_sets():
    split = torch.load(ad.SPLIT_FILE, weights_only=False)
    v = val_loader.dataset
    cal_x, _ = ad.stack(Subset(v, split["calibration_indices"]))
    fam_x, fam_y = ad.stack(Subset(v, split["familiar_test_indices"]))
    sf, sfl = ad.stack(Subset(train_loader.dataset, split["familiar_stream_train_indices"]))
    su, sul = ad.stack(Subset(ood_val_loader.dataset, split["unseen_adaptation_indices"]))
    held_x, held_y = ad.stack(Subset(ood_val_loader.dataset, split["unseen_heldout_indices"]))
    order = torch.tensor(split["stream_order"])
    stream_x = torch.cat([sf, su])[order]
    stream_y = torch.cat([sfl, sul])[order]
    replay_x, _ = ad.stack(Subset(train_loader.dataset, ad.replay_pool_indices(split)))
    data = {"cal_x": cal_x, "fam_x": fam_x, "held_x": held_x, "stream_x": stream_x, "replay_x": replay_x}
    labels = {"fam_y": fam_y, "held_y": held_y, "stream_y": stream_y}
    return data, labels


# --- Novelty scores ---
# BP energy: min over c ∈ 0–4 of ½‖e_c − output‖² (the BP analogue of the PC gate score)
@torch.no_grad()
def bp_energy_scores(model, images):
    out = ad.forward_scores(model, images)
    eye = torch.eye(10)[:5]
    return torch.stack([0.5 * (eye[c] - out).square().sum(1) for c in range(5)], 1).min(1).values


# PC energy: the novelty gate score (min over five clamped hypotheses after inference)
def pc_energy_scores(model, images):
    return ng.gate_scores(model, images)


# Max-softmax baseline over outputs 0–4 (descriptive)
@torch.no_grad()
def msp_scores(model, images):
    return -torch.softmax(ad.forward_scores(model, images)[:, :5], 1).max(1).values


SCORE_FNS = {"pc": pc_energy_scores, "bp": bp_energy_scores}


# Every base (PC, BP) × every score (PC, BP) on every image set
def scores(base, run_dir, data):
    torch.set_num_threads(1)
    out = {}
    t0 = time.time()
    for bk in ("pc", "bp"):
        model = load_model(base_path(base, bk))
        for sk in ("pc", "bp"):
            for name in ("cal", "fam", "held", "stream"):
                out[f"{bk}base_{sk}score_{name}"] = SCORE_FNS[sk](model, data[f"{name}_x"]).numpy()
            print(f"[{base}] scores {bk} base / {sk} score done ({time.time() - t0:.0f}s)", flush=True)
        for name in ("fam", "held"):
            out[f"{bk}base_msp_{name}"] = msp_scores(model, data[f"{name}_x"]).numpy()
    path = run_dir / "scores" / f"scores_{base}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def load_scores(run_dir, base):
    return dict(np.load(run_dir / "scores" / f"scores_{base}.npz"))


# --- Thresholds and pools ---
# Conformal threshold per α from the calibration scores
def thresholds(sc, bk, sk):
    return {a: ng.conformal_threshold(sc[f"{bk}base_{sk}score_cal"], a) for a in ALPHAS}


# Pool = stream images above the α = 0.10 threshold of the chosen gate
def pool_mask(sc, gate_kind, alpha=ALPHA_POOL):
    thr = thresholds(sc, gate_kind, gate_kind)[alpha]
    return sc[f"{gate_kind}base_{gate_kind}score_stream"] > thr


# --- Detection measures ---
# AUROC, familiar FPR, held-out detection per α
def detection(sc, labels):
    fam_n, held_n = len(labels["fam_y"]), len(labels["held_y"])
    sy = labels["stream_y"].numpy()
    out = {}
    for bk in ("pc", "bp"):
        for sk in ("pc", "bp"):
            f, h = sc[f"{bk}base_{sk}score_fam"], sc[f"{bk}base_{sk}score_held"]
            thr = thresholds(sc, bk, sk)
            y = np.concatenate([np.zeros(fam_n), np.ones(held_n)])
            r = {"auroc": float(roc_auc_score(y, np.concatenate([f, h])))}
            for a in ALPHAS:
                st = sc[f"{bk}base_{sk}score_stream"] > thr[a]
                r[str(a)] = {"threshold": thr[a], "familiar_test_fpr": float((f > thr[a]).mean()), "heldout_detection": float((h > thr[a]).mean()),
                             "heldout_detection_per_digit": {str(d): float((h[labels["held_y"].numpy() == d] > thr[a]).mean()) for d in range(5, 10)},
                             "stream_flagged": int(st.sum()), "stream_familiar_flagged_descriptive": int((st & (sy < 5)).sum()),
                             "stream_unseen_coverage_descriptive": float(st[sy >= 5].mean()),
                             "pool_coverage_per_digit_descriptive": {str(d): float(st[sy == d].mean()) for d in range(5, 10)}}
            out[f"{bk}base_{sk}score"] = r
        y = np.concatenate([np.zeros(fam_n), np.ones(held_n)])
        out[f"{bk}base_msp_auroc_descriptive"] = float(roc_auc_score(y, np.concatenate([sc[f"{bk}base_msp_fam"], sc[f"{bk}base_msp_held"]])))
    return out
