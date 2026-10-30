import copy
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import Subset

import adaptation_data as ad
import b27_full_pc as b27
import data as ld


# Base familiar correct, familiar limit, familiar test size, probe size
BASE_FAM, FAM_MIN, N_FAM = 1463, 1433, 1530
PROBE_N = 1024


# --- Evaluation with all ten outputs competing ---
# Held-out unseen (5–9) and familiar test (0–4) images
def evaluation_sets():
    split = torch.load(ad.SPLIT_FILE, weights_only=False)
    fam_x, fam_y = ad.stack(Subset(ld.val_dataset, split["familiar_test_indices"]))
    held_x, held_y = ad.stack(Subset(ld.ood_val_loader.dataset, split["unseen_heldout_indices"]))
    return held_x, held_y.numpy(), fam_x, fam_y.numpy()


# Model at a B27 checkpoint (epoch-0 model + saved weights)
def load_checkpoint(run_dir, arm, ep):
    m = ad.load_model(Path(run_dir) / "inputs" / "epoch0_model.pth")
    m.load_state_dict(torch.load(Path(run_dir) / arm / f"epoch{ep:02d}.pt", weights_only=False)["model"])
    return m


# Winner = argmax over all ten outputs of the ordinary forward pass
def evaluate_model(model, held_x, held_y, fam_x, fam_y):
    sh, sf = ad.forward_scores(model, held_x).numpy(), ad.forward_scores(model, fam_x).numpy()
    return summarise(sh, sf, held_y, fam_y)


# B25 separation: digit d and its plurality output pick each other
def separated(mat):
    po = {d: int(np.argmax(mat[d - 5])) for d in range(5, 10)}
    pd = {k: int(np.argmax(mat[:, k]) + 5) for k in range(5, 10) if mat[:, k].sum() > 0}
    return [d for d in range(5, 10) if po[d] >= 5 and pd.get(po[d]) == d]


def summarise(sh, sf, held_y, fam_y):
    hw, fw = sh.argmax(1), sf.argmax(1)
    dg = held_y - 5
    # Unseen confusion: digits 5–9 × outputs 0–9
    mat = np.bincount(dg * 10 + hw, minlength=50).reshape(5, 10)
    famm = np.bincount(fam_y * 10 + fw, minlength=50).reshape(5, 10)
    # Hungarian matching of digits 5–9 to outputs 5–9 (evaluation only)
    r, c = linear_sum_assignment(-mat[:, 5:])
    match = {int(i + 5): int(j + 5) for i, j in zip(r, c)}
    per = {}
    for d in range(5, 10):
        o = match[d]
        wins = int(mat[:, o].sum())
        per[str(d)] = {"matched_output": o, "correct": int(mat[d - 5, o]), "total": int(mat[d - 5].sum()), "recall": float(mat[d - 5, o] / mat[d - 5].sum()),
                       "output_unseen_wins": wins, "precision_among_unseen": float(mat[d - 5, o] / wins) if wins else 0.0,
                       "familiar_test_won_by_output": int(famm[:, o].sum())}
    # Restricted grouping: only outputs 5–9 compete
    rw = sh[:, 5:].argmax(1)
    rmat = np.bincount(dg * 5 + rw, minlength=25).reshape(5, 5)
    rr, rc_ = linear_sum_assignment(-rmat)
    fam_correct = int((fw == fam_y).sum())
    new = mat[:, 5:]
    conc = float(new.sum(0).max() / max(new.sum(), 1))
    plural = {d: int(np.argmax(mat[d - 5])) for d in range(5, 10)}
    merged = {str(k): [d for d in range(5, 10) if plural[d] == k] for k in range(5, 10)}
    sig = torch.softmax(torch.tensor(sh[:, 5:]) / b27.TAU, 1).numpy()
    ent = -(sig * np.log(np.clip(sig, 1e-30, None))).sum(1)
    marg_h = sh[:, 5:].max(1) - sh[:, :5].max(1)
    marg_f = sf[:, 5:].max(1) - sf[:, :5].max(1)
    # All-five screen: recall > 50 %, precision > 50 %, five distinct outputs, familiar ≥ 1433
    screen = (all(v["recall"] > 0.5 for v in per.values()) and all(v["precision_among_unseen"] > 0.5 for v in per.values())
              and len({v["matched_output"] for v in per.values()}) == 5 and fam_correct >= FAM_MIN)
    return {"identification": float(new[r, c].sum() / len(dg)), "identified": int(new[r, c].sum()), "per_digit": per, "matching": match,
            "familiar_correct": fam_correct, "familiar_accuracy": fam_correct / N_FAM, "familiar_loss_pp": 100 * (BASE_FAM - fam_correct) / N_FAM,
            "familiar_within_limit": fam_correct >= FAM_MIN, "restricted_grouping": float(rmat[rr, rc_].sum() / len(dg)),
            "restricted_matching": {int(i + 5): int(j + 5) for i, j in zip(rr, rc_)},
            "restricted_recall": {str(int(i + 5)): float(rmat[i, j] / rmat[i].sum()) for i, j in zip(rr, rc_)},
            "separated_digits": separated(mat), "merged_outputs": {k: v for k, v in merged.items() if len(v) >= 2},
            "absorbed_by_familiar_outputs": {str(d): plural[d] for d in range(5, 10) if plural[d] < 5},
            "collapse_concentration": conc, "collapsed": conc > 0.8, "all_five_screen_without_validity": bool(screen),
            "unseen_new_output_win_rate": float((hw >= 5).mean()), "familiar_false_new_wins": int((fw >= 5).sum()),
            "margin_new_minus_old": {"heldout_mean": float(marg_h.mean()), "heldout_median": float(np.median(marg_h)), "heldout_share_positive": float((marg_h > 0).mean()),
                                     "familiar_mean": float(marg_f.mean()), "familiar_share_positive": float((marg_f > 0).mean())},
            "novel_choice_entropy_heldout_mean": float(ent.mean()), "novel_choice_max_sigma_ge_0_8_share": float((sig.max(1) >= 0.8).mean()),
            "usage_heldout": np.bincount(hw, minlength=10).tolist(), "usage_familiar": np.bincount(fw, minlength=10).tolist(),
            "unseen_matrix": mat.tolist(), "familiar_matrix": famm.tolist()}


# Label-free probe: inferred states on 1,024 pool images, no weight update
def probe(model, base, pool, rows, arm):
    gen = torch.Generator().manual_seed(b27.PROBE_SEED)
    pa, pb, fa, fb = [], [], [], []
    for s in range(0, len(rows), b27.BATCH):
        x = pool[torch.tensor(rows[s:s + b27.BATCH])]
        n = x.size(0)
        xa, xb = ad.views(x, gen), ad.views(x, gen)
        st, _ = b27.anchor_inference(copy.deepcopy(model), base, xa, xb, arm)
        p, f = torch.softmax(st["z"], 1), torch.softmax(st["start"][2], 1)
        pa.append(p[:n])
        pb.append(p[n:])
        fa.append(f[:n])
        fb.append(f[n:])
    return [torch.cat(v).numpy() for v in (pa, pb, fa, fb)]


# Continuation rule (epoch 40 → 80)
def continuation(res):
    def trend(a):
        e20, e40 = res[a]["20"], res[a]["40"]
        m59_20 = min(e20["per_digit"]["5"]["recall"], e20["per_digit"]["9"]["recall"])
        m59_40 = min(e40["per_digit"]["5"]["recall"], e40["per_digit"]["9"]["recall"])
        c = {"familiar_loss_le_2_at_40": e40["familiar_loss_pp"] <= 2, "raw_correct_ge_6707_at_40": e40["identified"] >= 6707,
             "raw_gain_ge_2pp": 100 * (e40["identification"] - e20["identification"]) >= 2,
             "restricted_gain_ge_1pp": 100 * (e40["restricted_grouping"] - e20["restricted_grouping"]) >= 1,
             "min_recall_5_9_gain_ge_5pp": 100 * (m59_40 - m59_20) >= 5,
             "no_recall_6_7_8_drop_gt_5pp": all(100 * (e40["per_digit"][d]["recall"] - e20["per_digit"][d]["recall"]) >= -5 for d in ("6", "7", "8"))}
        return c, all(c.values())
    met = {a: res[a]["40"]["all_five_screen"] for a in res}
    trends = {a: trend(a) for a in res}
    cont = (not any(met.values())) and any(t[1] for t in trends.values())
    return {"all_five_met_at_40": met, "trend_conditions": {a: t[0] for a, t in trends.items()}, "trend_all": {a: t[1] for a, t in trends.items()},
            "continue_to_80": bool(cont), "label_informed_budget_selection": True}
