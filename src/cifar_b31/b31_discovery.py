# B31 discovery on CIFAR-10: the six B28 cells (base × gate × rule) on each of the four seeds.
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import numpy as np
import torch

import novelty_gate as ng
from cifar_b31.b31_train_bases import WIDTH, base_path
from cifar_b31.cifar_models import load_model
from mnist_b24 import b24_frozen_states as b24
from mnist_b28.b28_bp_base import BATCH_SIZE, CELLS, CHUNK_EPOCHS, K_GRAPH, PRODUCT, save_json, sha256
from mnist_b28.b28_detection import SCORE_FNS, msp_scores
from mnist_b28.b28_discovery import adapt, calibrate_base, conv2_features, frozen_snapshot, frozen_unchanged, make_plan


ALPHAS, ALPHA_POOL = (0.05, 0.10), 0.10
METHODS = ("pc", "bp")


# Width is fixed at (32, 64) in B31
def decision(run_dir):
    return {"width": list(WIDTH), "lr": None, "stop": False}


# --- Scores, thresholds and pools ---
# PC and BP scores of both bases on calibration, familiar-dev, held-out and stream images
def scores(base, run_dir, data):
    torch.set_num_threads(1)
    width = tuple(decision(run_dir)["width"])
    out, timing = {}, {}
    for bk in METHODS:
        model = load_model(base_path(base, bk), width)
        for sk in METHODS:
            t0 = time.time()
            for name in ("cal", "fdev", "held", "stream"):
                out[f"{bk}base_{sk}score_{name}"] = SCORE_FNS[sk](model, data[f"{name}_x"]).numpy()
            timing[f"{bk}base_{sk}score_seconds"] = round(time.time() - t0, 1)
            timing[f"{bk}base_{sk}score_images"] = int(sum(len(data[f"{n}_x"]) for n in ("cal", "fdev", "held", "stream")))
            print(f"[{base}] {bk} base / {sk} score {timing[f'{bk}base_{sk}score_seconds']}s", flush=True)
        for name in ("fdev", "held"):
            out[f"{bk}base_msp_{name}"] = msp_scores(model, data[f"{name}_x"]).numpy()
    (run_dir / "scores").mkdir(exist_ok=True)
    np.savez_compressed(run_dir / "scores" / f"scores_{base}.npz", **out)
    save_json(run_dir / "scores" / f"timing_{base}.json", timing)
    return out


def load_scores(run_dir, base):
    return dict(np.load(run_dir / "scores" / f"scores_{base}.npz"))


def thresholds(sc, bk, sk):
    return {a: ng.conformal_threshold(sc[f"{bk}base_{sk}score_cal"], a) for a in ALPHAS}


def pool_mask(sc, gate_kind, alpha=ALPHA_POOL):
    return sc[f"{gate_kind}base_{gate_kind}score_stream"] > thresholds(sc, gate_kind, gate_kind)[alpha]


# Update budget U = 40 epochs of the α = 0.05 PC pool (B24 rule)
def budget(sc):
    n05 = int(pool_mask(sc, "pc", 0.05).sum())
    return {"n_pc_pool_alpha_005": n05, "U": 40 * (-(-n05 // BATCH_SIZE)), "rule": "U = 40 * ceil(n_0.05 / 128), PC base's PC gate (B24)"}


# --- Cells ---
# Pool, μ, η and level targets (skipped if the pool is larger than the replay pool)
def setup_cell(base, bk, pk, run_dir, data, sc):
    path = run_dir / "setups" / f"{base}_{bk}base_{pk}pool.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    torch.set_num_threads(1)
    width = tuple(decision(run_dir)["width"])
    model = load_model(base_path(base, bk), width)
    mask = torch.as_tensor(pool_mask(sc, pk))
    pool_x = data["stream_x"][mask]
    out = {"base": base, "base_kind": bk, "pool_kind": pk, "mask": mask, "n_pool": int(mask.sum()), "n_replay": len(data["replay_x"])}
    if len(pool_x) > len(data["replay_x"]):
        out["skipped"] = "pool larger than the replay pool"
    else:
        t0 = time.time()
        feats = conv2_features(model, pool_x)
        rf = conv2_features(model, data["replay_x"])
        mu, _, _, l_new, arg, eta = calibrate_base({"features": feats, "replay_images": data["replay_x"]}, rf, PRODUCT)
        torch.set_num_threads(1)
        out.update({"mu": mu, "eta": float(eta), "L": float(l_new), "L_argmax": arg, "targets": b24.level_targets(model, feats),
                    "seconds": round(time.time() - t0, 1)})
    out["base_sha256"] = sha256(base_path(base, bk))
    (run_dir / "setups").mkdir(exist_ok=True)
    torch.save(out, path)
    return out


def cell_inputs(base, cell, run_dir, data, sc):
    bk, pk, rk = CELLS[cell]
    setup = setup_cell(base, bk, pk, run_dir, data, sc)
    if "skipped" in setup:
        return None
    model0 = load_model(base_path(base, bk), tuple(decision(run_dir)["width"]))
    pool_x = data["stream_x"][setup["mask"]]
    feats = conv2_features(model0, pool_x)
    graph = b24.ncut_setup(feats, K_GRAPH)
    rule = {"name": "centred", "mu": "fixed", "mu_vector": setup["mu"], "lr": setup["eta"]}
    u = json.loads((run_dir / "setups" / f"{base}_budget.json").read_text())["U"]
    plan = make_plan(len(pool_x), len(data["replay_x"]), u)
    return model0, pool_x, feats, graph, setup, rule, plan, rk, u


# Same adaptation as B28 (adapt), U updates in 5-epoch chunks
def run_cell(base, cell, run_dir, data, sc):
    torch.set_num_threads(1)
    folder = run_dir / "cells" / f"{base}_{cell}"
    if (folder / "model.pth").exists() or (folder / "skipped.json").exists():
        print(f"{base} {cell}: done already", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    inp = cell_inputs(base, cell, run_dir, data, sc)
    if inp is None:
        save_json(folder / "skipped.json", {"reason": "pool larger than the replay pool (protocol section 6)"})
        return
    model0, pool_x, feats, graph, setup, rule, plan, kind, u = inp
    n = len(pool_x)
    k = -(-n // BATCH_SIZE)
    seg = CHUNK_EPOCHS * k
    snapshot = frozen_snapshot(model0)
    model, start, rows, secs = copy.deepcopy(model0), 0, [], 0.0
    ck = sorted(folder.glob("chunk_*.pt"))
    if ck:
        saved = torch.load(ck[-1], weights_only=False)
        model.load_state_dict(saved["state"])
        start, rows, secs = saved["done"], saved["rows"], saved["seconds"]
        print(f"{base} {cell}: resumed at update {start}", flush=True)
    while start < u:
        stop = min(start + seg, u)
        t0 = time.time()
        adapt(model, pool_x, feats, graph, setup["targets"], data["replay_x"], rule, plan, kind, start, stop, rows)
        secs += time.time() - t0
        start = stop
        torch.save({"state": {kk: v.clone() for kk, v in model.state_dict().items()}, "done": start, "rows": rows, "seconds": secs},
                   folder / f"chunk_{start:05d}.pt")
        print(f"{base} {cell}: {start}/{u} updates ({secs:.0f}s)", flush=True)
    finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    rises = [r for r in rows if r[0] > 0]
    rec = {"base": base, "cell": cell, "base_kind": CELLS[cell][0], "pool_kind": CELLS[cell][1], "rule": kind, "n_pool": n, "U": u,
           "batches_per_epoch": k, "E": u // k, "r": u % k, "epochs_equivalent": u / k, "anchor_updates": len(rows), "replay_updates": len(rows),
           "eta": setup["eta"], "L": setup["L"], "mu_norm": float(setup["mu"].norm()), "mean_level_target": float(setup["targets"].mean()),
           "frozen_unchanged": bool(frozen_unchanged(model, snapshot)), "finite": finite, "inference_batches_with_rise": len(rises),
           "inference_max_relative_rise": float(max([r[1] for r in rows] + [0.0])), "train_seconds": round(secs, 1), "threads": 1}
    rec["valid"] = rec["anchor_updates"] == u and rec["frozen_unchanged"] and finite and (kind == "bp" or len(rises) == 0)
    torch.save({kk: v.clone() for kk, v in model.state_dict().items()}, folder / "model.pth")
    save_json(folder / "train.json", rec)
    print(f"{base} {cell}: valid {rec['valid']} | {rec['train_seconds']}s", flush=True)
