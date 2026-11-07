# B28 discovery: adapt output rows 5–9 of a base on a gated pool, with the PC rule (B24) or its BP counterpart.
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import torch

import adaptation_data as ad
from mnist_b24 import b24_frozen_states as b24
from mnist_b28.b28_bp_base import (BATCH_SIZE, CELLS, CHUNK_EPOCHS, K_GRAPH, LAM_G, NEW, PRODUCT, STEPS, TAU, UPDATES, base_path,
                                   load_model, save_json, sha256)
from mnist_b28.b28_detection import pool_mask


# Batch-order seeds (B8 order = seeds 2030/2031), replay seed, epochs of the calibration plans
SEED, REPLAY_SEED = 2030, 2031
ORDERS = {"B8 order": (None, None), "seed A": (3030, 3031), "seed B": (4030, 4031)}
CALIBRATION_EPOCHS = 10
ANCHOR_FACTOR = max(1.0, 0.5 / TAU)
P1_THREADS, P2_THREADS = 2, 1


# --- Features and fixed parts ---
# conv2 features h2 of the forward pass
@torch.no_grad()
def conv2_features(model, images):
    return torch.cat([torch.flatten(model.conv2.predict(model.conv1.predict(images[i:i + 1024])), 1)
                      for i in range(0, len(images), 1024)])


# conv1, conv2 and output rows 0–4 must stay unchanged
def frozen_snapshot(model):
    return {
        "conv1": [t.clone() for t in model.conv1.conv.parameters()],
        "conv2": [t.clone() for t in model.conv2.conv.parameters()],
        "old_rows_weight": model.output_layer.linear.weight[:5].clone(),
        "old_rows_bias": model.output_layer.linear.bias[:5].clone(),
    }


def frozen_unchanged(model, snapshot):
    return (all(torch.equal(a, b) for a, b in zip(snapshot["conv1"], model.conv1.conv.parameters()))
            and all(torch.equal(a, b) for a, b in zip(snapshot["conv2"], model.conv2.conv.parameters()))
            and torch.equal(snapshot["old_rows_weight"], model.output_layer.linear.weight[:5])
            and torch.equal(snapshot["old_rows_bias"], model.output_layer.linear.bias[:5]))


# --- Batch plan ---
# One random permutation of the pool per epoch
def epoch_orders(n, oname, epochs):
    order_seed, _ = ORDERS[oname]
    g = torch.Generator().manual_seed(SEED if order_seed is None else order_seed)
    return [torch.randperm(n, generator=g) for _ in range(epochs)]


# Anchor batches of 128 pool images, each paired with as many replay images
def plan(n, n_replay, oname, epochs):
    orders = epoch_orders(n, oname, epochs)
    rs = ORDERS[oname][1]
    rg = torch.Generator().manual_seed(REPLAY_SEED if rs is None else rs)
    out = []
    for e, order in enumerate(orders, start=1):
        ro = torch.randperm(n_replay, generator=rg)
        cursor = 0
        for j, s in enumerate(range(0, n, BATCH_SIZE)):
            a = order[s:s + BATCH_SIZE]
            r = ro[cursor:cursor + len(a)]
            cursor += len(a)
            out.append({"epoch": e, "batch": j, "anchors": a, "replay": r})
    return out


# Exactly U updates; when the pool is larger than the replay pool, the replay order restarts
def make_plan(n, n_rep, u):
    k = -(-n // BATCH_SIZE)
    e, r = divmod(u, k)
    if n <= n_rep:
        return plan(n, n_rep, "B8 order", e + (1 if r else 0))[:u]
    orders = epoch_orders(n, "B8 order", e + (1 if r else 0))
    rg = torch.Generator().manual_seed(REPLAY_SEED)
    ro, cursor, out = torch.randperm(n_rep, generator=rg), 0, []
    for ep, order in enumerate(orders, start=1):
        for j, s in enumerate(range(0, n, BATCH_SIZE)):
            a = order[s:s + BATCH_SIZE]
            if cursor + len(a) > n_rep:
                ro, cursor = torch.randperm(n_rep, generator=rg), 0
            out.append({"epoch": ep, "batch": j, "anchors": a, "replay": ro[cursor:cursor + len(a)]})
            cursor += len(a)
    return out[:u]


# --- Centre μ and step size η (B17/B20 rule, as in B24) ---
# Largest eigenvalue of the centred Gram matrix (hc hcᵀ + 11ᵀ)/B
def gram_q(h, mu):
    hc = h.double() - mu.double()
    size = h.size(0)
    g = (hc @ hc.T + torch.ones(size, size, dtype=torch.float64)) / size
    return float(torch.linalg.eigvalsh(g)[-1])


def plan_bounds(plan, features, replay_features, mu):
    rows = []
    for p in plan:
        qa = gram_q(features[p["anchors"]], mu)
        qr = gram_q(replay_features[p["replay"]], mu)
        rows.append({"epoch": p["epoch"], "batch": p["batch"], "size": len(p["anchors"]), "q_anchor": qa, "q_replay": qr,
                     "bound_anchor": ANCHOR_FACTOR * qa, "bound_replay": qr})
    return rows


# L = largest bound over three order plans of 10 epochs
def calibrate(features, replay_features, n_replay, mu):
    plans, bounds, best = {}, {}, (-1.0, None)
    for oname in ORDERS:
        plans[oname] = plan(len(features), n_replay, oname, CALIBRATION_EPOCHS)
        bounds[oname] = plan_bounds(plans[oname], features, replay_features, mu)
        for r in bounds[oname]:
            for kind in ("anchor", "replay"):
                v = r[f"bound_{kind}"]
                if v > best[0]:
                    best = (v, {"order": oname, "epoch": r["epoch"], "batch": r["batch"], "kind": kind, "size": r["size"]})
    return plans, bounds, best[0], best[1]


# μ = ½(pool mean + replay mean); η = min(1, PRODUCT)/L
def calibrate_base(data, rf, product):
    torch.set_num_threads(P1_THREADS)
    mu = ad.centre(data["features"], rf)
    plans, bounds, l_new, arg = calibrate(data["features"], rf, len(data["replay_images"]), mu)
    return mu, plans, bounds, l_new, arg, min(1.0, product) / l_new


# --- Cell setup ---
# Pool, μ, η and level targets t(x) for one base × pool combination
def setup_cell(base, base_kind, pool_kind, run_dir, data, sc):
    path = run_dir / "setups" / f"{base}_{base_kind}base_{pool_kind}pool.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    torch.set_num_threads(1)
    model = load_model(base_path(base, base_kind))
    mask = torch.as_tensor(pool_mask(sc, pool_kind))
    pool_x = data["stream_x"][mask]
    feats = conv2_features(model, pool_x)
    rf = conv2_features(model, data["replay_x"])
    t0 = time.time()
    if len(pool_x) > len(data["replay_x"]):
        raise SystemExit(f"{base} {base_kind}/{pool_kind}: pool {len(pool_x)} larger than the replay pool; the B17 calibration plan needs an addendum")
    mu, _, _, l_new, arg, eta = calibrate_base({"features": feats, "replay_images": data["replay_x"]}, rf, PRODUCT)
    torch.set_num_threads(1)
    targets = b24.level_targets(model, feats)
    out = {"base": base, "base_kind": base_kind, "pool_kind": pool_kind, "mask": mask, "mu": mu, "eta": float(eta), "L": float(l_new), "L_argmax": arg,
           "targets": targets, "n_pool": int(mask.sum()), "base_sha256": sha256(base_path(base, base_kind)), "seconds": round(time.time() - t0, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


# --- Adaptation: PC rule (B24) or BP rule ---
def bp_error(model, images, j_batch, lam_g, t_target, double=False):
    # BP rule: no z inference; loss on y = W_new·h2 + b_new directly: (5/2)(t − mean y)² + λ_g·J(softmax(y/τ))
    with torch.no_grad():
        model.initialize_states(images, target=None)
        h = model.output_layer.lower_state
        y0 = b24.new_outputs(model)
    y = (y0.double() if double else y0.clone()).requires_grad_(True)
    level = (t_target.double() if double else t_target) - y.mean(1)
    graph = j_batch(torch.softmax(y / TAU, 1))
    loss = (0.5 * 5 * level.square()).mean() + lam_g * (graph if double else graph.float())
    # Error for the centred update: e = −N·∂loss/∂y
    g = torch.autograd.grad(loss, y)[0]
    return -images.size(0) * g, h, loss


def adapt(model, pool_images, pool_features, graph, targets, replay_images, rule, plan, kind, start, stop, rows, store=None):
    new = NEW
    for i in range(start, stop):
        q = plan[i]
        a, r = q["anchors"], q["replay"]
        with torch.no_grad():
            sig_all = b24.forward_sigma(model, pool_features)
        j_batch = b24.ncut_batch(a, graph, sig_all)
        t_target = targets[a].clone()
        # PC rule: B24 update (z inference with h1, h2 frozen, then local row update)
        if kind == "pc":
            z, info = b24.ncut_inference(model, pool_images[a], len(a), j_batch, LAM_G, 0.0, STEPS, t_target)
            rows.append([int(info["steps_with_increase"]), float(info["max_relative_increase"])])
            if store is not None:
                store[q["epoch"] - 1][a] = torch.softmax(z, dim=1)[:len(a)]
            b24.anchor_learn(model, z, len(a), rule, t_target)
        else:
            # BP rule: same centred row update with the BP error
            e, h, _ = bp_error(model, pool_images[a], j_batch, LAM_G, t_target)
            dw, db = b24.rule_deltas(e, h, rule)
            with torch.no_grad():
                model.output_layer.linear.weight[new] += dw
                model.output_layer.linear.bias[new] += db
            rows.append([0, 0.0])
        # Replay: forward states, target 0 for outputs 5–9
        target = b24.replay_forward(model, replay_images[r])
        b24.replay_learn(model, target, rule)
    return model


# --- Running a cell ---
# Graph, centred rule {μ, η} and plan for one cell
def cell_inputs(base, cell, run_dir, data, sc):
    base_kind, pool_kind, rule_kind = CELLS[cell]
    setup = setup_cell(base, base_kind, pool_kind, run_dir, data, sc)
    model0 = load_model(base_path(base, base_kind))
    pool_x = data["stream_x"][setup["mask"]]
    feats = conv2_features(model0, pool_x)
    graph = b24.ncut_setup(feats, K_GRAPH)
    rule = {"name": "centred", "mu": "fixed", "mu_vector": setup["mu"], "lr": setup["eta"]}
    plan = make_plan(len(pool_x), len(data["replay_x"]), UPDATES[base])
    return model0, pool_x, feats, graph, setup, rule, plan, rule_kind


# Runs U updates in 5-epoch chunks (resumable); writes model.pth and train.json
def run_cell(base, cell, run_dir, data, sc):
    torch.set_num_threads(1)
    folder = run_dir / "cells" / f"{base}_{cell}"
    if (folder / "model.pth").exists():
        print(f"{base} {cell}: done already", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    model0, pool_x, feats, graph, setup, rule, plan, kind = cell_inputs(base, cell, run_dir, data, sc)
    n, u = len(pool_x), UPDATES[base]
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
           "batches_per_epoch": k, "E": u // k, "r": u % k, "epochs_equivalent": u / k, "anchor_updates": len(rows),
           "replay_updates": len(rows), "replay_rollover": n > len(data["replay_x"]), "eta": setup["eta"], "L": setup["L"],
           "mu_norm": float(setup["mu"].norm()), "mean_level_target": float(setup["targets"].mean()),
           "frozen_unchanged": bool(frozen_unchanged(model, snapshot)), "finite": finite,
           "inference_batches_with_rise": len(rises), "inference_max_relative_rise": float(max([r[1] for r in rows] + [0.0])),
           "train_seconds": round(secs, 1), "threads": 1}
    rec["valid"] = (rec["anchor_updates"] == u and rec["frozen_unchanged"] and finite and (kind == "bp" or len(rises) == 0))
    torch.save({kk: v.clone() for kk, v in model.state_dict().items()}, folder / "model.pth")
    save_json(folder / "train.json", rec)
    print(f"{base} {cell}: valid {rec['valid']} | {rec['train_seconds']}s", flush=True)
