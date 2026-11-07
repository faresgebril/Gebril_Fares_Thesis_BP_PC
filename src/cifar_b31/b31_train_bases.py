# B31 base training: PC (exact bias) and BP on the same CIFAR network, four seeds; stability rule.
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import torch
import torch.nn.functional as F

import adaptation_data as ad
from cifar_b31 import cifar_data as cd
from cifar_b31.cifar_models import CifarPCNetwork, CifarPCNetworkExactBias
from mnist_b28.b28_bp_base import save_json, sha256, state_sha


PROJECT_ROOT = cd.PROJECT_ROOT
ROOT = PROJECT_ROOT
MODELS = ROOT / "models" / "B31_cifar10"
B30_MODELS = ROOT / "models" / "B30_cifar10"
B30_TUNING = ROOT / "results" / "phase9_cifar10" / "B30_pc_bias_fix_and_lr_budget" / "tuning"
SEEDS = {"s99": 99, "s7": 7, "s42": 42, "s123": 123}
# Learning rates from the B30 validation search
LR = {"pc": 0.0001, "bp": 0.003}
WIDTH, BATCH, EPOCHS, KEEP = (32, 64), 4, 20, (5, 10, 15, 20)
# Stability rule: no drop > 10 pp after epoch 5; epoch-20 familiar-dev ≥ 40 %
DROP_PP, MIN_ACC = 10.0, 0.40


def rel(path):
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


# Base checkpoints: seed 99 from the B30 search, seeds 7/42/123 from B31
def base_path(base, kind):
    if base == "s99":
        return B30_MODELS / f"tune_{kind}_s99_lr{LR[kind]}_epoch20.pth"
    return MODELS / f"{kind}_{base}_epoch20.pth"


def epoch_orders(seed, n, epochs):
    g = torch.Generator().manual_seed(seed)
    return [torch.randperm(n, generator=g) for _ in range(epochs)]


# Familiar-dev accuracy over all ten outputs and over outputs 0–4
@torch.no_grad()
def accuracy(model, x, y):
    s = ad.forward_scores(model, x)
    return float((s.argmax(1) == y).float().mean()), float((s[:, :5].argmax(1) == y).float().mean())


# Feature size and output-step ratio per batch of 4 (training diagnostic)
def feature_stats(model, x, lr):
    with torch.no_grad():
        h = model.conv2.predict(model.conv1.predict(x)).flatten(1).double()
    q = torch.stack([torch.linalg.eigvalsh(hb @ hb.T).max() for hb in h.split(4)]) * lr / 4
    return {"feature_mean_sq_norm": float(h.square().sum(1).mean()), "step_ratio_median": float(q.median()),
            "step_share_above_2": float((q > 2).double().mean())}


def save_new(path, obj):
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, obj)


# --- Base training ---
def train(method, seed, epochs, data, labels, tag, keep):
    torch.set_num_threads(1)
    lr = LR[method]
    cls = CifarPCNetworkExactBias if method == "pc" else CifarPCNetwork
    torch.manual_seed(seed)
    model = cls(*WIDTH)
    start_sha = state_sha(model.state_dict())
    orders = epoch_orders(seed, len(data["base_x"]), epochs)
    x_all, y_all = data["base_x"], labels["base_y"]
    onehot = F.one_hot(y_all, 10).float()
    params = list(model.parameters())
    MODELS.mkdir(parents=True, exist_ok=True)
    latest = MODELS / f"{tag}_latest.pt"
    log = {"method": method, "pc_class": cls.__name__, "seed": seed, "lr": lr, "width": list(WIDTH), "batch": BATCH, "epochs": epochs,
           "start_parameters_sha256": start_sha, "epochs_log": []}
    start = 0
    if latest.exists():
        c = torch.load(latest, weights_only=False)
        model.load_state_dict(c["state"])
        log, start = c["log"], c["epoch"]
        print(f"[{tag}] resumed after epoch {start}", flush=True)
    for e in range(start, epochs):
        t0 = time.time()
        running = 0.0
        # PC: clamp image and one-hot label, infer hidden states, local learning (exact bias)
        if method == "pc":
            for p in params:
                p.requires_grad_(False)
            with torch.no_grad():
                for b in range(0, len(x_all), BATCH):
                    idx = orders[e][b:b + BATCH]
                    model.initialize_states(x_all[idx], y_all[idx])
                    model.infer()
                    en = model.energy()
                    model.learn(learning_rate=lr)
                    running += float(en) * len(idx)
        # BP: ½‖one_hot − output‖², autograd SGD
        else:
            for p in params:
                p.requires_grad_(True)
            for b in range(0, len(x_all), BATCH):
                idx = orders[e][b:b + BATCH]
                loss = 0.5 * (onehot[idx] - model(x_all[idx])).square().sum(1).mean()
                grads = torch.autograd.grad(loss, params)
                with torch.no_grad():
                    for p, g in zip(params, grads):
                        p -= lr * g
                running += float(loss.detach()) * len(idx)
            for p in params:
                p.requires_grad_(False)
        secs = time.time() - t0
        finite = math.isfinite(running) and all(bool(torch.isfinite(p).all()) for p in params)
        acc10, acc5 = accuracy(model, data["fdev_x"], labels["fdev_y"])
        rec = {"epoch": e + 1, "train_objective": running / len(x_all), "familiar_dev_accuracy": acc10, "familiar_dev_closed_set_accuracy": acc5,
               "finite": finite, "seconds": round(secs, 1),
               "bias_norms": [float(model.conv1.conv.bias.norm()), float(model.conv2.conv.bias.norm()), float(model.output_layer.linear.bias.norm())]}
        if finite:
            rec.update(feature_stats(model, data["fdev_x"][:500], lr))
        log["epochs_log"].append(rec)
        print(f"[{tag}] epoch {e + 1}: fdev {acc10:.4f} feat {rec.get('feature_mean_sq_norm', float('nan')):.0f} "
              f"step>2 {rec.get('step_share_above_2', float('nan')):.2f} {secs:.0f}s", flush=True)
        if e + 1 in keep:
            path = MODELS / f"{tag}_epoch{e + 1:02d}.pth"
            if path.exists():
                raise SystemExit(f"{path} exists; not overwriting")
            torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, path)
            log.setdefault("checkpoints", {})[str(e + 1)] = {"path": rel(path), "sha256": sha256(path)}
        tmp = Path(str(latest) + ".tmp")
        torch.save({"state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "epoch": e + 1, "log": log}, tmp)
        tmp.replace(latest)
        if not finite:
            break
    log["all_finite"] = all(r["finite"] for r in log["epochs_log"])
    return model, log


# --- Stability rule ---
def same_state(a, b):
    return all(torch.equal(a[k], b[k]) for k in a) and set(a) == set(b)


def base_log(method, base, run_dir):
    if base == "s99":
        return json.loads((B30_TUNING / f"{method}_s99_lr{LR[method]}.json").read_text())
    return json.loads((run_dir / "bases" / f"{method}_{base}_training.json").read_text())


def stability(run_dir):
    out = {"rule": {"S1": "every epoch finite", "S2": f"no epoch-to-epoch familiar-dev drop > {DROP_PP} pp after epoch 5",
                    "S3": f"epoch-20 familiar-dev >= {100 * MIN_ACC:.0f}%"}, "bases": {}}
    for base in SEEDS:
        for method in ("pc", "bp"):
            log = base_log(method, base, run_dir)
            accs = [r["familiar_dev_accuracy"] for r in log["epochs_log"]]
            drops = [100 * (a - b_) for a, b_ in zip(accs[4:-1], accs[5:])]
            s1 = log["all_finite"] and len(accs) == EPOCHS
            s2 = s1 and max(drops) <= DROP_PP
            s3 = s1 and accs[-1] >= MIN_ACC
            last = log["epochs_log"][-1]
            out["bases"][f"{method}_{base}"] = {"S1": bool(s1), "S2": bool(s2), "S3": bool(s3), "pass": bool(s1 and s2 and s3),
                                                "epochs": len(accs), "epoch20_fdev": accs[-1] if s1 else None,
                                                "max_drop_after_epoch5_pp": max(drops) if drops else None,
                                                "epoch20_feature_mean_sq_norm": last.get("feature_mean_sq_norm"),
                                                "epoch20_step_share_above_2": last.get("step_share_above_2"),
                                                "tuning_seed": base == "s99", "checkpoint": rel(base_path(base, method)),
                                                "checkpoint_sha256": sha256(base_path(base, method)) if base_path(base, method).exists() else None}
    out["all_pass"] = all(v["pass"] for v in out["bases"].values())
    out["stage2_allowed"] = out["all_pass"]
    return out
