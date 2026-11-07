# B28 settings, base checkpoints, and BP training of the same CNN class (squared error on one-hot labels, autograd SGD).
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import torch
import torch.nn.functional as F

import adaptation_data as ad
from pc_cnn import CNNPCNetwork
from train_base_cnn import tensor_sha256, training_tensors


PROJECT_ROOT = ad.PROJECT_ROOT
PHASE7 = PROJECT_ROOT / "results" / "phase7_gated_adaptation"
PHASE2 = PROJECT_ROOT / "results" / "phase2_cnn_baselines"
# B24 run: the PP cell reuses its seed models
B24_RUN = PHASE7 / "B24_gate_pool_010" / "run_20261026_214731_cloud"
MODELS = PROJECT_ROOT / "models" / "B28_bp_bases"
SEEDS = {"s99": 99, "s7": 7, "s42": 42, "s123": 123}
# Anchor (= replay) updates per base, matched to B24
UPDATES = {"s99": 2440, "s7": 2040, "s42": 2280, "s123": 2320}
ALPHAS = (0.05, 0.10)
ALPHA_POOL = 0.10
# Step-size product, graph weight λ_g, z-inference steps, k of the k-NN graph
PRODUCT = 0.4047278300555665
LAM_G = 5.758867046260919
STEPS = 500
K_GRAPH = 20
# BP base training: same epochs, batch and learning rate as the PC base
BASE_EPOCHS, BASE_BATCH, BASE_LR = 20, 4, 0.001
CHUNK_EPOCHS = 5
RISE_TOL = 1e-6
BOOT, BOOT_SEED = 1000, 2032
# Cell = (base, gate that builds the pool, adaptation rule); PP is B24 itself
# PP = all PC, BB = all BP; the mixed cells swap one factor
CELLS = {"PP": ("pc", "pc", "pc"), "BB": ("bp", "bp", "bp"), "BP-pcrule": ("bp", "bp", "pc"), "PC-bprule": ("pc", "pc", "bp"),
         "BP-pcpool": ("bp", "pc", "bp"), "PC-bppool": ("pc", "bp", "bp")}
NEW_CELLS = ("BB", "BP-pcrule", "PC-bprule", "BP-pcpool", "PC-bppool")
# Pairs that isolate the rule, the base, the gate and the features
COMPARISONS = {"pipeline BB - PP": ("BB", "PP"),
               "rule on PC base: PC-bprule - PP": ("PC-bprule", "PP"), "rule on BP base: BB - BP-pcrule": ("BB", "BP-pcrule"),
               "base under PC rule: BP-pcrule - PP": ("BP-pcrule", "PP"), "base under BP rule: BB - PC-bprule": ("BB", "PC-bprule"),
               "gate on BP base: BB - BP-pcpool": ("BB", "BP-pcpool"), "gate on PC base: PC-bprule - PC-bppool": ("PC-bprule", "PC-bppool"),
               "features, PC pool: BP-pcpool - PC-bprule": ("BP-pcpool", "PC-bprule"), "features, BP pool: BB - PC-bppool": ("BB", "PC-bppool")}
# New outputs 5–9, softmax temperature τ, batch size
NEW = slice(5, 10)
TAU = 0.1
BATCH_SIZE = 128


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_sha(state):
    return hashlib.sha256(b"".join(v.detach().contiguous().numpy().tobytes() for v in state.values())).hexdigest()


def save_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float))
    tmp.replace(path)


# --- Base checkpoints ---
# PC bases: seed 99 from T3, seeds 7/42/123 from T4 (epoch 20)
def pc_base_path(base):
    if base == "s99":
        return ad.BASE_S99
    return PROJECT_ROOT / "models" / "T4_training_budget_seeds" / f"cnn_pc_seed{SEEDS[base]}_T4_mask_on_epoch20.pth"


def bp_base_path(base):
    return MODELS / f"cnn_bp_seed{SEEDS[base]}_B28_epoch{BASE_EPOCHS}.pth"


def base_path(base, kind):
    return pc_base_path(base) if kind == "pc" else bp_base_path(base)


def load_model(path):
    return ad.load_model(path)


# Stored start of the PC base: same initial weights and batch orders for the BP base
def stored_start(base):
    s = SEEDS[base]
    if s == 99:
        r1 = PHASE2 / "T1_relu_mask_ablation" / "run_20261022_164318_cloud"
        r2 = PHASE2 / "T3_training_budget" / "run_20261022_180159_cloud"
    else:
        r1 = sorted((PHASE2 / "T2_relu_mask_seeds").glob(f"seed{s}_run_*_cloud"))[0]
        r2 = sorted((PHASE2 / "T4_training_budget_seeds").glob(f"seed{s}_run_*_cloud"))[0]
    return {"init": r1 / f"initial_state_seed{s}.pt", "orders_1_5": r1 / "batch_orders.pt", "log_1_5": r1 / "training_on.json",
            "orders_6_20": r2 / "batch_orders_epochs_6_20.pt", "log_6_20": r2 / "training_epochs_6_20.json"}


# --- BP training of the base (same network, data, orders, epochs) ---
def train_bp_base(base, run_dir):
    torch.set_num_threads(1)
    path = bp_base_path(base)
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    st = stored_start(base)
    orders = torch.cat([torch.load(st["orders_1_5"]), torch.load(st["orders_6_20"])])
    model = CNNPCNetwork()
    model.load_state_dict(torch.load(st["init"]))
    params = list(model.parameters())
    for p in params:
        p.requires_grad_(True)
    images, labels = training_tensors()
    if int(labels.max()) >= 5:
        raise SystemExit("training labels outside 0-4")
    onehot = F.one_hot(labels, 10).float()
    log = {"base": base, "seed": SEEDS[base], "start_parameters_sha256": state_sha(model.state_dict()), "orders_sha256": tensor_sha256(orders),
           "epochs": [], "batch_size": BASE_BATCH, "learning_rate": BASE_LR, "loss": "mean over batch of 0.5*||one_hot(label) - output||^2 (10 outputs)",
           "optimizer": "plain SGD, exact autograd gradients", "threads": 1, "n_train": len(images)}
    t0 = time.time()
    for e in range(orders.shape[0]):
        running, finite = 0.0, True
        for b in range(0, len(images), BASE_BATCH):
            idx = orders[e, b:b + BASE_BATCH]
            # Loss ½‖one_hot(label) − output‖² over all ten outputs; plain SGD with exact gradients
            out = model(images[idx])
            loss = 0.5 * (onehot[idx] - out).square().sum(1).mean()
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for p, g in zip(params, grads):
                    p -= BASE_LR * g
            running += loss.item() * len(idx)
            finite = finite and math.isfinite(loss.item())
        with torch.no_grad():
            acc = float((ad.forward_scores(model, images).argmax(1) == labels).float().mean())
        log["epochs"].append({"epoch": e + 1, "training_loss": running / len(images), "training_accuracy": acc, "finite": finite,
                              "seconds": round(time.time() - t0, 1)})
        print(f"[{base}] BP base epoch {e + 1}: loss {running / len(images):.5f} train acc {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save(state, path)
    log["checkpoint"] = str(path.relative_to(PROJECT_ROOT))
    log["checkpoint_sha256"] = sha256(path)
    log["all_finite"] = all(x["finite"] for x in log["epochs"])
    save_json(run_dir / "bases" / f"bp_{base}_training.json", log)
