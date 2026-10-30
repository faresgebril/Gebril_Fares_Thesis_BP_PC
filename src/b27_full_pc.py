# B27: full hidden-state PC adaptation; condition A = confidence/diversity, B = paired information.
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

import adaptation_data as ad
from data import ood_val_loader, train_loader


PHASE7 = ad.PROJECT_ROOT / "results" / "phase7_gated_adaptation"
# B24 run that supplies the α = 0.10 pool
B24_RUN = PHASE7 / "B24_gate_pool_010" / "run_20261026_214731_cloud"
B24_TABLES = B24_RUN / "diagnostics" / "tables_s99.npz"
# A = confidence_diversity, B = paired_information
ARMS = ("paired_information", "confidence_diversity")
# τ temperature, λ regularizer weight, ρ JS weight, SMOOTH joint smoothing, LEVEL_C level weight
TAU, LAM, RHO, SMOOTH, LEVEL_C = 0.1, 0.1599031419835917, 1.0, 1e-12, 5.0
# Inference steps (anchor/replay), first step size, max step halvings, accepted relative rise
T_ANCHOR, T_REPLAY, STEP0, MAX_HALVE, RISE_REL = 500, 10, 0.1, 12, 1e-8
BATCH, ETA_CAP = 128, 0.032
EPOCHS, EPOCHS_MAX = 40, 80
ORDER_SEED, REPLAY_SEED, VIEW_SEED, INIT_SEED, PROBE_SEED = 2030, 2031, 2033, 99, 2034
# New outputs 5–9
NEW = slice(5, 10)
PROBE_EVERY = 5
# Power-iteration seed for the conv2 curvature
CHECK_SEED = 2035


def tensor_hash(*ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


# --- Inputs: pool, replay images, base ---
def load_train_data(run_dir=None):
    split = torch.load(ad.SPLIT_FILE, weights_only=False)
    sf, _ = ad.stack(Subset(train_loader.dataset, split["familiar_stream_train_indices"]))
    su, _ = ad.stack(Subset(ood_val_loader.dataset, split["unseen_adaptation_indices"]))
    stream = torch.cat([sf, su])[torch.tensor(split["stream_order"])]
    if run_dir is None:
        pool_idx = np.flatnonzero(np.load(B24_TABLES)["stream_flag10"])
    else:
        pool_idx = np.load(Path(run_dir) / "inputs" / "pool_mask.npz")["pool_stream_index"]
    rx, ry = ad.stack(Subset(train_loader.dataset, ad.replay_pool_indices(split)))
    base = ad.load_model(ad.BASE_S99)
    return {"pool": stream[torch.tensor(pool_idx)], "pool_stream_index": pool_idx, "replay_x": rx, "replay_y": ry, "base": base}


@torch.no_grad()
def conv2_features(model, x):
    return torch.cat([torch.flatten(model.conv2.predict(model.conv1.predict(x[i:i + 1024])), 1) for i in range(0, len(x), 1024)])


# New rows 5–9: common row mean kept + fixed random contrasts (pool contrast RMS = τ)
def initialize_new_rows(base_w, base_b, pool_features, seed=INIT_SEED, tau=TAU):
    w, b, h = [np.asarray(a, dtype=np.float64) for a in (base_w, base_b, pool_features)]
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(w.shape)
    r -= r.mean(axis=0, keepdims=True)
    mu = h.mean(axis=0)
    rms = float(np.sqrt(np.mean(((h - mu) @ r.T) ** 2)))
    delta = r * (tau / rms)
    return w.mean(axis=0, keepdims=True) + delta, b.mean() - delta @ mu


def initial_model(base, pool):
    m = copy.deepcopy(base)
    feats = conv2_features(base, pool)
    w, b = initialize_new_rows(base.output_layer.linear.weight[NEW].numpy(), base.output_layer.linear.bias[NEW].numpy(), feats.numpy())
    with torch.no_grad():
        m.output_layer.linear.weight[NEW] = torch.tensor(w, dtype=torch.float32)
        m.output_layer.linear.bias[NEW] = torch.tensor(b, dtype=torch.float32)
    return m


# --- Adaptation objectives: R for condition A or B ---
# vjp: Jᵀg of the softmax, p ⊙ (g − ⟨p, g⟩)
def vjp(p, g):
    return p * (g - (p * g).sum(1, keepdim=True))


def regularizer(z, arm):
    z = z.double()
    lp = torch.log_softmax(z, 1)
    p = lp.exp()
    n, c = p.shape
    # A: R = mean H(p) − H(mean p)
    if arm == "confidence_diversity":
        log_m = torch.logsumexp(lp, 0, keepdim=True) - math.log(n)
        m = log_m.exp()
        cond = -(p * lp).sum(1).mean()
        marg = -(m * log_m).sum()
        return cond - marg, vjp(p, (log_m - lp) / n), {"mean_H": float(cond), "H_mean": float(marg)}
    # B: R = −I(P) + ρ·mean JS(pᴬ, pᴮ); P = symmetrised joint of the two views
    b = n // 2
    pa, pb, la, lb = p[:b], p[b:], lp[:b], lp[b:]
    norm = 1.0 + c * c * SMOOTH
    joint = ((pa.T @ pb + pb.T @ pa) / (2 * b) + SMOOTH) / norm
    lr = joint.log() - joint.sum(1, keepdim=True).log() - joint.sum(0, keepdim=True).log()
    info = (joint * lr).sum()
    gj = (-lr + 1.0) / norm
    gj = 0.5 * (gj + gj.T)
    gpa, gpb = pb @ gj.T / b, pa @ gj / b
    lm = torch.logaddexp(la, lb) - math.log(2.0)
    js = (pa * (la - lm) + pb * (lb - lm)).sum(1).mean() / 2
    gpa = gpa + RHO * (la - lm) / (2 * b)
    gpb = gpb + RHO * (lb - lm) / (2 * b)
    return -info + RHO * js, torch.cat([vjp(pa, gpa), vjp(pb, gpb)]), {"MI": float(info), "JS": float(js)}


# --- Anchor energy and state forces ---
# Ctx: batch input x, level target t, condition, λ; pred1 = conv1 prediction of x (fixed)
class Ctx:
    def __init__(self, model, x, t, arm, lam):
        self.model, self.x, self.t, self.arm, self.lam = model, x, t.double(), arm, lam
        with torch.no_grad():
            self.pred1 = model.conv1.predict(x)


# y = W_new·h2 + b_new
def new_out(model, h2):
    return torch.flatten(h2, 1) @ model.output_layer.linear.weight[NEW].T + model.output_layer.linear.bias[NEW]


def energy(ctx, h1, h2, z, raw2=None):
    m = ctx.model
    if raw2 is None:
        raw2 = m.conv2.conv(h1)
    # E = mean[½(‖e1‖² + ‖e2‖²) + τ·KL(p‖σ) + (LEVEL_C/2)(mean y − t)²] + λR;  p = softmax(z), σ = softmax(y/τ)
    e1, e2 = h1 - ctx.pred1, h2 - F.relu(raw2)
    y = new_out(m, h2).double()
    hid = 0.5 * (e1.double().square().flatten(1).sum(1) + e2.double().square().flatten(1).sum(1))
    lp, lq = torch.log_softmax(z.double(), 1), torch.log_softmax(y / TAU, 1)
    kl = TAU * (lp.exp() * (lp - lq)).sum(1)
    d = y.mean(1) - ctx.t
    level = 0.5 * LEVEL_C * d.square()
    r, gr, info = regularizer(z, ctx.arm) if ctx.lam else (torch.zeros((), dtype=torch.float64), None, {})
    total = (hid + kl + level).mean() + ctx.lam * r
    return float(total), {"hidden": float(hid.mean()), "kl": float(kl.mean()), "level": float(level.mean()), "R": float(r), "gR": gr, **info, "raw2": raw2}


def forces(ctx, h1, h2, z, raw2, gr):
    # N·∂E/∂state for z, h2, h1; e_out = (t − mean y) + p − σ
    m = ctx.model
    n = z.size(0)
    mask = (raw2 > 0).to(h1.dtype)
    e1, e2 = h1 - ctx.pred1, h2 - F.relu(raw2)
    y = new_out(m, h2).double()
    lp, lq = torch.log_softmax(z.double(), 1), torch.log_softmax(y / TAU, 1)
    p, sig = lp.exp(), lq.exp()
    e_out = (ctx.t - y.mean(1))[:, None] + p - sig
    gz = TAU * vjp(p, lp - lq)
    if ctx.lam:
        gz = gz + n * ctx.lam * gr
    fh2 = e2 - (e_out.to(h2.dtype) @ m.output_layer.linear.weight[NEW]).reshape(h2.shape)
    fh1 = e1 - F.conv_transpose2d(e2 * mask, m.conv2.conv.weight, stride=m.conv2.conv.stride, padding=m.conv2.conv.padding, output_padding=1)
    return fh1, fh2, gz.to(z.dtype), e_out


# --- Hidden-state inference ---
class Invalid(Exception):
    pass


@torch.no_grad()
def anchor_inference(model, base, xa, xb, arm, lam=LAM, steps=T_ANCHOR, trace_every=0):
    x = torch.cat([xa, xb])
    # t(x) = max over outputs 0–4 of the frozen base (fixed level target)
    t = ad.forward_scores(base, x.float())[:, :5].max(1).values.to(x.dtype)
    ctx = Ctx(model, x, t, arm, lam)
    # Start from the forward pass
    h1 = ctx.pred1.clone()
    raw2 = model.conv2.conv(h1)
    h2 = F.relu(raw2)
    z = new_out(model, h2) / TAU
    start = (h1.clone(), h2.clone(), z.clone())
    e, parts = energy(ctx, h1, h2, z, raw2)
    e0, step, halvings, trace, rises = e, STEP0, 0, [e], 0
    for s in range(steps):
        fh1, fh2, gz, _ = forces(ctx, h1, h2, z, raw2, parts["gR"])
        if not (fh1.any() or fh2.any() or gz.any()):
            break
        # Simultaneous step of h1, h2, z; halve the step if E rises
        for _ in range(MAX_HALVE + 1):
            c1 = (h1 - step * fh1).clamp(min=0.0)
            c2 = (h2 - step * fh2).clamp(min=0.0)
            cz = z - step * gz
            ec, pc = energy(ctx, c1, c2, cz)
            if math.isfinite(ec) and ec <= e + RISE_REL * max(1.0, abs(e)):
                break
            step *= 0.5
            halvings += 1
        else:
            raise Invalid(f"no acceptable state step at step {s}")
        if ec > e:
            rises += 1
        h1, h2, z, raw2, e, parts = c1, c2, cz, pc["raw2"], ec, pc
        if trace_every and (s + 1) % trace_every == 0:
            trace.append(e)
    if not (torch.isfinite(h1).all() and torch.isfinite(h2).all() and torch.isfinite(z).all()):
        raise Invalid("non-finite states")
    fh1, fh2, gz, e_out = forces(ctx, h1, h2, z, raw2, parts["gR"])
    info = {"energy_start": e0, "energy_end": e, "halvings": halvings, "final_step": step, "accepted_within_tolerance_rises": rises,
            "force_h1": float(fh1.flatten(1).norm(dim=1).mean()), "force_h2": float(fh2.flatten(1).norm(dim=1).mean()), "force_z": float(gz.norm(dim=1).mean()),
            "disp_h1": float((h1 - start[0]).flatten(1).norm(dim=1).mean()), "disp_h2": float((h2 - start[1]).flatten(1).norm(dim=1).mean()),
            "disp_z": float((z - start[2]).norm(dim=1).mean()), "hidden": parts["hidden"], "kl": parts["kl"], "level": parts["level"], "R": parts["R"],
            **{k: parts[k] for k in ("MI", "JS", "mean_H", "H_mean") if k in parts}, "trace": trace}
    return {"h1": h1, "h2": h2, "z": z, "raw2": raw2, "ctx": ctx, "e_out": e_out, "start": start}, info


# --- Local weight and bias updates (anchor batch) ---
def anchor_deltas(model, st, mu, eta):
    h1, h2, e_out = st["h1"], st["h2"], st["e_out"]
    n = h1.size(0)
    mask = (st["raw2"] > 0).to(h1.dtype)
    # conv2: local error ⊙ ReLU′ with inferred h1; bias = spatial mean
    sig = (h2 - F.relu(st["raw2"])) * mask
    dw2 = eta * torch.nn.grad.conv2d_weight(h1, model.conv2.conv.weight.shape, sig, stride=model.conv2.conv.stride, padding=model.conv2.conv.padding) / n
    db2 = eta * sig.mean(dim=(0, 2, 3))
    # New rows, centred: ΔW = η·mean[e_out(h2 − μ)ᵀ], Δb = η·mean(e_out) − ΔW·μ
    hc = torch.flatten(h2, 1) - mu.to(h2.dtype)
    eo = e_out.to(h2.dtype)
    dwn = eta * eo.T @ hc / n
    dbn = eta * eo.mean(0) - dwn @ mu.to(h2.dtype)
    return dw2, db2, dwn, dbn


def apply(model, deltas, sign=1.0):
    dw2, db2, dwn, dbn = deltas
    with torch.no_grad():
        model.conv2.conv.weight += sign * dw2
        model.conv2.conv.bias += sign * db2
        model.output_layer.linear.weight[NEW] += sign * dwn
        model.output_layer.linear.bias[NEW] += sign * dbn


def snapshot(model):
    return [t.detach().clone() for t in (model.conv2.conv.weight, model.conv2.conv.bias, model.output_layer.linear.weight, model.output_layer.linear.bias)]


def restore(model, snap):
    with torch.no_grad():
        model.conv2.conv.weight.copy_(snap[0])
        model.conv2.conv.bias.copy_(snap[1])
        model.output_layer.linear.weight.copy_(snap[2])
        model.output_layer.linear.bias.copy_(snap[3])


@torch.no_grad()
def anchor_fixed_energy(model, st):
    e, _ = energy(st["ctx"], st["h1"], st["h2"], st["z"])
    return e


# Accept the update only if the fixed-state energy does not rise; otherwise halve η
@torch.no_grad()
def anchor_learn(model, st, mu, eta):
    st["ctx"].model = model
    e0 = anchor_fixed_energy(model, st)
    snap = snapshot(model)
    for k in range(MAX_HALVE + 1):
        apply(model, anchor_deltas(model, st, mu, eta))
        e1 = anchor_fixed_energy(model, st)
        if math.isfinite(e1) and e1 <= e0 + RISE_REL * max(1.0, abs(e0)):
            return eta, k, e0, e1
        restore(model, snap)
        eta *= 0.5
    raise Invalid("no acceptable anchor learning step")


# --- Replay: familiar images with labels clamped ---
# Replay energy ½(‖e1‖² + ‖e2‖² + ‖onehot − y_all‖²)
@torch.no_grad()
def replay_energy(model):
    e1 = model.conv1.prediction_error().double()
    e2 = model.conv2.prediction_error().double()
    eo = model.output_layer.prediction_error().double()
    return float((0.5 * (e1.square().flatten(1).sum(1) + e2.square().flatten(1).sum(1) + eo.square().sum(1))).mean())


def replay_state_energy(model, x_pred1, onehot, h1, h2, raw2=None):
    if raw2 is None:
        raw2 = model.conv2.conv(h1)
    e1, e2 = h1 - x_pred1, h2 - F.relu(raw2)
    eo = onehot - model.output_layer.linear(torch.flatten(h2, 1))
    return float((0.5 * (e1.double().square().flatten(1).sum(1) + e2.double().square().flatten(1).sum(1) + eo.double().square().sum(1))).mean()), raw2


def replay_forces(model, x_pred1, onehot, h1, h2, raw2):
    mask = (raw2 > 0).to(h1.dtype)
    e1, e2 = h1 - x_pred1, h2 - F.relu(raw2)
    eo = onehot - model.output_layer.linear(torch.flatten(h2, 1))
    fh2 = e2 - (eo @ model.output_layer.linear.weight).reshape(h2.shape)
    fh1 = e1 - F.conv_transpose2d(e2 * mask, model.conv2.conv.weight, stride=model.conv2.conv.stride, padding=model.conv2.conv.padding, output_padding=1)
    return fh1, fh2


# Replay inference: 10 steps on h1, h2 with the output clamped to one-hot(label)
@torch.no_grad()
def replay_infer(model, x, y, steps=T_REPLAY):
    onehot = F.one_hot(y, num_classes=10).to(x.dtype)
    pred1 = model.conv1.predict(x)
    h1 = pred1.clone()
    raw2 = model.conv2.conv(h1)
    h2 = F.relu(raw2)
    e, raw2 = replay_state_energy(model, pred1, onehot, h1, h2, raw2)
    e0, step, halvings = e, STEP0, 0
    for s in range(steps):
        fh1, fh2 = replay_forces(model, pred1, onehot, h1, h2, raw2)
        if not (fh1.any() or fh2.any()):
            break
        for _ in range(MAX_HALVE + 1):
            c1 = (h1 - step * fh1).clamp(min=0.0)
            c2 = (h2 - step * fh2).clamp(min=0.0)
            ec, rc = replay_state_energy(model, pred1, onehot, c1, c2)
            if math.isfinite(ec) and ec <= e + RISE_REL * max(1.0, abs(e)):
                break
            step *= 0.5
            halvings += 1
        else:
            raise Invalid(f"no acceptable replay state step at step {s}")
        h1, h2, raw2, e = c1, c2, rc, ec
    model.conv1.lower_state, model.conv1.state = x, h1
    model.conv2.lower_state, model.conv2.state = h1, h2
    model.output_layer.lower_state, model.output_layer.state = torch.flatten(h2, 1), onehot
    return e0, e, halvings


# Same local rules; new-row error = −y_new
def replay_deltas(model, mu, eta):
    h1, h2 = model.conv2.lower_state, model.conv2.state
    n = h1.size(0)
    raw2 = model.conv2.conv(h1)
    sig = (h2 - F.relu(raw2)) * (raw2 > 0).to(h1.dtype)
    dw2 = eta * torch.nn.grad.conv2d_weight(h1, model.conv2.conv.weight.shape, sig, stride=model.conv2.conv.stride, padding=model.conv2.conv.padding) / n
    db2 = eta * sig.mean(dim=(0, 2, 3))
    hf = torch.flatten(h2, 1)
    e_rep = -model.output_layer.linear(hf)[:, NEW]
    hc = hf - mu
    dwn = eta * e_rep.T @ hc / n
    dbn = eta * e_rep.mean(0) - dwn @ mu
    return dw2, db2, dwn, dbn


@torch.no_grad()
def replay_learn(model, mu, eta):
    e0 = replay_energy(model)
    snap = snapshot(model)
    for k in range(MAX_HALVE + 1):
        apply(model, replay_deltas(model, mu, eta))
        e1 = replay_energy(model)
        if math.isfinite(e1) and e1 <= e0 + RISE_REL * max(1.0, abs(e0)):
            return eta, k, e0, e1
        restore(model, snap)
        eta *= 0.5
    raise Invalid("no acceptable replay learning step")


# --- Learning-rate rule ---
# Output-layer curvature: 11ᵀ/5 + J(σ)/τ (identity for replay)
def output_curvature(kind, sigma=None):
    if kind == "replay":
        return None
    eye = torch.eye(5, dtype=torch.float64)
    s = sigma.double()
    return (torch.ones(5, 5, dtype=torch.float64) / 5)[None] + (torch.diag_embed(s) - s[:, :, None] * s[:, None, :]) / TAU


@torch.no_grad()
def stability(hidden, kind, rule, sigma=None):
    h = hidden.double()
    bsz = h.size(0)
    ones = torch.ones(bsz, bsz, dtype=torch.float64)
    if rule["name"] == "raw":
        kfull = torch.kron(rule["lr"] * (h @ h.T + ones) / bsz, torch.eye(5, dtype=torch.float64))
    elif rule["name"] == "centred":
        mu = h.mean(0) if rule["mu"] == "batch" else rule["mu_vector"].double()
        hc = h - mu
        kfull = torch.kron(rule["lr"] * (hc @ hc.T + ones) / bsz, torch.eye(5, dtype=torch.float64))
    else:
        pl = torch.ones(5, 5, dtype=torch.float64) / 5
        pc = torch.eye(5, dtype=torch.float64) - pl
        hp = h @ rule["P"].double()
        kfull = (torch.kron(rule["lr"] * (h @ h.T + ones) / bsz, pl)
                 + torch.kron(rule["m"] * rule["lr"] * (hp @ hp.T) / bsz, pc))
    if kind == "replay":
        return torch.linalg.eigvalsh(kfull)[-1].item()
    curv = output_curvature(kind, sigma)
    evals, evecs = torch.linalg.eigh(curv)
    roots = evecs @ torch.diag_embed(evals.clamp_min(0).sqrt()) @ evecs.transpose(1, 2)
    half = torch.block_diag(*roots)
    return torch.linalg.eigvalsh(half @ kfull @ half)[-1].item()


# Largest eigenvalue of the conv2 update operator (power iteration)
def conv_operator_eig(layer, iters=60, seed=CHECK_SEED):
    s_in = layer.lower_state
    raw = layer.conv(s_in)
    mask = (raw > 0).to(raw.dtype)
    bsz = s_in.size(0)
    st, pd = layer.conv.stride, layer.conv.padding

    def op(v):
        sig = v * mask
        dw = torch.nn.grad.conv2d_weight(s_in, layer.conv.weight.shape, sig, stride=st, padding=pd) / bsz
        db = sig.mean(dim=(0, 2, 3))
        return mask * (F.conv2d(s_in, dw, None, stride=st, padding=pd) + db[None, :, None, None])
    v = torch.randn(raw.shape, generator=torch.Generator().manual_seed(seed)) * mask
    lam = 0.0
    for _ in range(iters):
        av = op(v)
        lam = float((v * av).sum() / (v * v).sum())
        v = av / av.norm()
    return lam


# η₀ = min(0.032, 1/L_max), L_max = largest local curvature on the first anchor and replay batch
def initial_learning_rate(model0, base, d, mu, xa, xb, r):
    lam_rows = {}
    rule = {"name": "centred", "mu": "fixed", "mu_vector": mu, "lr": 1.0}
    for arm in ARMS:
        mm = copy.deepcopy(model0)
        sa, _ = anchor_inference(mm, base, xa, xb, arm)
        mm.conv2.lower_state = sa["h1"]
        sig = torch.softmax(new_out(mm, sa["h2"]) / TAU, 1)
        lam_rows[arm] = {"anchor_conv2": conv_operator_eig(mm.conv2), "anchor_new_rows": stability(torch.flatten(sa["h2"], 1), "anchor", rule, sig)}
    mr = copy.deepcopy(model0)
    replay_infer(mr, d["replay_x"][r], d["replay_y"][r])
    lam_rows["replay"] = {"conv2": conv_operator_eig(mr.conv2), "new_rows": stability(mr.output_layer.lower_state, "replay", rule)}
    l_max = max(v for row in lam_rows.values() for v in row.values())
    eta0 = min(ETA_CAP, 1.0 / l_max)
    return eta0, lam_rows, l_max


# --- Training loop ---
# Batch plan: pool order 2030, replay 2031, views 2033
class Plan:
    def __init__(self, n_pool, n_rep):
        self.n_pool, self.n_rep = n_pool, n_rep
        self.order_gen = torch.Generator().manual_seed(ORDER_SEED)
        self.replay_gen = torch.Generator().manual_seed(REPLAY_SEED)
        self.view_gen = torch.Generator().manual_seed(VIEW_SEED)
        self.rorder, self.rc = None, 0

    def epoch(self):
        order = torch.randperm(self.n_pool, generator=self.order_gen)
        batches = []
        for s in range(0, self.n_pool, BATCH):
            a = order[s:s + BATCH]
            if self.rorder is None or self.rc + len(a) > self.n_rep:
                self.rorder, self.rc = torch.randperm(self.n_rep, generator=self.replay_gen), 0
            batches.append((a, self.rorder[self.rc:self.rc + len(a)]))
            self.rc += len(a)
        return batches

    def state(self):
        return {"order": self.order_gen.get_state(), "replay": self.replay_gen.get_state(), "view": self.view_gen.get_state(),
                "rorder": self.rorder, "rc": self.rc}

    def load(self, s):
        self.order_gen.set_state(s["order"])
        self.replay_gen.set_state(s["replay"])
        self.view_gen.set_state(s["view"])
        self.rorder, self.rc = s["rorder"], s["rc"]


def one_update(model, base, d, mu, eta, arm, anchors, ridx, view_gen, trace_every=0):
    x = d["pool"][anchors]
    # Two augmented views → inference → anchor learning → replay inference → replay learning
    xa, xb = ad.views(x, view_gen), ad.views(x, view_gen)
    st, info = anchor_inference(model, base, xa, xb, arm, trace_every=trace_every)
    n = x.size(0)
    with torch.no_grad():
        pa, pb = st["z"][:n].argmax(1), st["z"][n:].argmax(1)
        sig = torch.softmax(new_out(model, st["h2"]) / TAU, 1)
        fa = torch.softmax(st["start"][2], 1).argmax(1)
    eta, k_a, ea0, ea1 = anchor_learn(model, st, mu, eta)
    re0, re1, rh = replay_infer(model, d["replay_x"][ridx], d["replay_y"][ridx])
    eta, k_r, rl0, rl1 = replay_learn(model, mu, eta)
    row = {k: v for k, v in info.items() if k != "trace"}
    row.update({"n": int(n), "eta": eta, "eta_halvings_anchor": k_a, "eta_halvings_replay": k_r, "anchor_fixed_energy": [ea0, ea1],
                "replay_inference_energy": [re0, re1], "replay_state_halvings": rh,
                "replay_fixed_energy": [rl0, rl1], "state_view_agreement": float((pa == pb).float().mean()),
                "state_vs_forward_start_agreement": float((torch.cat([pa, pb]) == fa).float().mean()),
                "state_vs_end_sigma_agreement": float((st["z"].argmax(1) == sig.argmax(1)).float().mean()),
                "state_usage": torch.bincount(st["z"].argmax(1), minlength=5).tolist(),
                "weights_finite": all(bool(torch.isfinite(p_).all()) for p_ in model.parameters())})
    return eta, row, info.get("trace")


# Hash of the fixed parts: conv1 and output rows 0–4
def frozen_hash(model):
    return tensor_hash(model.conv1.conv.weight, model.conv1.conv.bias, model.output_layer.linear.weight[:5], model.output_layer.linear.bias[:5])


def save_ckpt(path, model, eta, epoch, plan, extra):
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "eta": eta, "epoch": epoch, "plan": plan.state(), **extra}, tmp)
    tmp.replace(path)


def train_arm(run_dir, arm, until, threads, log=print, d=None, model0=None, mu=None, eta0=None, n_pool=None, ckpt_dir=None, keep=(0, 20, 40, 60, 80)):
    torch.set_num_threads(threads)
    run_dir = Path(run_dir)
    if d is None:
        cfg = json.loads((run_dir / "preflight.json").read_text())["frozen"]
        d = load_train_data(run_dir)
        mu = torch.tensor(np.load(run_dir / "inputs" / "mu.npy"))
        eta0 = cfg["eta0"]
        model0 = ad.load_model(run_dir / "inputs" / "epoch0_model.pth")
    if n_pool is not None:
        d = {**d, "pool": d["pool"][:n_pool]}
    ckpt_dir = Path(ckpt_dir or run_dir / arm)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    plan = Plan(len(d["pool"]), len(d["replay_x"]))
    latest = ckpt_dir / "latest.pt"
    if latest.exists():
        c = torch.load(latest, weights_only=False)
        model = copy.deepcopy(model0)
        model.load_state_dict(c["model"])
        eta, epoch = c["eta"], c["epoch"]
        plan.load(c["plan"])
        log(f"[{arm}] resumed at epoch {epoch}, eta {eta}")
    else:
        model, eta, epoch = copy.deepcopy(model0), eta0, 0
        save_ckpt(latest, model, eta, 0, plan, {"arm": arm})
    fh = frozen_hash(model0)
    base = d["base"]
    while epoch < until:
        t0 = time.time()
        batches = plan.epoch()
        rows = []
        for j, (a, r) in enumerate(batches):
            te = 10 if (j == 0 and (epoch + 1) % PROBE_EVERY == 0) else 0
            eta, row, trace = one_update(model, base, d, mu, eta, arm, a, r, plan.view_gen, trace_every=te)
            if te:
                row["probe_trace_every_10_steps"] = trace
            rows.append(row)
            if not row["weights_finite"]:
                raise Invalid("non-finite weights")
        epoch += 1
        if frozen_hash(model) != fh:
            raise Invalid("frozen parameters changed")
        summary = {"epoch": epoch, "seconds": round(time.time() - t0, 1), "eta_end": eta, "updates": len(rows), "examples": int(sum(r["n"] for r in rows)),
                   "eta_halvings": int(sum(r["eta_halvings_anchor"] + r["eta_halvings_replay"] for r in rows)),
                   "state_halvings": int(sum(r["halvings"] for r in rows)), "replay_state_halvings": int(sum(r["replay_state_halvings"] for r in rows)),
                   "mean": {k: float(np.mean([r[k] for r in rows])) for k in ("energy_start", "energy_end", "force_h1", "force_h2", "force_z", "disp_h1", "disp_h2",
                                                                            "disp_z", "kl", "level", "R", "state_view_agreement", "state_vs_forward_start_agreement",
                                                                            "state_vs_end_sigma_agreement")},
                   "usage": np.sum([r["state_usage"] for r in rows], 0).tolist()}
        with open(ckpt_dir / "log.jsonl", "a") as f:
            f.write(json.dumps({"summary": summary, "rows": rows}) + "\n")
        save_ckpt(latest, model, eta, epoch, plan, {"arm": arm})
        if epoch in keep:
            save_ckpt(ckpt_dir / f"epoch{epoch:02d}.pt", model, eta, epoch, plan, {"arm": arm})
        log(f"[{arm}] epoch {epoch} {summary['seconds']}s eta {eta:.6g} E {summary['mean']['energy_start']:.4f}->{summary['mean']['energy_end']:.4f} "
            f"disp h1/h2/z {summary['mean']['disp_h1']:.3f}/{summary['mean']['disp_h2']:.3f}/{summary['mean']['disp_z']:.3f} views {summary['mean']['state_view_agreement']:.3f} "
            f"usage {summary['usage']} halvings state/eta {summary['state_halvings']}/{summary['eta_halvings']}")
    return model, eta
