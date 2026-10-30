# B19/B20 and B25: confidence and diversity penalties on the output choice z; hidden states frozen.
import numpy as np
import torch
import torch.nn.functional as F


NEW = slice(5, 10)
TAU = 0.1
INFERENCE_STEP_SIZE = 0.1
STEPS = 500
# λ₀: B19/B20 use α = β = λ₀; B25 keeps α = λ₀ and sets β = 4, 16, 64 × λ₀
LAMBDA0 = 0.1599031419835917
B25_BETA_FACTORS = (4, 16, 64)


# --- Start state and C1 energy (same as B24) ---
# z₀ = forward new-output scores / τ; sets h1, h2 to the forward pass
def start_state(model, images):
    with torch.no_grad():
        model.initialize_states(images, target=None)
        return model.output_layer.state[:, NEW] / TAU


def new_outputs(model):
    return model.output_layer.predict(model.output_layer.lower_state)[:, NEW]


# Level error t(x) − mean y
def level_error(y, t_target):
    return t_target - y.mean(dim=1)


# C1 energy: ½(‖e1‖² + ‖e2‖²) + (5/2)(t − mean y)² + τ·KL(p‖σ)
def c1_energy(model, z, t_target):
    log_p = F.log_softmax(z, dim=1)
    p = log_p.exp()
    conv1_error = model.conv1.prediction_error()
    conv2_error = model.conv2.prediction_error()
    y = new_outputs(model)
    level = level_error(y, t_target)
    log_sigma = F.log_softmax(y / TAU, dim=1)
    kl = (p * (log_p - log_sigma)).sum(dim=1)
    per_image = (0.5 * (conv1_error.square().flatten(1).sum(1) + conv2_error.square().flatten(1).sum(1))
                 + 0.5 * 5 * level.square() + TAU * kl)
    error = level[:, None] + (p - log_sigma.exp())
    return per_image.mean(), error


# σ = softmax(y/τ) from stored forward features h0
def forward_sigma(model, h0):
    w, b = model.output_layer.linear.weight[NEW], model.output_layer.linear.bias[NEW]
    return torch.softmax((h0 @ w.T + b) / TAU, dim=1)


# --- The penalised objective ---
# H(p̄): p̄ = pool-mean choice, rest of the pool held at its forward σ
def mi_pool_batch(anchors, sigma_all):
    idx = torch.as_tensor(anchors)
    rest = sigma_all.detach().double().clone()
    rest[idx] = 0.0
    rest_sum = rest.sum(0)
    n_pool = sigma_all.size(0)

    def h_pool(p):
        p_bar = (rest_sum + p.double().sum(0)) / n_pool
        return -(p_bar * torch.log(p_bar)).sum()
    return h_pool


def mi_objective(model, z, h_pool, n_pool, alpha, beta, t_target):
    size = z.size(0)
    log_p = torch.log_softmax(z, dim=1)
    p = log_p.exp()
    energy, _ = c1_energy(model, z, t_target)
    # confidence = mean H(p), small when each image has one clear winner
    confidence = -(p * log_p).sum(dim=1).mean()
    # diversity = H(p̄), large when the pool uses all five outputs evenly
    diversity = h_pool(p).to(z.dtype)
    # E = C1 energy + α·mean H(p) − β·(N/b)·H(p̄)
    total = energy + alpha * confidence - beta * (n_pool / size) * diversity
    return total, {"energy": energy, "confidence": confidence, "diversity": diversity, "p": p, "log_p": log_p}


# --- Output-choice inference (z only; h1, h2 frozen) ---
# 500 gradient steps of size 0.1 on z
def mi_inference(model, images, h_pool, n_pool, alpha, beta, steps, t_target, keep_states_at=()):
    z = start_state(model, images)
    size = images.size(0)
    trace, kept = [], {}
    for step in range(steps + 1):
        if step in keep_states_at:
            kept[step] = z.detach().clone()
        z = z.detach().requires_grad_(True)
        total, _ = mi_objective(model, z, h_pool, n_pool, alpha, beta, t_target)
        trace.append(float(total) * size)
        if step == steps:
            break
        gradient = torch.autograd.grad(total, z)[0] * size
        with torch.no_grad():
            z = z - INFERENCE_STEP_SIZE * gradient
    z = z.detach()
    info = mi_forces(model, z, h_pool, n_pool, alpha, beta, t_target)
    t = np.array(trace)
    rel_up = (t[1:] - t[:-1]) / np.maximum(np.abs(t[:-1]), 1e-12)
    info.update({"energy_start": float(t[0]), "energy_end": float(t[-1]), "steps_with_increase": int((rel_up > 1e-6).sum()),
                 "max_relative_increase": float(rel_up.max()) if len(rel_up) else 0.0, "trace": t, "kept_states": kept})
    return z, info


# Per-term forces at the end of inference (monitoring)
def mi_forces(model, z, h_pool, n_pool, alpha, beta, t_target):
    size = z.size(0)
    z = z.detach().requires_grad_(True)
    _, parts = mi_objective(model, z, h_pool, n_pool, alpha, beta, t_target)
    g_kl = torch.autograd.grad(parts["energy"], z, retain_graph=True)[0] * size
    g_conf = torch.autograd.grad(alpha * parts["confidence"], z, retain_graph=True)[0] * size
    g_div = torch.autograd.grad(-beta * (n_pool / size) * parts["diversity"], z)[0] * size
    with torch.no_grad():
        y = new_outputs(model)
        log_sigma = torch.log_softmax(y / TAU, dim=1)
        p, log_p = parts["p"], parts["log_p"]
        kl = TAU * (p * (log_p - log_sigma)).sum(1)
        level = 0.5 * 5 * level_error(y, t_target).square()
        nc, nd = g_conf.norm(dim=1), g_div.norm(dim=1)
        both = (nc > 1e-12) & (nd > 1e-12)
        cos = torch.nn.functional.cosine_similarity(g_conf, g_div, dim=1)
    return {"tau_kl_mean": kl.mean().item(), "level_energy_mean": level.mean().item(),
            "confidence_mean_H": parts["confidence"].item(), "diversity_H_pbar": parts["diversity"].item(),
            "force_kl": g_kl.norm(dim=1).mean().item(), "force_confidence": nc.mean().item(), "force_diversity": nd.mean().item(),
            "force_total": (g_kl + g_conf + g_div).norm(dim=1).mean().item(),
            "cos_confidence_diversity": cos[both].mean().item() if both.any() else None,
            "share_opposing": (cos[both] < 0).float().mean().item() if both.any() else None,
            "max_p_mean": p.max(1).values.mean().item()}


# --- Local updates of output rows 5–9 (centred rule, same as B24) ---
# ΔW = η·mean[e(h − μ)ᵀ], Δb = η·mean(e) − ΔW·μ
def rule_deltas(error, hidden, rule):
    bsz = hidden.size(0)
    if rule["name"] == "centred":
        mu = hidden.mean(0) if rule["mu"] == "batch" else rule["mu_vector"]
        dw = rule["lr"] * (error.T @ (hidden - mu)) / bsz
        db = rule["lr"] * error.mean(0) - dw @ mu
        return dw, db
    if rule["name"] == "projection":
        level = error.mean(1, keepdim=True).expand_as(error)
        choice = error - level
        dw = (rule["lr"] * (level.T @ hidden) / bsz
              + rule["m"] * rule["lr"] * (choice.T @ (hidden @ rule["P"])) / bsz)
        db = rule["lr"] * level.mean(0)
        return dw, db
    raise ValueError(rule["name"])


# Anchor: e = level error + p − σ from the C1 energy
@torch.no_grad()
def anchor_learn(model, z, n_anchor, rule, t_target):
    _, error = c1_energy(model, z, t_target)
    dw, db = rule_deltas(error[:n_anchor], model.output_layer.lower_state[:n_anchor], rule)
    model.output_layer.linear.weight[NEW] += dw
    model.output_layer.linear.bias[NEW] += db


# Replay: forward states, target 0 for the new outputs
@torch.no_grad()
def replay_forward(model, images):
    model.initialize_states(images, target=None)
    return torch.zeros(images.size(0), 5)


@torch.no_grad()
def replay_learn(model, target, rule):
    hidden = model.output_layer.lower_state
    error = target - model.output_layer.linear(hidden)[:, NEW]
    dw, db = rule_deltas(error, hidden, rule)
    model.output_layer.linear.weight[NEW] += dw
    model.output_layer.linear.bias[NEW] += db


# One B19/B25 update, in the order of the original training loop (fixed backbone, entropy-penalty path)
def penalty_batch_update(model, images, h0, anchors, replay, targets, alpha, beta, rule, steps=STEPS):
    b_ = len(anchors)
    with torch.no_grad():
        sig_all = forward_sigma(model, h0)
    h_pool = mi_pool_batch(anchors, sig_all)
    t_target = targets[anchors].clone()
    z, info = mi_inference(model, images[anchors], h_pool, len(images), alpha, beta, steps, t_target)
    anchor_learn(model, z, b_, rule, t_target)
    target = replay_forward(model, replay)
    replay_learn(model, target, rule)
    return z, info
