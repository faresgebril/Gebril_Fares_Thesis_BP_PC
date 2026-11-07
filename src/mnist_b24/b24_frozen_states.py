# B24 reference: hidden states frozen at the forward pass; only z and output rows 5–9 change.
import numpy as np
import torch
import torch.nn.functional as F


NEW = slice(5, 10)
TAU = 0.1
INFERENCE_STEP_SIZE = 0.1
# z-inference steps, k of the k-NN graph, graph-term scale
STEPS = 500
K_GRAPH = 20
LAMBDA_PAIR = 1.0
# Seed-99 run inputs: lambda_g = 5.758867046260919, rule = centred, mu fixed, lr = eta = 0.0024186092990298434


# --- Start state and C1 energy ---
# z₀ = forward new-output scores / τ; sets h1, h2 to the forward pass
def start_state(model, images):
    with torch.no_grad():
        model.initialize_states(images, target=None)
        return model.output_layer.state[:, NEW] / TAU


def entropies(z):
    log_p = F.log_softmax(z, dim=1)
    p = log_p.exp()
    mean_entropy = -(p * log_p).sum(dim=1).mean()
    p_mean = p.mean(dim=0)
    entropy_of_mean = -(p_mean * torch.log(p_mean + 1e-12)).sum()
    return p, mean_entropy, entropy_of_mean


def new_outputs(model):
    return model.output_layer.predict(model.output_layer.lower_state)[:, NEW]


# Level error t(x) − mean y
def level_error(y, t_target):
    return t_target - y.mean(dim=1)


# C1 energy: ½(‖e1‖² + ‖e2‖²) + (5/2)(t − mean y)² + τ·KL(p‖σ); h1, h2 fixed so only z matters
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


# t(x) = max over outputs 0–4 of the base, from conv2 features
@torch.no_grad()
def level_targets(model, features):
    return model.output_layer.predict(features)[:, :5].max(1).values.clone()


# σ = softmax(y/τ) from stored forward features h0
def forward_sigma(model, h0):
    w, b = model.output_layer.linear.weight[NEW], model.output_layer.linear.bias[NEW]
    return torch.softmax((h0 @ w.T + b) / TAU, dim=1)


# --- Graph term: soft normalized cut on a k-NN graph of pool features ---
# Symmetric k-NN graph (k = 20, cosine) of conv2 features
def ncut_setup(features, k_graph=20, mutual=False):
    import scipy.sparse as sp
    import torch.nn.functional as tf
    u = tf.normalize(features, dim=1)
    sim = u @ u.T
    sim.fill_diagonal_(-float("inf"))
    top = sim.topk(k_graph, dim=1).indices.numpy()
    n = len(features)
    w = sp.csr_matrix((np.ones(n * k_graph), (np.repeat(np.arange(n), k_graph), top.reshape(-1))), shape=(n, n))
    if mutual:
        w = w.multiply(w.T).astype(np.float64).tocsr()
        w.eliminate_zeros()
    else:
        w = ((w + w.T) > 0).astype(np.float64).tocsr()
    return {"W": w, "d": torch.tensor(np.asarray(w.sum(1)).ravel())}


# J = K − Σ_k assoc_k / vol_k with the rest of the pool held at its forward σ
def ncut_batch(anchors, graph, sigma_all):
    idx = anchors.numpy() if torch.is_tensor(anchors) else np.asarray(anchors)
    s_rest = sigma_all.double().clone()
    s_rest[torch.as_tensor(idx)] = 0.0
    ws = torch.tensor(graph["W"] @ s_rest.numpy())
    a_rest = (s_rest * ws).sum(0)
    v_rest = graph["d"] @ s_rest
    c = ws[torch.as_tensor(idx)]
    w_bb = torch.tensor(graph["W"][idx][:, idx].toarray())
    d_b = graph["d"][torch.as_tensor(idx)]
    k = sigma_all.size(1)

    def j_batch(p):
        p = p.double()
        a = a_rest + 2 * (p * c).sum(0) + (p * (w_bb @ p)).sum(0)
        v = v_rest + d_b @ p
        return k - (a / v).sum()
    return j_batch


# --- Output-choice inference (z only; h1, h2 frozen) ---
# Gradient steps on z: C1 energy + c·mean H (c = 0 in B24) + λ_g·J
def ncut_inference(model, images, n_anchor, j_batch, lambda_g, c, steps, t_target):
    z = start_state(model, images)
    size = images.size(0)
    pair_scale = n_anchor / size
    trace = []
    for _ in range(steps + 1):
        z = z.detach().requires_grad_(True)
        p, mean_entropy, entropy_of_mean = entropies(z)
        energy, _ = c1_energy(model, z, t_target)
        graph_term = lambda_g * j_batch(p).float()
        total = ((energy + c * mean_entropy)
                 + LAMBDA_PAIR * pair_scale * graph_term)
        trace.append(float(total))
        if len(trace) == steps + 1:
            g_c1 = torch.autograd.grad((energy + c * mean_entropy), z,
                                       retain_graph=True)[0] * size
            g_graph = torch.autograd.grad(LAMBDA_PAIR * pair_scale * graph_term, z)[0] * size
            break
        gradient = torch.autograd.grad(total, z)[0] * size
        with torch.no_grad():
            z = z - INFERENCE_STEP_SIZE * gradient
    t = np.array(trace)
    rel_up = (t[1:] - t[:-1]) / np.maximum(np.abs(t[:-1]), 1e-12)
    info = {"energy_start": float(t[0]), "energy_end": float(t[-1]), "steps_with_increase": int((rel_up > 1e-6).sum()),
            "max_relative_increase": float(rel_up.max()),
            "force_c1": float(g_c1.norm(dim=1).mean()), "force_graph": float(g_graph.norm(dim=1).mean()),
            "residual_force": float((g_c1 + g_graph).norm(dim=1).mean()),
            "cos_graph_c1": float(torch.nn.functional.cosine_similarity(g_c1, g_graph, dim=1).mean()),
            "trace": t}
    return z.detach(), info


# --- Local updates of output rows 5–9 (centred rule) ---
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


# One B24 update, in the order of the original training loop (fixed backbone, graph method)
def b24_batch_update(model, images, h0, anchors, replay, graph, targets, lambda_g, rule, steps=STEPS):
    b_ = len(anchors)
    with torch.no_grad():
        sig_all = forward_sigma(model, h0)
    j_batch = ncut_batch(anchors, graph, sig_all)
    t_target = targets[anchors].clone()
    z, info = ncut_inference(model, images[anchors], b_, j_batch, lambda_g, 0.0, steps, t_target)
    anchor_learn(model, z, b_, rule, t_target)
    target = replay_forward(model, replay)
    replay_learn(model, target, rule)
    return z, info
