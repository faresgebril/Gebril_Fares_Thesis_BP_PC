# Autograd check that the hand-written B27 forces and updates equal the energy gradients.
import copy

import torch
import torch.nn.functional as F

import adaptation_data as ad
from b27_full_pc import (LAM, LEVEL_C, NEW, RHO, SMOOTH, TAU, anchor_deltas, anchor_inference, energy, forces, replay_deltas, replay_forces, replay_infer)


# Reference energies written directly for autograd
def ag_regularizer(z, arm):
    lp = torch.log_softmax(z, 1)
    p = lp.exp()
    n, c = p.shape
    if arm == "confidence_diversity":
        m = p.mean(0)
        return -(p * lp).sum(1).mean() + (m * m.log()).sum()
    b = n // 2
    pa, pb = p[:b], p[b:]
    joint = ((pa.T @ pb + pb.T @ pa) / (2 * b) + SMOOTH) / (1.0 + c * c * SMOOTH)
    pr, pc = joint.sum(1, keepdim=True), joint.sum(0, keepdim=True)
    info = (joint * (joint / (pr * pc)).log()).sum()
    mix = 0.5 * (pa + pb)
    js = 0.5 * ((pa * (pa.log() - mix.log())).sum(1) + (pb * (pb.log() - mix.log())).sum(1)).mean()
    return -info + RHO * js


def ag_anchor_energy(x, h1, h2, z, w1, b1_, w2, b2_, wn, cn, mu, t, arm, lam):
    pred1 = F.relu(F.conv2d(x, w1, b1_, stride=2, padding=1))
    raw2 = F.conv2d(h1, w2, b2_, stride=2, padding=1)
    hid = 0.5 * ((h1 - pred1).square().flatten(1).sum(1) + (h2 - F.relu(raw2)).square().flatten(1).sum(1))
    y = (torch.flatten(h2, 1) - mu) @ wn.T + cn
    lp, lq = torch.log_softmax(z, 1), torch.log_softmax(y / TAU, 1)
    kl = TAU * (lp.exp() * (lp - lq)).sum(1)
    level = 0.5 * LEVEL_C * (y.mean(1) - t).square()
    return (hid + kl + level).mean() + (lam * ag_regularizer(z, arm) if lam else 0.0)


def ag_replay_energy(x, h1, h2, onehot, w1, b1_, w2, b2_, w_all, b_all):
    pred1 = F.relu(F.conv2d(x, w1, b1_, stride=2, padding=1))
    raw2 = F.conv2d(h1, w2, b2_, stride=2, padding=1)
    hid = 0.5 * ((h1 - pred1).square().flatten(1).sum(1) + (h2 - F.relu(raw2)).square().flatten(1).sum(1))
    y = torch.flatten(h2, 1) @ w_all.T + b_all
    return (hid + 0.5 * (onehot - y).square().sum(1)).mean()


def cmp(a, b):
    a, b = a.detach().double(), b.detach().double()
    ab = float((a - b).abs().max())
    return {"max_abs": ab, "scaled_rel": ab / max(float(b.abs().max()), 1e-30), "pass": ab <= 1e-7 and ab / max(float(b.abs().max()), 1e-30) <= 1e-6}


# Forces = N·∂E/∂state; weight deltas = −∂E/∂θ (bias ×49 = spatial-mean preconditioning)
def gradient_checks(model0, base, d, mu, arm, steps, gen):
    md = copy.deepcopy(model0).double()
    idx = torch.randperm(len(d["pool"]), generator=gen)[:8]
    x = d["pool"][idx]
    xa, xb = ad.views(x, gen).double(), ad.views(x, gen).double()
    st, _ = anchor_inference(md, base, xa, xb, arm, steps=steps)
    xx = torch.cat([xa, xb])
    n = xx.size(0)
    mud = mu.double()
    w1, b1_ = md.conv1.conv.weight, md.conv1.conv.bias
    wn = md.output_layer.linear.weight[NEW].clone()
    cn = (md.output_layer.linear.bias[NEW] + wn @ mud).clone()
    leaves = [st["h1"].clone(), st["h2"].clone(), st["z"].clone(), md.conv2.conv.weight.clone(), md.conv2.conv.bias.clone(), wn, cn]
    leaves = [v.requires_grad_(True) for v in leaves]
    e = ag_anchor_energy(xx, leaves[0], leaves[1], leaves[2], w1, b1_, leaves[3], leaves[4], leaves[5], leaves[6], mud, st["ctx"].t, arm, LAM)
    g = torch.autograd.grad(e, leaves)
    e_mine, parts = energy(st["ctx"], st["h1"], st["h2"], st["z"])
    fh1, fh2, gz, e_out = forces(st["ctx"], st["h1"], st["h2"], st["z"], parts["raw2"], parts["gR"])
    dw2, db2, dwn, dbn = anchor_deltas(md, {**st, "raw2": parts["raw2"], "e_out": e_out}, mud, 1.0)
    out = {"energy": {"max_abs": abs(e_mine - float(e)), "pass": abs(e_mine - float(e)) <= 1e-7 * max(1.0, abs(float(e)))},
           "z": cmp(gz, n * g[2]), "h1": cmp(fh1, n * g[0]), "h2": cmp(fh2, n * g[1]),
           "conv2_weight": cmp(dw2, -g[3]), "conv2_bias_times_49": cmp(db2 * 49, -g[4]),
           "new_rows_W_centred": cmp(dwn, -g[5]), "new_rows_centred_bias_coordinate": cmp(dbn + dwn @ mud, -g[6])}
    ry = torch.randint(0, 5, (8,), generator=gen)
    rx = d["replay_x"][:8].double()
    mr = copy.deepcopy(md)
    replay_infer(mr, rx, ry, steps=steps if steps else 0)
    oh = F.one_hot(ry, 10).double()
    w_all = mr.output_layer.linear.weight
    rleaves = [mr.conv2.lower_state.clone(), mr.conv2.state.clone(), mr.conv2.conv.weight.clone(), mr.conv2.conv.bias.clone(), w_all[NEW].clone(),
               (mr.output_layer.linear.bias[NEW] + w_all[NEW] @ mud).clone()]
    rleaves = [v.requires_grad_(True) for v in rleaves]
    wfull = torch.cat([w_all[:5], rleaves[4]])
    bfull = torch.cat([mr.output_layer.linear.bias[:5], rleaves[5] - rleaves[4] @ mud])
    er = ag_replay_energy(rx, rleaves[0], rleaves[1], oh, w1, b1_, rleaves[2], rleaves[3], wfull, bfull)
    gr = torch.autograd.grad(er, rleaves)
    with torch.no_grad():
        rf1, rf2 = replay_forces(mr, mr.conv1.predict(rx), oh, mr.conv2.lower_state, mr.conv2.state, mr.conv2.conv(mr.conv2.lower_state))
        rd = replay_deltas(mr, mud, 1.0)
    out.update({"replay_h1": cmp(rf1, 8 * gr[0]), "replay_h2": cmp(rf2, 8 * gr[1]), "replay_conv2_weight": cmp(rd[0], -gr[2]),
                "replay_conv2_bias_times_49": cmp(rd[1] * 49, -gr[3]), "replay_new_rows_W_centred": cmp(rd[2], -gr[4]),
                "replay_new_rows_centred_bias_coordinate": cmp(rd[3] + rd[2] @ mud, -gr[5])})
    return out
