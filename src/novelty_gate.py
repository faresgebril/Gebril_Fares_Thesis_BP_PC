import math

import numpy as np
import torch


FAMILIAR_OUTPUTS = (0, 1, 2, 3, 4)
INFERENCE_STEPS = 10
INFERENCE_STEP_SIZE = 0.1


# Gate score: lowest PC energy over the five familiar label hypotheses
@torch.no_grad()
def pc_energy_score(model, images, steps=INFERENCE_STEPS,
                    step_size=INFERENCE_STEP_SIZE):
    energies = []
    for class_number in FAMILIAR_OUTPUTS:
        hypothesis = torch.full((images.size(0),), class_number,
                                dtype=torch.long, device=images.device)
        model.initialize_states(images, hypothesis)
        model.infer(steps=steps, step_size=step_size)
        energies.append(model.energy_per_image())
    return torch.stack(energies, dim=1).min(dim=1).values


# Conformal threshold: the ⌈(n+1)(1−α)⌉-th smallest calibration score
def conformal_threshold(calibration_scores, alpha):
    sorted_scores = np.sort(np.asarray(calibration_scores, dtype=np.float64))
    n = len(sorted_scores)
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-12)
    return math.inf if k > n else float(sorted_scores[k - 1])


def gate_scores(model, images):
    return torch.cat([pc_energy_score(model, images[i:i + 128])
                      for i in range(0, len(images), 128)])


# Adaptation pool: stream images whose score exceeds the threshold (α = 0.10 for B24/B27)
def adaptation_pool(base, cal_x, stream_images, alpha=0.10):
    cal_scores = gate_scores(base, cal_x).numpy()
    thr = conformal_threshold(cal_scores, alpha)
    return gate_scores(base, stream_images) > thr, thr
