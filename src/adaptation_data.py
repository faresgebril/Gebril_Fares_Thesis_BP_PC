# Shared inputs of B24/B27: split file, seed-99 base, replay pool, augmented views.
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_mnist import train_loader
from pc_cnn import CNNPCNetwork


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = (PROJECT_ROOT / "results" / "phase7_gated_adaptation"
              / "B0_stage_b_split" / "split.pt")
BASE_S99 = PROJECT_ROOT / "models" / "T3_training_budget" / "cnn_pc_seed99_T3_mask_on_epoch20.pth"
# View augmentation: rotation ±10°, shift ±2 px
MAX_DEG, MAX_SHIFT = 10.0, 2.0


def load_model(path):
    model = CNNPCNetwork()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def stack(dataset):
    images, labels = [], []
    for batch_images, batch_labels in DataLoader(dataset, batch_size=1024, shuffle=False):
        images.append(batch_images)
        labels.append(batch_labels)
    return torch.cat(images), torch.cat(labels)


# Ordinary forward pass: scores of all ten outputs
@torch.no_grad()
def forward_scores(model, images):
    return torch.cat([model(images[i:i + 1024]) for i in range(0, len(images), 1024)])


# Replay pool: familiar training images outside the stream
def replay_pool_indices(split):
    in_stream = set(split["familiar_stream_train_indices"])
    return [i for i in range(len(train_loader.dataset)) if i not in in_stream]


# μ = ½(pool mean + replay mean) of conv2 features
def centre(features, replay_features):
    return 0.5 * (features.mean(0) + replay_features.mean(0))


def views(images, gen):
    n = images.size(0)
    ang = (torch.rand(n, generator=gen) * 2 - 1) * MAX_DEG * math.pi / 180
    sh = (torch.rand(n, 2, generator=gen) * 2 - 1) * MAX_SHIFT
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = torch.cos(ang), -torch.sin(ang), sh[:, 0] * 2 / images.size(3)
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = torch.sin(ang), torch.cos(ang), sh[:, 1] * 2 / images.size(2)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
