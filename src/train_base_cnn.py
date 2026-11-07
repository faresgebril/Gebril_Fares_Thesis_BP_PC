# Training of the original seed-99 PC CNN (the base that B24 and B27 adapt).
import hashlib
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_mnist import train_dataset
from pc_cnn import CNNPCNetwork


SEED = 99
T1_EPOCHS, LAST_EPOCH = 5, 20
BATCH_SIZE = 4
LEARNING_RATE = 0.001


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha256(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def training_tensors():
    images, labels = [], []
    for x, y in DataLoader(train_dataset, batch_size=1024, shuffle=False):
        images.append(x)
        labels.append(y)
    return torch.cat(images), torch.cat(labels)


def draw_orders(n_epochs):
    n = len(train_dataset)
    return torch.stack([torch.cat(list(DataLoader(range(n), batch_size=BATCH_SIZE, shuffle=True))) for _ in range(n_epochs)])


def run_training(model, orders, first_epoch, path, log):
    torch.set_num_threads(1)
    images, labels = training_tensors()
    start = {k: v.detach().clone() for k, v in model.state_dict().items()}
    log["start_parameters_sha256"] = hashlib.sha256(b"".join(v.numpy().tobytes() for v in start.values())).hexdigest()
    log["orders_sha256"] = tensor_sha256(orders)
    log["epochs"] = []
    began = time.time()
    for offset in range(orders.shape[0]):
        model.train()
        running = 0.0
        finite = True
        for b in range(0, len(images), BATCH_SIZE):
            idx = orders[offset, b:b + BATCH_SIZE]
            x, y = images[idx], labels[idx]
            # Clamp input and one-hot label, infer hidden states, then local learning
            model.initialize_states(x, y)
            model.infer()
            energy = model.energy()
            model.learn(learning_rate=LEARNING_RATE)
            finite = finite and bool(torch.isfinite(energy))
            running += energy.item() * x.size(0)
        log["epochs"].append({"epoch": first_epoch + offset, "training_energy": running / len(images), "finite": finite,
                              "seconds": time.time() - began})
        print(f"{log.get('arm', '')} epoch {first_epoch + offset}: training energy {running / len(images):.4f}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    torch.save(model.state_dict(), path)
    log["checkpoint_sha256"] = sha256(path)
    log["all_finite"] = all(e["finite"] for e in log["epochs"])
    return log


# Seed-99 base = T1 (epochs 1–5) followed by T3 (epochs 6–20) on the same batch orders
def train_seed99_base(path):
    torch.manual_seed(SEED)
    model = CNNPCNetwork()
    orders = draw_orders(LAST_EPOCH)
    return run_training(model, orders, 1, Path(path), {"arm": "on", "seed": SEED})
