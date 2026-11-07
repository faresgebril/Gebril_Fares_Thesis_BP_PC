# CIFAR-10: classes 0–4 familiar, 5–9 unseen; fixed split (seed 2029); pixels standardised with base-train mean and SD.
import hashlib
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "cifar-10-python.tar.gz"
PREP = PROJECT_ROOT / "data" / "cifar10_prepared"
TGZ_MD5 = "c58f30108f718f92721af3b95e74349a"
MEMBER_MD5 = {"data_batch_1": "c99cafc152244af753f735de768cd75f", "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
              "data_batch_3": "54ebc095f3ab1f0389bbae665268c751", "data_batch_4": "634d18415352ddfa80567beed471001a",
              "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb", "test_batch": "40351d587109b95175f43aff81a1287e",
              "batches.meta": "5ff9c542aee3614f3951f8cda6e48888"}
SPLIT_SEED = 2029
FAMILIAR, UNFAMILIAR = tuple(range(5)), tuple(range(5, 10))
# Images per class in each split
PER_CLASS = {"calibration": 250, "familiar_dev": 250, "stream_familiar": 2000, "replay": 2500}
PER_CLASS_UNSEEN = {"adaptation_unseen": 2500, "dev_heldout": 2500}


def md5(data):
    return hashlib.md5(data).hexdigest()


# Checks the official archive, builds the split and the standardisation statistics
def prepare():
    raw = RAW.read_bytes()
    if md5(raw) != TGZ_MD5:
        raise SystemExit(f"tarball MD5 {md5(raw)} differs from the official {TGZ_MD5}")
    batches, checks = {}, {"tarball_md5": TGZ_MD5}
    with tarfile.open(RAW, "r:gz") as tf:
        for m in tf.getmembers():
            name = Path(m.name).name
            if name in MEMBER_MD5:
                b = tf.extractfile(m).read()
                checks[f"{name}_md5_ok"] = md5(b) == MEMBER_MD5[name]
                batches[name] = pickle.loads(b, encoding="bytes")
    if not all(v for k, v in checks.items() if k.endswith("_ok")) or len(batches) != len(MEMBER_MD5):
        raise SystemExit(f"member check failed: {checks}")
    train_x = np.concatenate([batches[f"data_batch_{i}"][b"data"] for i in range(1, 6)]).reshape(-1, 3, 32, 32)
    train_y = np.concatenate([np.asarray(batches[f"data_batch_{i}"][b"labels"]) for i in range(1, 6)]).astype(np.int64)
    test_x = batches["test_batch"][b"data"].reshape(-1, 3, 32, 32)
    test_y = np.asarray(batches["test_batch"][b"labels"]).astype(np.int64)
    names = [n.decode() for n in batches["batches.meta"][b"label_names"]]
    rng = np.random.default_rng(SPLIT_SEED)
    parts = {k: [] for k in list(PER_CLASS) + list(PER_CLASS_UNSEEN)}
    for c in range(10):
        perm = rng.permutation(np.flatnonzero(train_y == c))
        table = PER_CLASS if c in FAMILIAR else PER_CLASS_UNSEEN
        start = 0
        for k, n in table.items():
            parts[k].append(perm[start:start + n])
            start += n
        if start != len(perm):
            raise SystemExit(f"class {c}: {len(perm)} images, {start} assigned")
    idx = {k: np.concatenate(v) for k, v in parts.items()}
    pre_stream = np.concatenate([idx["stream_familiar"], idx["adaptation_unseen"]])
    idx["stream"] = pre_stream[rng.permutation(len(pre_stream))]
    idx["base_train"] = np.concatenate([idx["stream_familiar"], idx["replay"]])
    base = train_x[idx["base_train"]].astype(np.float64) / 255.0
    mean = base.mean(axis=(0, 2, 3))
    sd = base.std(axis=(0, 2, 3))
    PREP.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PREP / "train_file.npz", x=train_x, y=train_y)
    np.savez_compressed(PREP / "split.npz", **idx)
    np.savez_compressed(PREP / "official_test_DO_NOT_LOAD_BEFORE_FINAL.npz", x=test_x, y=test_y)
    stats = {"mean": mean.tolist(), "sd": sd.tolist(), "computed_on": "base_train (22,500), pixels / 255", "label_names": names,
             "split_seed": SPLIT_SEED, "sizes": {k: int(len(v)) for k, v in idx.items()}}
    (PREP / "stats.json").write_text(json.dumps(stats, indent=2))
    (PREP / "prepare_checks.json").write_text(json.dumps(checks, indent=2))
    return checks, stats


def _standardise(x_uint8):
    st = json.loads((PREP / "stats.json").read_text())
    x = torch.tensor(x_uint8, dtype=torch.float64) / 255.0
    m = torch.tensor(st["mean"], dtype=torch.float64)[None, :, None, None]
    s = torch.tensor(st["sd"], dtype=torch.float64)[None, :, None, None]
    return ((x - m) / s).float()


# All development sets (the official test set is not loaded)
def load_sets():
    d = np.load(PREP / "train_file.npz")
    x, y = d["x"], torch.tensor(d["y"])
    s = dict(np.load(PREP / "split.npz"))
    data = {"cal_x": _standardise(x[s["calibration"]]), "fdev_x": _standardise(x[s["familiar_dev"]]),
            "base_x": _standardise(x[s["base_train"]]), "stream_x": _standardise(x[s["stream"]]),
            "replay_x": _standardise(x[s["replay"]]), "held_x": _standardise(x[s["dev_heldout"]])}
    labels = {"fdev_y": y[s["familiar_dev"]], "base_y": y[s["base_train"]], "stream_y": y[s["stream"]], "held_y": y[s["dev_heldout"]]}
    return data, labels


# Base training and familiar-dev sets only
def lean_sets():
    d = np.load(PREP / "train_file.npz")
    x, y = d["x"], torch.tensor(d["y"])
    s = dict(np.load(PREP / "split.npz"))
    return ({"base_x": _standardise(x[s["base_train"]]), "fdev_x": _standardise(x[s["familiar_dev"]])},
            {"base_y": y[s["base_train"]], "fdev_y": y[s["familiar_dev"]]})
