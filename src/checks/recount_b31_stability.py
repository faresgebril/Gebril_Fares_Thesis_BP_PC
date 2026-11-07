# Recounts the B31 stability rule from the training logs.
import json
import sys
from pathlib import Path

SEEDS = ("s99", "s7", "s42", "s123")
LR = {"pc": 0.0001, "bp": 0.003}
DROP_PP, MIN_ACC, EPOCHS = 10.0, 0.40, 20


def load_log(run_dir, b30_tuning, method, seed):
    if seed == "s99":
        return json.loads((b30_tuning / f"{method}_s99_lr{LR[method]}.json").read_text())
    return json.loads((run_dir / "bases" / f"{method}_{seed}_training.json").read_text())


def recount(run_dir, b30_tuning):
    run_dir, b30_tuning = Path(run_dir), Path(b30_tuning)
    saved = json.loads((run_dir / "bases" / "stability.json").read_text())
    metrics = json.loads((run_dir / "evaluation" / "metrics.json").read_text())
    checks, bad, growth = 0, [], {}
    for seed in SEEDS:
        for method in ("pc", "bp"):
            log = load_log(run_dir, b30_tuning, method, seed)
            rows = log["epochs_log"]
            accs = [r["familiar_dev_accuracy"] for r in rows]
            drops = [100 * (a - b) for a, b in zip(accs[4:-1], accs[5:])]
            s1 = bool(log["all_finite"] and len(accs) == EPOCHS and all(r["finite"] for r in rows))
            s2 = bool(s1 and max(drops) <= DROP_PP)
            s3 = bool(s1 and accs[-1] >= MIN_ACC)
            ref = saved["bases"][f"{method}_{seed}"]
            pairs = {"S1": (s1, ref["S1"]), "S2": (s2, ref["S2"]), "S3": (s3, ref["S3"]), "pass": (s1 and s2 and s3, ref["pass"]),
                     "epoch20_fdev": (accs[-1], ref["epoch20_fdev"]), "max_drop_after_epoch5_pp": (max(drops), ref["max_drop_after_epoch5_pp"]),
                     "epoch20_feature_mean_sq_norm": (rows[-1].get("feature_mean_sq_norm"), ref["epoch20_feature_mean_sq_norm"]),
                     "epoch20_fdev_vs_evaluation": (accs[-1], metrics["bases"][seed][method]["familiar_dev_accuracy"])}
            for name, (a, b) in pairs.items():
                checks += 1
                ok = a == b if isinstance(a, bool) or a is None or b is None else abs(a - b) <= 1e-6
                if not ok:
                    bad.append((method, seed, name, a, b))
            f = [r.get("feature_mean_sq_norm") for r in rows]
            if all(v is not None for v in f):
                growth[f"{method}_{seed}"] = {"epoch10": round(f[9], 1), "epoch20": round(f[19], 1),
                                              "mean_growth_per_epoch_10_to_20_percent": round(100 * ((f[19] / f[9]) ** 0.1 - 1), 2),
                                              "min_epoch_growth_15_to_20_percent": round(min(100 * (f[i] / f[i - 1] - 1) for i in range(15, 20)), 2)}
    checks += 1
    if saved["all_pass"] != all(v["pass"] for v in saved["bases"].values()):
        bad.append(("all_pass",))
    print(json.dumps({"checks": checks, "mismatches": bad, "feature_mean_sq_norm_growth": growth}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(recount(sys.argv[1], sys.argv[2]))
