# B31 Markdown tables from metrics.json.
import json
import sys
from pathlib import Path

SEEDS = ("s99", "s7", "s42", "s123")
CELLS = ("PP", "BB", "BP-pcrule", "PC-bprule", "BP-pcpool", "PC-bppool")


def pct(x):
    return f"{100 * x:.2f}"


def main(run_dir):
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "evaluation" / "metrics.json").read_text())
    st = json.loads((run_dir / "bases" / "stability.json").read_text())
    out = []
    out.append("### Bases (familiar-dev, epoch 20)\n")
    out.append("| Seed | PC familiar-dev | BP familiar-dev | PC closed-set | BP closed-set | PC stability (S1/S2/S3) | BP stability | PC feature norm, epoch 20 | BP feature norm, epoch 20 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        b = m["bases"][s]
        sp, sb = st["bases"][f"pc_{s}"], st["bases"][f"bp_{s}"]
        flag = lambda v: "pass" if v["pass"] else f"FAIL ({'S1 ' if not v['S1'] else ''}{'S2 ' if not v['S2'] else ''}{'S3' if not v['S3'] else ''})"
        out.append(f"| {s}{' (tuning)' if s == 's99' else ''} | {pct(b['pc']['familiar_dev_accuracy'])}% | {pct(b['bp']['familiar_dev_accuracy'])}% | "
                   f"{pct(b['pc']['familiar_dev_closed_set_accuracy'])}% | {pct(b['bp']['familiar_dev_closed_set_accuracy'])}% | {flag(sp)} | {flag(sb)} | "
                   f"{sp['epoch20_feature_mean_sq_norm']:.0f} | {sb['epoch20_feature_mean_sq_norm']:.0f} |")
    out.append("\n### Detection (familiar-dev vs dev held-out; thresholds from the calibration split)\n")
    out.append("| Seed | AUROC PC gate / PC base | AUROC BP gate / BP base | α = 0.05 FPR / TPR, PC | α = 0.05 FPR / TPR, BP | α = 0.10 FPR / TPR, PC | α = 0.10 FPR / TPR, BP | Cross: PC score on BP base | Cross: BP score on PC base |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        d = m["detection_dev"][s]
        p, q = d["pcbase_pcscore"], d["bpbase_bpscore"]
        out.append(f"| {s} | {pct(p['auroc'])}% | {pct(q['auroc'])}% | {pct(p['0.05']['fpr'])} / {pct(p['0.05']['tpr'])}% | {pct(q['0.05']['fpr'])} / {pct(q['0.05']['tpr'])}% | "
                   f"{pct(p['0.1']['fpr'])} / {pct(p['0.1']['tpr'])}% | {pct(q['0.1']['fpr'])} / {pct(q['0.1']['tpr'])}% | {pct(d['bpbase_pcscore']['auroc'])}% | {pct(d['pcbase_bpscore']['auroc'])}% |")
    for tag, title in (("c0", "Discovery, original outputs (offset 0)"), ("cstar", "Discovery, shared retention calibration (offset c*)")):
        out.append(f"\n### {title}: identification / familiar-dev drop (pp) / restricted grouping / collapse concentration\n")
        out.append("| Seed | " + " | ".join(CELLS) + " |")
        out.append("|---" * (len(CELLS) + 1) + "|")
        for s in SEEDS:
            row = []
            for c in CELLS:
                r = m["results_dev"][s][c][tag]
                if r is None:
                    row.append("no offset")
                    continue
                fail = "†" if r["familiar_drop_pp"] > 2.0 else ""
                col = "‡" if r["collapsed"] else ""
                row.append(f"{pct(r['identification'])}% / {r['familiar_drop_pp']:+.2f}{fail} / {pct(r['restricted_grouping'])}% / {r['collapse_concentration']:.2f}{col}")
            out.append(f"| {s} | " + " | ".join(row) + " |")
        if tag == "cstar":
            out.append("\nOffsets c*: " + "; ".join(f"{s}: " + ", ".join(f"{c} {m['results_dev'][s][c]['offset']['c_star']:+.4f}" if m['results_dev'][s][c]['offset']['c_star'] is not None else f"{c} none" for c in CELLS) for s in SEEDS))
        out.append("\n† familiar-dev loss above 2 pp (retention failure); ‡ collapse concentration > 0.80.")
    for tag in ("c0", "cstar"):
        out.append(f"\n### Decomposition ({'offset 0' if tag == 'c0' else 'offset c*'}; BP side minus PC side; B28 rule over four seeds; three-seed reading without the tuning seed)\n")
        out.append("| Comparison | Identification per seed (s99 / s7 / s42 / s123) | Mean [t 95%] | Reading (4 seeds) | Reading (3 seeds) | Familiar mean (reading) | Restricted mean (reading) |")
        out.append("|---|---|---|---|---|---|---|")
        for name, row in m["seed_summary"][tag]["four_seeds"].items():
            i, f, r = row["identification"], row["familiar_accuracy"], row["restricted_grouping"]
            three = m["seed_summary"][tag]["three_seeds_without_tuning_seed"][name]["identification"]["reading_first_vs_second"]
            ps = " / ".join(f"{i['per_seed_pp'][s]:+.2f}" for s in SEEDS)
            t = i["seed_mean"]["t95"]
            out.append(f"| {name} | {ps} | {i['seed_mean']['mean']:+.2f} [{t[0]:+.2f}, {t[1]:+.2f}] | {i['reading_first_vs_second']} | {three} | "
                       f"{f['seed_mean']['mean']:+.2f} ({f['reading_first_vs_second']}) | {r['seed_mean']['mean']:+.2f} ({r['reading_first_vs_second']}) |")
    out.append("\n### Runtime (seconds, one thread unless noted)\n")
    out.append("| Seed | PC base, 20 epochs | BP base, 20 epochs | PC gate scoring (37,500 images) | BP gate scoring | PP discovery | BB discovery | BP-pcrule | PC-bprule | U |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        rt = m["runtime"][s]
        u = m["results_dev"][s]["PP"]["train"]["U"]
        out.append(f"| {s} | {rt.get('pc_base_training_seconds_20_epochs')} | {rt.get('bp_base_training_seconds_20_epochs')} | {rt.get('pcbase_pcscore_seconds')} | {rt.get('bpbase_bpscore_seconds')} | "
                   f"{rt.get('PP_discovery_seconds')} | {rt.get('BB_discovery_seconds')} | {rt.get('BP-pcrule_discovery_seconds')} | {rt.get('PC-bprule_discovery_seconds')} | {u} |")
    print("\n".join(out))


def matrices(run_dir):
    m = json.loads((Path(run_dir) / "evaluation" / "metrics.json").read_text())
    out = ["# B31 assignment matrices (dev held-out, 2,500 images per class; rows = true class 5–9, columns = winning output 0–9)\n"]
    for s in SEEDS:
        for c in CELLS:
            for tag in ("c0", "cstar"):
                r = m["results_dev"][s][c][tag]
                if r is None:
                    continue
                out.append(f"## {s} {c} {'offset 0' if tag == 'c0' else 'offset c*'} (identification {pct(r['identification'])}%, matching {r['matching']})\n")
                out.append("| class | " + " | ".join(str(k) for k in range(10)) + " |")
                out.append("|---" * 11 + "|")
                for i, row in enumerate(r["unseen_matrix"]):
                    out.append(f"| {i + 5} | " + " | ".join(str(v) for v in row) + " |")
                out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "matrices":
        print(matrices(sys.argv[1]))
    else:
        main(sys.argv[1])
