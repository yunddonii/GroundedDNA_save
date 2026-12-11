"""QR table + pre-registered verdict (PREREGISTRATION_QR.md section 3; written before any QR result). Reads log.csv rows and the
training-EMA codeword usage buffer quantizer.cluster_size of the endpoint checkpoints (CPU, weights_only). No forward.
  table_qr.py --arm BU0QU0|BU0DN0 --cells_check out/cells_<arm>/cells_check.json --out_dir out/table_<arm>
Needs a passing cells_check for that arm. Arm vs base BU0, paired by seed, at P (COCO e044 / NUS e009 / Flickr e009) and L (e059).
Harm rule (identical to LRM / CJ): D1 mean dmAP >= -.008; D2 not all three dmAP < 0; D3 mean dunique >= -.05; D4 mean ddead <= +.05;
"no harm" iff D1-D4; any missing / non-finite main input -> NOT ESTABLISHED. Endpoint verdict: "no harm on all three" iff every dataset
is "no harm"; else "harm on <datasets>" (or NOT ESTABLISHED).
Report-only (no expected direction, no verdict): eval_mean_base_normalized_entropy, eval_duplicate_rate, val_loss_codon_joint, the
remaining sharpening term's train value (BU0QU0: train_loss_entropy; BU0DN0: train_loss_quant), EMA effective codewords and EMA worst
max ratio. Writes TABLE_QR.json / TABLE_QR.md (refuses to overwrite)."""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys

import torch

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
P = {"coco": 44, "nus": 9, "flickr": 9}
L = 59
MAIN = ["eval_mAP_at_R", "eval_unique_code_ratio", "eval_dead_code_ratio_mean"]
REPORT = ["eval_mean_base_normalized_entropy", "eval_duplicate_rate", "val_loss_codon_joint", "train_loss_entropy", "train_loss_quant"]
SHORT = {"eval_mAP_at_R": "mAP@R", "eval_unique_code_ratio": "unique", "eval_dead_code_ratio_mean": "dead",
         "eval_mean_base_normalized_entropy": "base_H", "eval_duplicate_rate": "dup", "val_loss_codon_joint": "val codon_joint",
         "train_loss_entropy": "train entropy", "train_loss_quant": "train quant", "ema_eff_codewords": "EMA eff. codewords",
         "ema_worst_max_ratio": "EMA worst max ratio"}


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = _mod("check_qr_for_table", os.path.join(TD, "stageQR", "check_qr.py"))
G = C.G


def fin(x):
    return isinstance(x, float) and math.isfinite(x)


def row(run, epoch):
    with open(os.path.join(run, "log.csv"), newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("epoch") == str(epoch)]
    if len(rows) != 1:
        raise ValueError(f"{run}: {len(rows)} rows for epoch {epoch}")
    out = {}
    for k in MAIN + REPORT:
        try:
            out[k] = float(rows[0][k])
        except (KeyError, TypeError, ValueError):
            out[k] = None
    return out


def ema(run, epoch):
    f = os.path.join(run, "epoch_ckpt", f"e{epoch:03d}", "model_state_dict.pth")
    sd = torch.load(f, map_location="cpu", weights_only=True)
    cs, am = sd["quantizer.cluster_size"].double(), sd["quantizer.active_mask"]
    ppl, mx = [], []
    for m in range(cs.shape[0]):
        x = cs[m][am[m]].clamp_min(0)
        p = x / x.sum()
        ppl.append(math.exp(float(-(p * (p + 1e-30).log()).sum())))
        mx.append(float(p.max() * p.numel()))
    return {"ema_eff_codewords": sum(ppl) / len(ppl), "ema_worst_max_ratio": max(mx)}


def values(run, epoch):
    v = row(run, epoch)
    try:
        v.update(ema(run, epoch))
    except Exception:
        v.update({"ema_eff_codewords": None, "ema_worst_max_ratio": None})
    return v


KEYS = MAIN + REPORT + ["ema_eff_codewords", "ema_worst_max_ratio"]


def cell(arm, ds, ep):
    per, est, why = {}, True, []
    for s in G.SEEDS:
        a = values(C.run_dirs(ds, G.arm_tag(arm, ds, s))[0][0], ep)
        b = values(C.bu0_dir(ds, s), ep)
        d = {k: (a[k] - b[k]) if fin(a[k]) and fin(b[k]) else None for k in KEYS}
        per[s] = {"arm": a, "bu0": b, "delta_vs_bu0": d}
        for k in MAIN:
            if not (fin(a[k]) and fin(b[k]) and fin(d[k])):
                est = False
                why.append(f"s{s} {k} missing or non-finite")
    mean = {}
    for k in KEYS:
        v = [per[s]["delta_vs_bu0"][k] for s in G.SEEDS]
        m = sum(v) / 3 if all(fin(x) for x in v) else None
        mean[k] = m if m is not None and fin(m) else None
        if k in MAIN and mean[k] is None:
            est = False
            why.append(f"mean delta {k} non-finite")
    rules = {}
    if est:
        dm = [per[s]["delta_vs_bu0"]["eval_mAP_at_R"] for s in G.SEEDS]
        rules["D1 mean dmAP >= -.008"] = mean["eval_mAP_at_R"] >= -0.008
        rules["D2 not all three dmAP < 0"] = not all(x < 0 for x in dm)
        rules["D3 mean dunique >= -.05"] = mean["eval_unique_code_ratio"] >= -0.05
        rules["D4 mean ddead <= +.05"] = mean["eval_dead_code_ratio_mean"] <= 0.05
    status = "NOT ESTABLISHED" if not est else ("no harm" if all(rules.values()) else "harm")
    return {"dataset": ds, "epoch": ep, "per_seed": per, "mean_delta_vs_bu0": mean, "rules": rules, "status": status, "why": why}


def verdict(cells):
    st = {c["dataset"]: c["status"] for c in cells}
    if any(s == "NOT ESTABLISHED" for s in st.values()):
        return "NOT ESTABLISHED"
    bad = [d for d, s in st.items() if s != "no harm"]
    return "no harm on all three" if not bad else "harm on " + ", ".join(bad)


def f4(x, sign=True):
    return "NA" if x is None else (f"{x:+.4f}" if sign else f"{x:.4f}")


def mean_of(c, who, k):
    xs = [c["per_seed"][s][who][k] for s in G.SEEDS]
    return f4(sum(xs) / 3, False) if all(fin(x) for x in xs) else "NA"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(G.ARMS))
    ap.add_argument("--cells_check", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        print(f"{a.out_dir} exists; refusing")
        return 2
    cc = json.load(open(a.cells_check))
    if cc.get("mode") != "cells" or cc.get("arm") != a.arm or cc.get("pass") is not True:
        print("cells_check is not a passing cells check of this arm; refusing")
        return 3
    res = {}
    for name, eps in (("P", P), ("L", {ds: L for ds in P})):
        cs = [cell(a.arm, ds, eps[ds]) for ds in P]
        res[name] = {"cells": cs, "verdict": verdict(cs)}
    os.makedirs(a.out_dir)
    json.dump({"prereg": "stageQR/PREREGISTRATION_QR.md", "arm": a.arm, "removed": G.ARMS[a.arm], "base_value": G.BASE_VAL,
               "results": res}, open(os.path.join(a.out_dir, "TABLE_QR.json"), "x"), indent=1)
    md = [f"# QR table: {a.arm} = BU0 with {G.ARMS[a.arm]} 0.0 (Delta = arm - BU0, paired by seed; validation split, trainer in-run "
          "eval + training-EMA usage; not a significance test)", ""]
    for key, v in res.items():
        md += [f"## {key}: **{v['verdict']}**", "",
               "| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |",
               "|---|---|---|---|---|---|---|---|---|"]
        for c in v["cells"]:
            dm = "/".join(f4(c["per_seed"][s]["delta_vs_bu0"]["eval_mAP_at_R"]) for s in G.SEEDS)
            base = " / ".join(mean_of(c, "bu0", k) for k in MAIN)
            rules = " ".join("T" if x else "F" for x in c["rules"].values()) if c["rules"] else "NA"
            md.append(f"| {c['dataset']} | e{c['epoch']:03d} | {dm} | {f4(c['mean_delta_vs_bu0']['eval_mAP_at_R'])} | "
                      f"{f4(c['mean_delta_vs_bu0']['eval_unique_code_ratio'])} | {f4(c['mean_delta_vs_bu0']['eval_dead_code_ratio_mean'])} | "
                      f"{base} | {rules} | {c['status']} |")
        md += ["", "Report only (no expected direction):", "",
               "| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |", "|---|---|---|---|---|---|---|"]
        for c in v["cells"]:
            for k in REPORT + ["ema_eff_codewords", "ema_worst_max_ratio"]:
                md.append(f"| {c['dataset']} | e{c['epoch']:03d} | {SHORT[k]} | {mean_of(c, 'bu0', k)} | {mean_of(c, 'arm', k)} | "
                          + "/".join(f4(c["per_seed"][s]["delta_vs_bu0"][k]) for s in G.SEEDS)
                          + f" | {f4(c['mean_delta_vs_bu0'][k])} |")
        md.append("")
    open(os.path.join(a.out_dir, "TABLE_QR.md"), "x").write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
