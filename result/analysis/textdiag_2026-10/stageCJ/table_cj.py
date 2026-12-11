"""CJ table + pre-registered verdict (PREREGISTRATION_CJ.md section 3; written before any CJ result). Reads log.csv rows and the
training-EMA codeword usage buffer quantizer.cluster_size of the endpoint checkpoints (CPU, weights_only). No forward.
  table_cj.py --cells_check out/cells/cells_check.json --out_dir out/table
Needs a passing cells_check. Arm BU0CJ1 vs base BU0, paired by seed, at P (COCO e044 / NUS e009 / Flickr e009) and L (e059).
Harm rule (identical to LRM): D1 mean dmAP >= -.008; D2 not all three dmAP < 0; D3 mean dunique >= -.05; D4 mean ddead <= +.05;
"no harm" iff D1-D4; any missing / non-finite main input -> NOT ESTABLISHED. Endpoint verdict: "no harm on all three" iff every dataset
is "no harm"; else "harm on <datasets>" (or NOT ESTABLISHED).
Balance outcomes (descriptive; expected direction fixed here): B1 val_loss_codon_joint (unweighted per-slot KL(U64 || batch-mean soft
codon joint), validation batches) expected DOWN; B2a EMA effective codewords (perplexity of cluster_size over active codewords, mean of
5 codebooks) expected UP; B2b worst-bank max ratio (max over codebooks of the most-used codeword's share x K) expected DOWN.
Label per dataset x endpoint: "toward even 3/3" / "away 3/3" / "mixed k/3 toward" by seed signs (a zero delta is not toward).
Context (report only): the same quantities for BU0CJ1 - CUR-B (BU-on). Writes TABLE_CJ.json / TABLE_CJ.md (refuses to overwrite)."""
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
LOGBAL = ["val_loss_codon_joint", "train_loss_codon_joint"]
REPORT = ["eval_duplicate_rate", "eval_mean_base_normalized_entropy"]
BAL = {"val_loss_codon_joint": -1, "ema_eff_codewords": +1, "ema_worst_max_ratio": -1}
SHORT = {"eval_mAP_at_R": "mAP@R", "eval_unique_code_ratio": "unique", "eval_dead_code_ratio_mean": "dead",
         "val_loss_codon_joint": "val codon_joint", "train_loss_codon_joint": "train codon_joint", "ema_eff_codewords": "EMA eff. codewords",
         "ema_worst_max_ratio": "EMA worst max ratio", "eval_duplicate_rate": "dup", "eval_mean_base_normalized_entropy": "base_H"}


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = _mod("check_cj_for_table", os.path.join(TD, "stageCJ", "check_cj.py"))
CL = _mod("check_lrm_for_cj_table", os.path.join(TD, "stageLRM", "check_lrm.py"))
G = C.G


def fin(x):
    return isinstance(x, float) and math.isfinite(x)


def row(run, epoch):
    with open(os.path.join(run, "log.csv"), newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("epoch") == str(epoch)]
    if len(rows) != 1:
        raise ValueError(f"{run}: {len(rows)} rows for epoch {epoch}")
    out = {}
    for k in MAIN + LOGBAL + REPORT:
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


KEYS = MAIN + LOGBAL + ["ema_eff_codewords", "ema_worst_max_ratio"] + REPORT


def cell(ds, ep):
    per, est, why = {}, True, []
    for s in G.SEEDS:
        a = values(C.run_dirs(ds, G.arm_tag(ds, s))[0][0], ep)
        b = values(C.bu0_dir(ds, s), ep)
        c = values(CL.curb_dir(ds, s), ep)
        d = {k: (a[k] - b[k]) if fin(a[k]) and fin(b[k]) else None for k in KEYS}
        dc = {k: (a[k] - c[k]) if fin(a[k]) and fin(c[k]) else None for k in KEYS}
        per[s] = {"arm": a, "bu0": b, "curb": c, "delta_vs_bu0": d, "delta_vs_curb": dc}
        for k in MAIN:
            if not (fin(a[k]) and fin(b[k]) and fin(d[k])):
                est = False
                why.append(f"s{s} {k} missing or non-finite")
    mean, mean_c = {}, {}
    for k in KEYS:
        for src, dst in (("delta_vs_bu0", mean), ("delta_vs_curb", mean_c)):
            v = [per[s][src][k] for s in G.SEEDS]
            m = sum(v) / 3 if all(fin(x) for x in v) else None
            dst[k] = m if m is not None and fin(m) else None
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
    bal = {}
    for k, sgn in BAL.items():
        v = [per[s]["delta_vs_bu0"][k] for s in G.SEEDS]
        if not all(fin(x) for x in v):
            bal[k] = "NA"
            continue
        tw = sum(1 for x in v if x * sgn > 0)
        aw = sum(1 for x in v if x * sgn < 0)
        bal[k] = "toward even 3/3" if tw == 3 else ("away 3/3" if aw == 3 else f"mixed {tw}/3 toward")
    return {"dataset": ds, "epoch": ep, "per_seed": per, "mean_delta_vs_bu0": mean, "mean_delta_vs_curb": mean_c, "rules": rules,
            "status": status, "balance": bal, "why": why}


def verdict(cells):
    st = {c["dataset"]: c["status"] for c in cells}
    if any(s == "NOT ESTABLISHED" for s in st.values()):
        return "NOT ESTABLISHED"
    bad = [d for d, s in st.items() if s != "no harm"]
    return "no harm on all three" if not bad else "harm on " + ", ".join(bad)


def f4(x, sign=True):
    return "NA" if x is None else (f"{x:+.4f}" if sign else f"{x:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells_check", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        print(f"{a.out_dir} exists; refusing")
        return 2
    cc = json.load(open(a.cells_check))
    if cc.get("mode") != "cells" or cc.get("pass") is not True:
        print("cells_check is not a passing cells check; refusing")
        return 3
    res = {}
    for name, eps in (("P", P), ("L", {ds: L for ds in P})):
        cs = [cell(ds, eps[ds]) for ds in P]
        res[name] = {"cells": cs, "verdict": verdict(cs)}
    os.makedirs(a.out_dir)
    json.dump({"prereg": "stageCJ/PREREGISTRATION_CJ.md", "arm": G.ARM, "values": G.ARM_VAL, "base_values": G.BASE_VAL, "results": res},
              open(os.path.join(a.out_dir, "TABLE_CJ.json"), "x"), indent=1)
    md = ["# CJ table: BU0 + lambda_codon_joint +.01 (Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + "
          "training-EMA usage; not a significance test)", ""]
    for key, v in res.items():
        md += [f"## {key}: **{v['verdict']}**", "",
               "| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |",
               "|---|---|---|---|---|---|---|---|---|"]
        for c in v["cells"]:
            dm = "/".join(f4(c["per_seed"][s]["delta_vs_bu0"]["eval_mAP_at_R"]) for s in G.SEEDS)
            base = []
            for k in MAIN:
                xs = [c["per_seed"][s]["bu0"][k] for s in G.SEEDS]
                base.append(f4(sum(xs) / 3, False) if all(fin(x) for x in xs) else "NA")
            rules = " ".join("T" if x else "F" for x in c["rules"].values()) if c["rules"] else "NA"
            md.append(f"| {c['dataset']} | e{c['epoch']:03d} | {dm} | {f4(c['mean_delta_vs_bu0']['eval_mAP_at_R'])} | "
                      f"{f4(c['mean_delta_vs_bu0']['eval_unique_code_ratio'])} | {f4(c['mean_delta_vs_bu0']['eval_dead_code_ratio_mean'])} | "
                      f"{' / '.join(base)} | {rules} | {c['status']} |")
        md += ["", "Balance (Delta vs BU0; expected direction: val codon_joint down, EMA eff. codewords up, EMA worst max ratio down):", "",
               "| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta | label | mean delta vs CUR-B |",
               "|---|---|---|---|---|---|---|---|---|"]
        for c in v["cells"]:
            for k in BAL:
                bm = [c["per_seed"][s]["bu0"][k] for s in G.SEEDS]
                am = [c["per_seed"][s]["arm"][k] for s in G.SEEDS]
                md.append(f"| {c['dataset']} | e{c['epoch']:03d} | {SHORT[k]} | "
                          f"{f4(sum(bm) / 3, False) if all(fin(x) for x in bm) else 'NA'} | "
                          f"{f4(sum(am) / 3, False) if all(fin(x) for x in am) else 'NA'} | "
                          + "/".join(f4(c["per_seed"][s]["delta_vs_bu0"][k]) for s in G.SEEDS)
                          + f" | {f4(c['mean_delta_vs_bu0'][k])} | {c['balance'][k]} | {f4(c['mean_delta_vs_curb'][k])} |")
        md += ["", "Report-only mean deltas vs BU0: " + "; ".join(
            f"{c['dataset']} " + ", ".join(f"{SHORT[k]} {f4(c['mean_delta_vs_bu0'][k])}" for k in ["train_loss_codon_joint"] + REPORT)
            for c in v["cells"]),
            "Context mean deltas vs CUR-B (BU-on): " + "; ".join(
            f"{c['dataset']} " + ", ".join(f"{SHORT[k]} {f4(c['mean_delta_vs_curb'][k])}" for k in MAIN) for c in v["cells"]), ""]
    open(os.path.join(a.out_dir, "TABLE_CJ.md"), "x").write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
