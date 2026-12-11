"""TR table + pre-registered verdict (PREREGISTRATION_TR.md section 3; derived from stageTK/table_tk.py before any TR result). Reads log.csv
rows and the training-EMA codeword usage buffer quantizer.cluster_size of the endpoint checkpoints (CPU, weights_only). No forward.
  table_tr.py --cells_check out/cells/cells_check.json --out_dir out/table
Needs a passing cells_check. BU0TPR vs base BU0, paired by seed, at P (COCO e044 / NUS e009 / Flickr e009) and L (e059).
Harm rule (identical to LRM / QR / EK): D1 mean dmAP >= -.008; D2 not all three dmAP < 0; D3 mean dunique >= -.05; D4 mean ddead <= +.05;
"no harm" iff D1-D4; any missing / non-finite main input -> NOT ESTABLISHED. Endpoint verdict: "no harm on all three" iff every dataset
is "no harm"; else "harm on <datasets>" (or NOT ESTABLISHED).
Report-only (no expected direction, no verdict): train / val routing mean effective k and fraction top-1, train / val free_plan_agree,
eval base normalized entropy, duplicate rate, val codon_joint, train entropy, train quant, train text_code_kl, train plan distill,
EMA effective codewords and EMA worst max ratio; train / val fraction of patches keeping all 4 local slots (arm only; BU0 does
not log it).
Mechanism readings with a pre-registered direction (not part of the harm verdict): M2 NUS val fraction keeping all 4 slots > 0 in
all three seeds (BU0 = 0 by construction); M3 train and val mean effective k delta > 0 in all three seeds, per dataset x endpoint.
Writes TABLE_TR.json / TABLE_TR.md (refuses to overwrite); all inputs are read before the output directory is created."""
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
REPORT = ["train_routing_mean_effective_k", "val_routing_mean_effective_k", "train_routing_fraction_top1", "val_routing_fraction_top1",
          "train_free_plan_agree", "val_free_plan_agree", "eval_mean_base_normalized_entropy", "eval_duplicate_rate",
          "val_loss_codon_joint", "train_loss_entropy", "train_loss_quant", "train_loss_text_code_kl", "train_loss_plan_distill",
          "train_routing_fraction_all_slots", "val_routing_fraction_all_slots"]
SHORT = {"eval_mAP_at_R": "mAP@R", "eval_unique_code_ratio": "unique", "eval_dead_code_ratio_mean": "dead",
         "train_routing_mean_effective_k": "train effective k", "val_routing_mean_effective_k": "val effective k",
         "train_routing_fraction_top1": "train fraction top-1", "val_routing_fraction_top1": "val fraction top-1",
         "train_free_plan_agree": "train free_plan_agree", "val_free_plan_agree": "val free_plan_agree",
         "eval_mean_base_normalized_entropy": "base_H", "eval_duplicate_rate": "dup", "val_loss_codon_joint": "val codon_joint",
         "train_loss_entropy": "train entropy", "train_loss_quant": "train quant", "train_loss_text_code_kl": "train text_code_kl",
         "train_loss_plan_distill": "train plan distill", "ema_eff_codewords": "EMA eff. codewords",
         "ema_worst_max_ratio": "EMA worst max ratio", "train_routing_fraction_all_slots": "train fraction all 4 slots",
         "val_routing_fraction_all_slots": "val fraction all 4 slots"}


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = _mod("check_tr_for_table", os.path.join(TD, "stageTR", "check_tr.py"))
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


def cell(ds, ep):
    per, est, why = {}, True, []
    for s in G.SEEDS:
        m, w = C.run_dirs(ds, G.arm_tag(ds, s))
        assert len(m) == 1 and not w, ("arm run dir", ds, s, m, w)
        a = values(m[0], ep)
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


def mechanism(cells):
    """pre-registered mechanism readings (direction fixed in PREREGISTRATION_TR.md section 3); not part of the harm verdict."""
    out = []
    for c in cells:
        per = c["per_seed"]
        if c["dataset"] == "nus":
            v = [per[s]["arm"]["val_routing_fraction_all_slots"] for s in G.SEEDS]
            est = all(fin(x) for x in v)
            out.append({"item": "M2 NUS val fraction keeping all 4 slots > 0 (BU0 = 0 by construction)", "dataset": "nus",
                        "epoch": c["epoch"], "values": v, "status": ("met" if all(x > 0 for x in v) else "not met") if est else "NOT ESTABLISHED"})
        for k in ("train_routing_mean_effective_k", "val_routing_mean_effective_k"):
            d = [per[s]["delta_vs_bu0"][k] for s in G.SEEDS]
            est = all(fin(x) for x in d)
            out.append({"item": f"M3 {SHORT[k]} delta > 0 in all three seeds", "dataset": c["dataset"], "epoch": c["epoch"], "values": d,
                        "status": ("met" if all(x > 0 for x in d) else f"not met ({sum(x > 0 for x in d)}/3)") if est else "NOT ESTABLISHED"})
    return out


def f4(x, sign=True):
    return "NA" if x is None else (f"{x:+.4f}" if sign else f"{x:.4f}")


def mean_of(c, who, k):
    xs = [c["per_seed"][s][who][k] for s in G.SEEDS]
    return f4(sum(xs) / 3, False) if all(fin(x) for x in xs) else "NA"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells_check", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        print(f"{a.out_dir} exists; refusing")
        return 2
    cc = json.load(open(a.cells_check))
    if cc.get("mode") != "cells" or cc.get("arm") != G.ARM or cc.get("pass") is not True:
        print("cells_check is not a passing cells check of this arm; refusing")
        return 3
    res = {}
    for name, eps in (("P", P), ("L", {ds: L for ds in P})):
        cs = [cell(ds, eps[ds]) for ds in P]
        res[name] = {"cells": cs, "verdict": verdict(cs), "mechanism": mechanism(cs)}
    os.makedirs(a.out_dir)
    json.dump({"prereg": "stageTR/PREREGISTRATION_TR.md", "arm": G.ARM, "flags": list(G.ARM_FLAGS), "results": res},
              open(os.path.join(a.out_dir, "TABLE_TR.json"), "x"), indent=1)
    md = [f"# TR table: {G.ARM} = BU0 with {' '.join(G.ARM_FLAGS)} (Delta = arm - BU0, paired by seed; validation split, trainer "
          "in-run eval + training-EMA usage; not a significance test)", ""]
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
        md += ["", "Mechanism (pre-registered direction; not part of the harm verdict):", "",
               "| item | dataset | epoch | s42/43/44 | status |", "|---|---|---|---|---|"]
        for m in v["mechanism"]:
            md.append(f"| {m['item']} | {m['dataset']} | e{m['epoch']:03d} | " + "/".join(f4(x, 'delta' in m['item']) for x in m["values"])
                      + f" | {m['status']} |")
        md += ["", "Report only (no expected direction; 'all 4 slots' is logged by the arm only, so BU0 and delta are NA):", "",
               "| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |", "|---|---|---|---|---|---|---|"]
        for c in v["cells"]:
            for k in REPORT + ["ema_eff_codewords", "ema_worst_max_ratio"]:
                md.append(f"| {c['dataset']} | e{c['epoch']:03d} | {SHORT[k]} | {mean_of(c, 'bu0', k)} | {mean_of(c, 'arm', k)} | "
                          + "/".join(f4(c["per_seed"][s]["delta_vs_bu0"][k]) for s in G.SEEDS)
                          + f" | {f4(c['mean_delta_vs_bu0'][k])} |")
        md.append("")
    open(os.path.join(a.out_dir, "TABLE_TR.md"), "x").write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
