import json, glob, csv, os, numpy as np
V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021"
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
import sys   # addenda PDS / PDN (2026-10-29): copy of epoch_sensitivity_pdt.py; argv[1] = coco | nus
DS = sys.argv[1] if len(sys.argv) > 1 else "coco"
PRE = {"coco": "mscoco_setting1_td1_coco", "nus": "nuswide_setting1_td1_nus"}[DS]
ARMS = {"coco": [("base", "v6c1f_coco", "V6c1fK64apG0PS_N44"), ("PDT", "vpdt_coco", "V6c1fK64apG0PSPDT_N44"), ("D3", "vzc_coco", "V6c1fK64apG0PSS_N44"),
                 ("PDS", "vpds_coco", "V6c1fK64apG0PSPDTS_N44")],
        "nus": [("base", "v6f_nus", "V6fK64apG0PS_N9"), ("PDN", "vpdn_nus", "V6fK64apG0PSPDT_N9")]}[DS]
EP = {"coco": [4, 9, 14, 19, 24, 29, 34, 39, 44], "nus": [4, 9]}[DS]
for name, sub, tag in ARMS:
    rows = {}
    for s in (42, 43, 44):
        d = runs.get((DS, tag, str(s)))
        log = {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))} if d else {}
        for e in EP:
            g = glob.glob(f"{V}/{sub}/gstrat/{PRE}_{tag}_s{s}__e{e:03d}.json")
            sl = glob.glob(f"{V}/{sub}/slot/{PRE}_{tag}_s{s}__e{e:03d}.json")
            S4 = json.load(open(g[0]))["codon"]["lexical"]["S"]["value"] if g else np.nan
            cos = json.load(open(sl[0]))[f"e{e:03d}"]["deployed"]["slot_token_cos_mean"] if sl else np.nan
            uq = json.load(open(sl[0]))[f"e{e:03d}"]["deployed"]["unique_tuple_ratio"] if sl else np.nan
            m = log.get(e, {}).get("eval_mAP_at_R", "")
            rows.setdefault(e, []).append((float(m) if m not in ("", None) else np.nan, S4, cos))
    print(f"== {name}")
    for e in EP:
        a = np.array(rows[e], dtype=float)
        n = np.sum(~np.isnan(a), axis=0)
        print(f"  e{e:02d}  mAP {np.nanmean(a[:,0]):.4f}  S4 {np.nanmean(a[:,1]):+.3f}  cos {np.nanmean(a[:,2]):.3f}   n {list(n)}")
