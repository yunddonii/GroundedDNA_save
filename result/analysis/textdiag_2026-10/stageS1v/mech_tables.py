"""Mechanism tables for the S1v log entry (read-only over existing result JSONs).
Slot structure (deployed forward) and d4d6 (train/deploy agreement, caption-routed vs deployed codeword S) for
S1b / S1d (stageS1) and S1v (stageS1v); deployed codeword- and codon-level S_obj from the a3v2 JSONs."""
import json, os, re, glob
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
PAT = re.compile(r"td1_(coco|nus|flickr)_(S1b|S1d|S1v)_N(\d+)_s(\d+)")
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"],
       "flickr": ["C_primary_object", "C_secondary_object"]}


def key(name):
    m = PAT.search(name)
    return None if m is None else (m.group(1), int(m.group(3)), m.group(2), int(m.group(4)))


ss = {}
for p in (f"{TD}/stageS1/slot_structure_all.json", f"{TD}/stageS1v/slot_structure_s1v.json"):
    for n, v in json.load(open(p)).items():
        k = key(n)
        if k:
            ss[k] = v["deployed"]
d4 = {}
for d in (f"{TD}/stageS1/d4d6", f"{TD}/stageS1v/d4d6"):
    for p in glob.glob(d + "/*.json"):
        k = key(os.path.basename(p))
        if not k:
            continue
        j = json.load(open(p))
        ag = [v["p_same_codeword_train_vs_deploy"] for ax, v in j["D4_pairwise"].items()]
        d4[k] = {"agree": float(np.mean(ag)), "tr": j["A3_codeword_lexical_train_routed"]["S"]["value"],
                 "dep": j["A3_codeword_lexical_deployed"]["S"]["value"]}
a3 = {}
for d in (f"{TD}/stageS1/a3v2", f"{TD}/stageS1v/a3v2"):
    for p in glob.glob(d + "/*.json"):
        k = key(os.path.basename(p))
        if not k:
            continue
        j = json.load(open(p))
        o = {}
        for lvl in ("codeword", "codon"):
            pa = j[lvl]["lexical"]["per_axis"]
            v = [pa[ax]["R"] if pa.get(ax) else None for ax in OBJ[k[0]]]
            o[lvl] = None if None in v else float(np.mean(v))
        a3[k] = o

f = lambda xs: f"{np.mean(xs):.3f}±{np.std(xs, ddof=1):.3f}" if len(xs) > 1 else "—"
print("## slot structure (deployed)\n")
print("| dataset, length | arm | n | slot-token cos | routing overlap | eff. slots per patch | eff. patches per slot | slot NMI | unique 4-slot tuples |")
print("|---|---|---|---|---|---|---|---|---|")
for ds, Ns in (("coco", (39, 44)), ("nus", (4, 9)), ("flickr", (4, 9))):
    for N in Ns:
        for arm in ("S1b", "S1d", "S1v"):
            r = [ss[(ds, N, arm, s)] for s in (42, 43, 44) if (ds, N, arm, s) in ss]
            if not r:
                continue
            print(f"| {ds} N{N} | {arm} | {len(r)} | {f([x['slot_token_cos_mean'] for x in r])} | {f([x['slot_overlap_mean'] for x in r])} | "
                  f"{f([x['eff_slots_per_patch'] for x in r])} | {f([float(np.mean(x['eff_patches_per_slot'])) for x in r])} | "
                  f"{f([x['nmi_mean'] for x in r])} | {f([x['unique_tuple_ratio'] for x in r])} |")
print("\n## d4d6 (mean over seeds)\n")
print("| dataset, length | agreement S1b / S1d / S1v | caption-routed codeword S S1b / S1d / S1v | deployed codeword S S1b / S1d / S1v |")
print("|---|---|---|---|")
for ds, Ns in (("coco", (39, 44)), ("nus", (4, 9)), ("flickr", (4, 9))):
    for N in Ns:
        c = []
        for fld in ("agree", "tr", "dep"):
            vals = []
            for arm in ("S1b", "S1d", "S1v"):
                xs = [d4[(ds, N, arm, s)][fld] for s in (42, 43, 44) if (ds, N, arm, s) in d4]
                vals.append(f"{np.mean(xs):+.3f}" if fld != "agree" and xs else (f"{np.mean(xs):.3f}" if xs else "—"))
            c.append(" / ".join(vals))
        print(f"| {ds} N{N} | " + " | ".join(c) + " |")
print("\n## deployed S_obj per seed (codeword | codon), S1b -> S1v, delta\n")
for ds, Ns in (("coco", (39, 44)), ("nus", (4, 9)), ("flickr", (4, 9))):
    for N in Ns:
        row = []
        for lvl in ("codeword", "codon"):
            ds_ = []
            for s in (42, 43, 44):
                b, v = a3.get((ds, N, "S1b", s)), a3.get((ds, N, "S1v", s))
                ds_.append("—" if not b or not v or b[lvl] is None or v[lvl] is None else f"{v[lvl] - b[lvl]:+.3f}")
            row.append(f"{lvl} Δ " + " / ".join(ds_))
        print(f"- {ds} N{N}: " + " ; ".join(row))
