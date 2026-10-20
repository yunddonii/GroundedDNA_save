"""Mechanism tables for the S2 log entry (read-only over existing result JSONs).
Slot structure (deployed forward), d4d6 (train/deploy codeword agreement, caption-routed vs deployed codeword S over the four
local axes) and D7c (COCO slot-1 mass ratio on the named object, deployed) for the base S1b (Stage S1 files) and the two S2
arms (Stage S2 files); means over seeds. The S1b d4d6 uses each run's own (old) captions, the S2 d4d6 the v3 captions."""
import glob, json, os, re
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
PAT = re.compile(r"td1_(coco|nus|flickr)_(S1b|S2c|S2n)_N(\d+)_s(\d+)")
ARMS = ("S1b", "S2c", "S2n")
LENS = (("coco", (39, 44)), ("nus", (4, 9)), ("flickr", (4, 9)))


def key(name):
    m = PAT.search(name)
    return None if m is None else (m.group(1), int(m.group(3)), m.group(2), int(m.group(4)))


ss, d4, d7 = {}, {}, {}
for p in (f"{TD}/stageS1/slot_structure_all.json", f"{TD}/stageS2/slot_structure_s2.json"):
    for n, v in json.load(open(p)).items():
        k = key(n)
        if k:
            ss[k] = v["deployed"]
for d in (f"{TD}/stageS1/d4d6", f"{TD}/stageS2/d4d6"):
    for p in glob.glob(d + "/*.json"):
        k = key(os.path.basename(p))
        if k:
            j = json.load(open(p))
            d4[k] = {"agree": float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in j["D4_pairwise"].values()])),
                     "tr": j["A3_codeword_lexical_train_routed"]["S"]["value"], "dep": j["A3_codeword_lexical_deployed"]["S"]["value"]}
for d in (f"{TD}/stageS1/d7c", f"{TD}/stageS2/d7c"):
    for p in glob.glob(d + "/*.json"):
        k = key(os.path.basename(p))
        if k:
            (_, v), = json.load(open(p))["runs"].items()
            d7[k] = v["deployed"]["slot1_primary_object"]["mean"]

f = lambda xs: f"{np.mean(xs):.3f}±{np.std(xs, ddof=1):.3f}" if len(xs) > 1 else "—"
print("## slot structure (deployed)\n")
print("| dataset, length | arm | n | slot-token cos | routing overlap | slot NMI | unique 4-slot tuples |")
print("|---|---|---|---|---|---|---|")
for ds, Ns in LENS:
    for N in Ns:
        for arm in ARMS:
            r = [ss[(ds, N, arm, s)] for s in (42, 43, 44) if (ds, N, arm, s) in ss]
            if r:
                print(f"| {ds} N{N} | {arm} | {len(r)} | {f([x['slot_token_cos_mean'] for x in r])} | {f([x['slot_overlap_mean'] for x in r])} | "
                      f"{f([x['nmi_mean'] for x in r])} | {f([x['unique_tuple_ratio'] for x in r])} |")
print("\n## d4d6 (means over seeds)\n")
print("| dataset, length | agreement S1b / S2c / S2n | caption-routed codeword S S1b / S2c / S2n | deployed codeword S S1b / S2c / S2n |")
print("|---|---|---|---|")
for ds, Ns in LENS:
    for N in Ns:
        cols = []
        for fld in ("agree", "tr", "dep"):
            v = []
            for arm in ARMS:
                xs = [d4[(ds, N, arm, s)][fld] for s in (42, 43, 44) if (ds, N, arm, s) in d4]
                v.append("—" if not xs else (f"{np.mean(xs):.3f}" if fld == "agree" else f"{np.mean(xs):+.3f}"))
            cols.append(" / ".join(v))
        print(f"| {ds} N{N} | " + " | ".join(cols) + " |")
print("\n## D7c COCO slot-1 mass ratio (deployed), per seed\n")
for N in (39, 44):
    print(f"- N{N}: " + "; ".join(f"{arm} " + " / ".join(f"{d7[('coco', N, arm, s)]:.2f}" if ('coco', N, arm, s) in d7 else "—"
                                                    for s in (42, 43, 44)) for arm in ARMS))
