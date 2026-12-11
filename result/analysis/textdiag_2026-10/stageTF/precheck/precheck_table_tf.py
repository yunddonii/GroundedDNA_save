"""Replay check of table_tf.py on REAL stage-TW runs (2026-12-11; PREREGISTRATION_TF.md section 6). The stage-TW arm BU0TW is fed to
table_tf's cell() / verdict() / sparsity() as if it were a sparser TF arm (in memory only: gen_tf.ARMS and arm_tag are patched in this
process; nothing is written). Every reading must equal stageTW/out/table/TABLE_TW.json: status, D1-D4, per-seed deltas, mean deltas,
sparsity labels. Exit 0 only if all equal."""
import importlib.util, json, math, os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
def mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
T = mod("table_tf_pc", os.path.join(TD, "stageTF/table_tf.py"))
TWG = mod("gen_tw_pc2", os.path.join(TD, "stageTW/gen_tw.py"))
T.G.ARMS = ("BU0TW",)
T.G.arm_tag = lambda arm, ds, s: TWG.arm_tag(ds, s)
T.SPARSER["BU0TW"] = True
ref = json.load(open(os.path.join(TD, "stageTW/out/table/TABLE_TW.json")))["results"]
bad, n = [], 0
def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b
for name, eps in (("P", T.P), ("L", {ds: T.L for ds in T.P})):
    cs = [T.cell("BU0TW", ds, eps[ds]) for ds in T.P]
    sp = T.sparsity(cs)
    if T.verdict(cs) != ref[name]["verdict"]:
        bad.append((name, "verdict"))
    for c, r in zip(cs, ref[name]["cells"]):
        for k in ("status", "rules", "mean_delta_vs_bu0"):
            n += 1
            if c[k] != r[k]:
                bad.append((name, c["dataset"], k))
        for s in T.G.SEEDS:
            n += 1
            if c["per_seed"][s]["delta_vs_bu0"] != r["per_seed"][str(s)]["delta_vs_bu0"]:
                bad.append((name, c["dataset"], s, "delta"))
    for m, r in zip(sp, ref[name]["sparsity"]):
        n += 1
        if (m["labels"], m["delta_effective_k"], m["delta_one_slot_share"], m["route"], m["dataset"]) != \
           (r["labels"], r["delta_effective_k"], r["delta_one_slot_share"], r["route"], r["dataset"]):
            bad.append((name, m["dataset"], m["route"], "sparsity"))
print(f"compared {n} items; mismatches {len(bad)}: {bad[:10]}")
print("REPLAY OK" if not bad else "REPLAY FAILED")
sys.exit(0 if not bad else 1)
