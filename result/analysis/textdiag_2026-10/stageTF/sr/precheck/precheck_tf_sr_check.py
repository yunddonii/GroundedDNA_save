"""Precheck of tf_sr_check.py on real artifacts (read only; outputs only under a scratch directory given as argv[1]).
C1 entry_check on the 18 real BU0 entries (built by tf_sr_manifest.entry, output paths redirected to scratch): no problem.
C2 window negative: the same entry with window_expected shifted -> exactly one problem, the window item.
C3 full_range negative: a BU0TW run entry (args has full_range False) offered as arm BU0 with full_range key removed is fine, but a TW
   entry whose args lack the key while arm != BU0 is refused (simulated by a scratch copy of args.txt without the key).
K1 contract on the real v2.2 entry output (stageSR/v22_check/out_entry_20261211, Flickr e009 s42, BU0TW_s42 vs BU0_s42) with pins = current
   hashes: pass.
K2-K6 negatives (each must fail exactly the named item): wrong dataset; wrong pinned entry hash; one input path swapped; wrong baseline;
   mode compat."""
import copy
import importlib.util
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRD = os.path.dirname(HERE)
SCR = sys.argv[1]
os.makedirs(SCR, exist_ok=False)


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


M = load("tfm", os.path.join(SRD, "tf_sr_manifest.py"))
K = load("tfc", os.path.join(SRD, "tf_sr_check.py"))
res = {}
ents = []
for ds in ("coco", "nus", "flickr"):
    for ep in M.EPOCHS[ds]:
        for s in M.SEEDS:
            x = M.entry(ds, "BU0", s, ep, M.run_dir(ds, f"td1_{ds}_{M.RECIPE[ds]}BU0_N59_s{s}"), out_codes=os.path.join(SCR, "codes"), mix="top1")
            c = os.path.join(M.TWCODES, ds, f"e{ep:03d}", f"BU0_{ds}_s{s}.npz")
            x["reference"] = M.stored_ref(c, os.path.splitext(c)[0] + ".json", x["checkpoint_sha256"], "pc")
            ents.append(x)
res["C1 18 real BU0 entries pass entry_check"] = all(K.entry_check(e) == [] for e in ents) and len(ents) == 18
e = copy.deepcopy(ents[0]); e["window_expected"] = ["0.55", "0.9"]
b = K.entry_check(e)
res["C2 shifted window refused (only that item)"] = len(b) == 1 and b[0].startswith("args top-p window")
# C3: a TW arm entry; then a scratch args copy without the full_range key, offered as a non-BU0 arm
d = M.run_dir("flickr", "td1_flickr_V6fK64apG0PSBU0TW_N59_s42")
saved = copy.deepcopy(M.WINDOW)
M.WINDOW["BU0TFS"]["flickr"] = ("0.4", "0.8")
tw = M.entry("flickr", "BU0TFS", 42, 9, d, out_codes=os.path.join(SCR, "codes"), mix="top1")
M.WINDOW.clear(); M.WINDOW.update(saved)
tw["reference"] = {"kind": "new_run"}
ok_tw = K.entry_check(tw) == []
a2 = os.path.join(SCR, "args_nofr.txt")
with open(tw["args"]) as f, open(a2, "w") as g:
    g.writelines(l for l in f if not l.startswith("routing_adaptive_topp_full_range-"))
tw2 = dict(tw, args=a2, args_sha256=K.sha(a2))
b2 = K.entry_check(tw2)
bu = dict(tw2, arm="BU0")
b3 = K.entry_check(bu)
res["C3 full_range: TW arm ok; key absent refused for an arm, allowed for BU0"] = ok_tw and len(b2) == 1 and "full_range" in b2[0] and b3 == []
# contract
O = os.path.join(K.SR, "v22_check", "out_entry_20261211", "v22_flickr_e009_s42.json")
side = json.load(open(O + ".contract.json"))
inputs = {n: v["path"] for n, v in side["inputs"].items()}
pins = {os.path.join(K.SR, f): K.sha(os.path.join(K.SR, f)) for f in list(K.V22_FILES.values()) + list(K.FROZEN.values())}
it, _ = K.contract_check(pins, O, "score", "flickr", "BU0_s42", inputs)
res["K1 real v2.2 output passes"] = all(it.values())


def only(it, names):
    return sorted(k for k, v in it.items() if not v) == sorted(names)


it, _ = K.contract_check(pins, O, "score", "nus", "BU0_s42", inputs)
res["K2 wrong dataset"] = only(it, ["dataset", "train_admission", "output_dataset"])
p2 = dict(pins); p2[os.path.join(K.SR, "sr_score_v22.py")] = "0" * 64
it, _ = K.contract_check(p2, O, "score", "flickr", "BU0_s42", inputs)
res["K3 wrong pinned entry hash"] = only(it, ["entry_pinned"])
i2 = dict(inputs); i2["BU0_s42"] = inputs["BU0TW_s42"]
it, _ = K.contract_check(pins, O, "score", "flickr", "BU0_s42", i2)
res["K4 input path swapped"] = only(it, ["inputs_equal_expected"])
it, _ = K.contract_check(pins, O, "score", "flickr", "BU0TW_s42", inputs)
res["K5 wrong baseline"] = only(it, ["bootstrap_vs_baseline"])
it, _ = K.contract_check(pins, O, "compat", "flickr", "BU0_s42", inputs)
res["K6 mode compat on a score output"] = only(it, ["mode", "perquery", "compat_record"])
for k, v in res.items():
    print(("OK   " if v else "FAIL ") + k)
print("ALL OK" if all(res.values()) else "NOT OK")
sys.exit(0 if all(res.values()) else 1)
