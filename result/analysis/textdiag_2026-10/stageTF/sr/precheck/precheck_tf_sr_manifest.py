"""Precheck of tf_sr_manifest.py on real artifacts (no extraction, read only). M1: every BU0 entry (3 ds x 2 ep x 3 seeds) builds with
the stage-TW stored-code reference. M2 (negative): a stage-TW BU0TW run offered as BU0TFS / BU0TFD is refused on the window item.
M3 (positive control of M2): the same TW run passes when the expected window is set to the TW window (module copy, real file untouched).
M4: WINDOW of the manifest == gen_tf WINDOW / ARM_WINDOW; ARMS order BU0, BU0TFS, BU0TFD; 54-entry assertion present."""
import copy
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tfm", os.path.join(os.path.dirname(HERE), "tf_sr_manifest.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
TWW = {"coco": ("0.4", "0.8"), "nus": ("0.3", "0.7"), "flickr": ("0.4", "0.8")}
res = {}
n = 0
for ds in ("coco", "nus", "flickr"):
    for ep in M.EPOCHS[ds]:
        for s in M.SEEDS:
            d = M.run_dir(ds, f"td1_{ds}_{M.RECIPE[ds]}BU0_N59_s{s}")
            x = M.entry(ds, "BU0", s, ep, d, mix="top1")
            c = os.path.join(M.TWCODES, ds, f"e{ep:03d}", f"BU0_{ds}_s{s}.npz")
            r = M.stored_ref(c, os.path.splitext(c)[0] + ".json", x["checkpoint_sha256"], "precheck")
            assert r["kind"] == "stored_code_gate" and x["window_expected"] == list(M.G.WINDOW[ds])
            n += 1
res["M1 BU0 entries + TW stored refs"] = n == 18
neg = 0
for arm in M.G.ARMS:
    for ds in ("coco", "nus", "flickr"):
        d = M.run_dir(ds, f"td1_{ds}_{M.RECIPE[ds]}BU0TW_N59_s42")
        try:
            M.entry(ds, arm, 42, M.PRIMARY[ds], d, mix="top1")
        except SystemExit as e:
            neg += "args window" in str(e)
res["M2 TW run refused as TF arm (window) 6/6"] = neg == 6
saved = copy.deepcopy(M.WINDOW)
pos = 0
for arm in M.G.ARMS:
    for ds in ("coco", "nus", "flickr"):
        M.WINDOW[arm][ds] = TWW[ds]
        d = M.run_dir(ds, f"td1_{ds}_{M.RECIPE[ds]}BU0TW_N59_s42")
        x = M.entry(ds, arm, 42, M.PRIMARY[ds], d, mix="top1")
        pos += x["window_expected"] == list(TWW[ds])
        M.WINDOW.clear(); M.WINDOW.update(copy.deepcopy(saved))
res["M3 same TW run passes with the TW window 6/6"] = pos == 6
res["M4 windows from gen_tf, arm order"] = (M.WINDOW["BU0"] == dict(M.G.WINDOW) and all(M.WINDOW[a] == dict(M.G.ARM_WINDOW[a]) for a in M.G.ARMS)
                                          and [a for a, _, _ in M.ARMS] == ["BU0", "BU0TFS", "BU0TFD"]
                                          and "assert len(entries) == 54" in open(M.__file__).read())
for k, v in res.items():
    print(("OK   " if v else "FAIL ") + k)
print("ALL OK" if all(res.values()) else "NOT OK")
sys.exit(0 if all(res.values()) else 1)
