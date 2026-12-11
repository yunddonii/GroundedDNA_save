"""(2026-12-01) Summary of the FGR E1 result (score_detail_retrieval.py JSON): per model and condition type (OA = object AND action,
OS = object AND scene, all), macro lower / upper / coverage; paired CURRENT_sX - OFF_sX per seed (query-cluster bootstrap of the
lower bound and of the upper bound; conservative range); CURRENT (3-seed mean per condition) vs every other model.
Judge = blind Qwen2.5-VL-7B (model visual judgement, NOT human-verified); objects = COCO instance labels. Usage: fgr_summary.py SCORE.json OUT.md"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fgr_core as C  # noqa: E402
r = json.load(open(sys.argv[1])); out = sys.argv[2]; assert not os.path.exists(out)
M = r["models"]; types = {"OA": lambda c: c.startswith("OA"), "OS": lambda c: c.startswith("OS"), "all": lambda c: True}
L = ["# FGR detail-condition retrieval, COCO validation (E1, top-10, fixed denominator 10)", "",
     "Truth: objects = COCO instance labels; action / scene = blind model judge (Qwen2.5-VL-7B, not human-verified). lower = yes/10, upper = (yes+unknown)/10.", ""]
for t, f in types.items():
    L += [f"## {t}", "", "| model | n | lower | upper | coverage |", "|---|---|---|---|---|"]
    for m, d in M.items():
        rows = [x for x in d["rows"] if f(x["condition_id"])]
        L.append(f"| {m} | {len(rows)} | {np.mean([x['lower'] for x in rows]):.3f} | {np.mean([x['upper'] for x in rows]):.3f} | {np.mean([x['coverage'] for x in rows]):.3f} |")
    L += ["", "| pair | lower diff [95 %] | upper diff [95 %] | conservative range |", "|---|---|---|---|"]
    def pair(a, b, rows_a, rows_b, name):
        cl = [x["query_image"] for x in rows_a]
        lo = C.paired_bootstrap([x["lower"] for x in rows_a], [x["lower"] for x in rows_b], cl)
        up = C.paired_bootstrap([x["upper"] for x in rows_a], [x["upper"] for x in rows_b], cl)
        cr = (np.mean([x["lower"] - y["upper"] for x, y in zip(rows_a, rows_b)]), np.mean([x["upper"] - y["lower"] for x, y in zip(rows_a, rows_b)]))
        L.append(f"| {name} | {lo['mean']:+.3f} [{lo['lo']:+.3f}, {lo['hi']:+.3f}] | {up['mean']:+.3f} [{up['lo']:+.3f}, {up['hi']:+.3f}] | [{cr[0]:+.3f}, {cr[1]:+.3f}] |")
    for s in (42, 43, 44):
        a = [x for x in M[f"CURRENT_s{s}"]["rows"] if f(x["condition_id"])]; b = [x for x in M[f"OFF_s{s}"]["rows"] if f(x["condition_id"])]
        pair(None, None, a, b, f"CURRENT_s{s} - OFF_s{s}")
    cur = [x for x in M["CURRENT_s42"]["rows"] if f(x["condition_id"])]
    byc = {sd: {z["condition_id"]: z for z in M[f"CURRENT_s{sd}"]["rows"]} for sd in (42, 43, 44)}
    curm = [{"query_image": x["query_image"], "lower": float(np.mean([byc[sd][x["condition_id"]]["lower"] for sd in (42, 43, 44)])),
             "upper": float(np.mean([byc[sd][x["condition_id"]]["upper"] for sd in (42, 43, 44)]))} for x in cur]
    for m in M:
        if m.startswith(("CURRENT", "OFF")):
            continue
        b = [x for x in M[m]["rows"] if f(x["condition_id"])]; pair(None, None, curm, b, f"CURRENT (3-seed mean) - {m}")
    L.append("")
open(out, "x").write("\n".join(L) + "\n"); print("\n".join(L))
