"""Stage V7 step 0 — correction 2026-11-13 (supervision audit_v7_g0_20261113, 491d75f7): re-aggregation of the EXISTING out/g0_*.json only,
no model run. Adds the same-space G-b comparison (caption-centroid agreement read in the space of the centroids it is compared with),
per-seed G-a differences at stored precision, per-seed slot-token cosine (adapted values: checkpoint-dependent), and the full usage range.
Does not modify out/g0_*.json, out/summary_g0.json or summarize_g0.py. Output: out/SUMMARY_G0_SAMESPACE_20261113.md + .json."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "out")
COCO = ["coco_s42", "coco_s43", "coco_s44"]; ALL = COCO + ["nus_s42", "flickr_s42"]
R = {n: json.load(open(os.path.join(O, f"g0_{n}.json"))) for n in ALL}
ag = lambda n, key: [R[n]["codebook"][key][str(m)]["agree_with_caption"] for m in range(1, 5)]
ch = lambda n, key: [R[n]["codebook"][key][str(m)]["chance"] for m in range(1, 5)]
f4 = lambda v: " / ".join(f"{x:.4f}" for x in v)
L = ["# Stage V7 step 0 — correction 2026-11-13: same-space comparisons (re-aggregation of existing JSON, no run)", "",
     "Stored readings are rounded to 4 decimals in out/g0_*.json; differences below are computed from those stored values.", ""]

L += ["## 1. G-b caption-centroid agreement, same readout space (slots 1-4: primary / slot 2 / action / scene)", "",
      "Each row reads the plan's pooled frozen-key slot token against the centroids of the stated space. STU|raw vs NEAR-c|c (the 2026-11-12 table) mixed the routing change with the readout space.", "",
      "| dataset | plan (readout space) | agreement | chance |", "|---|---|---|---|"]
out = {"Gb_same_space": {}}
rows = [("STU", "STU|raw"), ("STU", "STU|c"), ("NEAR-c E", "NEAR-c|E|c"), ("NEAR-c S2", "NEAR-c|S2|c"), ("NEAR E", "NEAR|E|raw"), ("NEAR E", "NEAR|E|c"),
        ("MEAN E", "MEAN|E|raw"), ("MEAN-c E", "MEAN-c|E|c"), ("CAP E", "CAP|E|raw"), ("CAP-c E", "CAP-c|E|c")]
for ds, ns in (("COCO (3-ckpt mean)", COCO), ("NUS s42", ["nus_s42"]), ("Flickr s42", ["flickr_s42"])):
    for lab, key in rows:
        a = [sum(ag(n, key)[m] for n in ns) / len(ns) for m in range(4)]; c = [sum(ch(n, key)[m] for n in ns) / len(ns) for m in range(4)]
        sp = key.split("|")[-1]
        L.append(f"| {ds} | {lab} ({sp}) | {f4(a)} | {f4(c)} |"); out["Gb_same_space"][f"{ds}|{key}"] = a
L += ["", "| dataset | difference in the centred space | primary | slot 2 | action | scene |", "|---|---|---|---|---|---|"]
for ds, ns in (("COCO", COCO), ("NUS", ["nus_s42"]), ("Flickr", ["flickr_s42"])):
    for lab, key in (("NEAR-c E - STU", "NEAR-c|E|c"), ("NEAR-c S2 - STU", "NEAR-c|S2|c")):
        d = [sum(ag(n, key)[m] - ag(n, "STU|c")[m] for n in ns) / len(ns) for m in range(4)]
        L.append(f"| {ds} | {lab} | " + " | ".join(f"{x:+.4f}" for x in d) + " |"); out["Gb_same_space"][f"{ds}|{lab}"] = d
    d = [sum(ag(n, "STU|c")[m] - ag(n, "STU|raw")[m] for n in ns) / len(ns) for m in range(4)]
    L.append(f"| {ds} | STU centred - STU raw (readout only) | " + " | ".join(f"{x:+.4f}" for x in d) + " |"); out["Gb_same_space"][f"{ds}|readout_shift_STU"] = d

L += ["", "## 2. G-a per checkpoint (COCO): candidate is one fixed routing; STU is three trained checkpoints", "",
      "| checkpoint | STU primary / other | NEAR-c E: d primary / d other | NEAR-c S2: d primary / d other |", "|---|---|---|---|"]
out["Ga_per_ckpt"] = {}
for n in COCO:
    r = R[n]["readings"]; s = (r["STU|primary_top1"], r["STU|other_top1"])
    e = (r["NEAR-c|E|primary_top1"] - s[0], r["NEAR-c|E|other_top1"] - s[1]); q = (r["NEAR-c|S2|primary_top1"] - s[0], r["NEAR-c|S2|other_top1"] - s[1])
    L.append(f"| {n} | {s[0]:.4f} / {s[1]:.4f} | {e[0]:+.4f} / {e[1]:+.4f} | {q[0]:+.4f} / {q[1]:+.4f} |"); out["Ga_per_ckpt"][n] = {"E": e, "S2": q}
L += ["", "Frozen routing readings (top-1, mass ratio, slots per patch, zero rows) are identical across the three COCO checkpoints; the slot-token cosine is not, because it pools each checkpoint's adapted values:", "",
      "| variant | slot-token cos s42 / s43 / s44 |", "|---|---|"]
for v in ("STU", "CAP|E", "MEAN|E", "NEAR|E", "NEAR-c|E", "NEAR-c|S2"):
    L.append(f"| {v} | {f4([R[n]['readings'][f'{v}|slot_token_cos'] for n in COCO])} |")

L += ["", "## 3. Codebook use, full range over every stored variant (not only the tabled ones)", "", "| run | min used of 64 (variant, slot) | NEAR-c E used, slots 1-4 |", "|---|---|---|"]
for n in ALL:
    cb = R[n]["codebook"]; m = min((cb[k][s]["used"], k, s) for k in cb for s in cb[k])
    L.append(f"| {n} | {m[0]} ({m[1]}, slot {m[2]}) | {' / '.join(str(cb['NEAR-c|E|c'][str(s)]['used']) for s in range(1, 5))} |")
json.dump(out, open(os.path.join(O, "summary_g0_samespace_20261113.json"), "w"), indent=1)
open(os.path.join(O, "SUMMARY_G0_SAMESPACE_20261113.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
