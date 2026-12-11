"""Aggregate CC0 outputs: per dataset x endpoint, arm - GF (primary, D1-D3 as pre-registered) and arm - RAW (cost), plus validity,
GF edits on each arm, merges and collisions. Writes TABLE_CC0.md / TABLE_CC0.json next to the outputs."""
import glob, json, math, os, sys
import numpy as np
od = sys.argv[1]; rows = {}
for p in sorted(glob.glob(os.path.join(od, "cc0_*_s4?_?.json"))):
    _, ds, s, e = os.path.basename(p)[:-5].split("_"); r = json.load(open(p))
    assert r["gates_pass"], p
    rows.setdefault((ds, e), {})[int(s[1:])] = r
ARMS = ["RAW", "GF", "F1", "F2"]; md = ["# CC0 table (validation; arm - GF primary, D1-D3 pre-registered; not a significance test)", ""]
out = {}
for ds in ("coco", "nus", "flickr"):
    for e in ("P", "L"):
        R = rows.get((ds, e), {}); seeds = sorted(R)
        if seeds != [42, 43, 44]:
            md.append(f"## {ds} {e}: NOT ESTABLISHED (seeds {seeds})"); continue
        md += [f"## {ds} {e}", "", "| arm | mAP@R mean | d vs GF s42/43/44 | mean | D1 D2 | unique mean | d vs GF | D3 | status | valid k/N (3 seeds) | GF edits on arm | slot codon changed vs RAW (k/N, 3 seeds) |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a in ARMS:
            m = [R[s]["arms"][a]["mAP_at_R"] for s in seeds]; g = [R[s]["arms"]["GF"]["mAP_at_R"] for s in seeds]
            u = [R[s]["arms"][a]["unique_db"] for s in seeds]; ug = [R[s]["arms"]["GF"]["unique_db"] for s in seeds]
            d = [x - y for x, y in zip(m, g)]; du = [x - y for x, y in zip(u, ug)]
            assert all(math.isfinite(x) for x in m + g + u + ug)
            D1 = np.mean(d) >= -.008; D2 = not all(x < 0 for x in d); D3 = np.mean(du) >= -.05
            v = [R[s]["arms"][a]["valid"] for s in seeds]; ge = [R[s]["arms"][a]["gf_edits_on_this_arm"] for s in seeds]
            ch = np.sum([R[s]["arms"][a]["slot_codon_changed_vs_raw"] for s in seeds], 0).tolist(); n = sum(R[s]["arms"][a]["n_images"] for s in seeds)
            st = "-" if a == "GF" else ("no harm" if D1 and D2 and D3 else "harm")
            md.append(f"| {a} | {np.mean(m):.4f} | " + "/".join(f"{x:+.4f}" for x in d) + f" | {np.mean(d):+.4f} | {'T' if D1 else 'F'} {'T' if D2 else 'F'} | "
                      f"{np.mean(u):.4f} | {np.mean(du):+.4f} | {'T' if D3 else 'F'} | {st} | {sum(x[0] for x in v)}/{sum(x[1] for x in v)} | {sum(ge)} | "
                      + ", ".join(f"{c}/{n}" for c in ch) + " |")
            out[f"{ds}_{e}_{a}"] = {"mAP": m, "d_vs_GF": d, "unique": u, "du_vs_GF": du, "D1": bool(D1), "D2": bool(D2), "D3": bool(D3),
                                    "valid": v, "gf_edits": ge, "slot_changed_vs_raw": ch, "n_images": n,
                                    "dead": [R[s]["arms"][a]["dead_codeword_identity"] for s in seeds]}
        md += ["", "| arm | merges: excess per slot (sum 3 seeds) | max codewords per codon (max) | codewords with varying codon (sum) | code-collision pairs | label-disjoint / label-sharing / missing collisions | bad / disjoint pairs | bad / code collisions |",
               "|---|---|---|---|---|---|---|---|"]
        for a in ARMS:
            mg = [R[s]["arms"][a]["merges_db"] for s in seeds]; co = [R[s]["arms"][a]["collisions_db"] for s in seeds]
            ex = [sum(x[m]["excess"] for x in mg) for m in range(5)]; mx = [max(x[m]["max_codewords_per_codon"] for x in mg) for m in range(5)]
            vy = [sum(x[m]["codewords_with_varying_codon"] for x in mg) for m in range(5)]
            cc = sum(c["code_collision_pairs"] for c in co); bd = sum(c["collisions_label_disjoint"] for c in co)
            sh = sum(c["collisions_label_sharing"] for c in co); ms = sum(c["collisions_label_missing"] for c in co)
            dj = sum(c["pairs_label_disjoint"] for c in co)
            md.append(f"| {a} | {ex} | {mx} | {vy} | {cc} | {bd} / {sh} / {ms} | {bd}/{dj} = {bd / dj:.3g} | " + (f"{bd}/{cc} = {bd / cc:.3f}" if cc else "NA") + " |")
        md.append("")
open(os.path.join(od, "TABLE_CC0.md"), "w").write("\n".join(md)); json.dump(out, open(os.path.join(od, "TABLE_CC0.json"), "w"), indent=1, allow_nan=False)
print("table ok", len(out))
