"""Stage V7 step 0 summary: applies PREREGISTRATION.md (this folder) to out/g0_*.json -> out/SUMMARY_G0.md + out/summary_g0.json.
Matched gamma: per run and space, the S<gamma> whose CAP (raw space) / CAP-c (centred space) slots per patch is closest to the same anchor
under E. G-a candidates: NEAR and NEAR-c, each under E and under its matched S. Pass = 3-seed COCO mean of top-1 primary AND other above
STU, and both above STU on >= 2 of 3 seeds. Carried = highest mean of the two among passers."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "out")
COCO = ["coco_s42", "coco_s43", "coco_s44"]; OTHER = ["nus_s42", "flickr_s42"]
R = {n: json.load(open(os.path.join(O, f"g0_{n}.json"))) for n in COCO + OTHER}
AVAIL = {"coco": 1000, "nus": 1050, "flickr": 500}           # held-out training rows per cache (amendment 2)
for n, r in R.items():
    assert r["rows"] == min(1000, AVAIL[n.split("_")[0]]), (n, r["rows"])
    assert r["stu_router_calls_per_forward"] == [1], (n, r["stu_router_calls_per_forward"])
g = lambda n, k: R[n]["readings"][k]
lines = ["# Stage V7 step 0 — summary (PREREGISTRATION.md)", ""]

# positive control
pc = [g("coco_s42", f"CAP|E|{t}_top1") for t in ("primary", "other", "background")]
ref = [.69, .81, .38]; pc_ok = all(abs(x - y) <= .02 for x, y in zip(pc, ref))
lines += [f"Positive control (COCO s42 CAP|E vs stored eps_sweep frozen@0.015 .69 / .81 / .38): {pc[0]:.3f} / {pc[1]:.3f} / {pc[2]:.3f} -> {'PASS' if pc_ok else 'FAIL'}", ""]
if not pc_ok:
    open(os.path.join(O, "SUMMARY_G0.md"), "w").write("\n".join(lines) + "\nSTOP: positive control failed; nothing else is read.\n"); sys.exit(2)

gammas = R["coco_s42"]["gammas"]
def matched(n, cap):
    e = g(n, f"{cap}|E|slots_per_patch")
    return min(gammas, key=lambda x: (abs(g(n, f"{cap}|S{x:g}|slots_per_patch") - e), -x))
match = {n: {"raw": matched(n, "CAP"), "c": matched(n, "CAP-c")} for n in R}
lines += ["Matched gamma (raw / centred): " + ", ".join(f"{n} {m['raw']:g} / {m['c']:g}" for n, m in match.items()), ""]

def cands(n):
    return {"NEAR|E": "NEAR|E", "NEAR|S*": f"NEAR|S{match[n]['raw']:g}", "NEAR-c|E": "NEAR-c|E", "NEAR-c|S*": f"NEAR-c|S{match[n]['c']:g}",
            "MEAN|E": "MEAN|E", "MEAN|S*": f"MEAN|S{match[n]['raw']:g}", "MEAN-c|E": "MEAN-c|E", "MEAN-c|S*": f"MEAN-c|S{match[n]['c']:g}",
            "CAP|E": "CAP|E", "CAP-c|E": "CAP-c|E"}

hdr = "| variant | top-1 primary (s42 / s43 / s44; mean) | top-1 other | top-1 background | mass primary / other | slots/patch | slot cos | zero-row |"
lines += ["## G-a, COCO (STU = the run's own deployed student)", "", hdr, "|---|---|---|---|---|---|---|---|"]
def row(lab, keys):
    def cell(k):
        v = [g(n, f"{keys[n]}|{k}") for n in COCO]; return " / ".join(f"{x:.3f}" for x in v) + f"; {sum(v) / 3:.3f}", sum(v) / 3, v
    p, o, b = cell("primary_top1"), cell("other_top1"), cell("background_top1")
    mp = sum(g(n, f"{keys[n]}|mass_ratio_primary") for n in COCO) / 3; mo = sum(g(n, f"{keys[n]}|mass_ratio_other") for n in COCO) / 3
    sp = sum(g(n, f"{keys[n]}|slots_per_patch") for n in COCO) / 3; sc = sum(g(n, f"{keys[n]}|slot_token_cos") for n in COCO) / 3
    zr = max(g(n, f"{keys[n]}|zero_row") for n in COCO)
    lines.append(f"| {lab} | {p[0]} | {o[0]} | {b[0]} | {mp:.2f} / {mo:.2f} | {sp:.2f} | {sc:.3f} | {zr:.3f} |")
    return p, o
stu = row("STU", {n: "STU" for n in COCO})
verdict = {}
for lab in ["CAP|E", "CAP-c|E", "MEAN|E", "MEAN|S*", "MEAN-c|E", "MEAN-c|S*", "NEAR|E", "NEAR|S*", "NEAR-c|E", "NEAR-c|S*"]:
    p, o = row(lab, {n: cands(n)[lab] for n in COCO})
    if lab.startswith(("NEAR", "MEAN")):
        mean_ok = p[1] > stu[0][1] and o[1] > stu[1][1]
        seeds = sum(1 for i in range(3) if p[2][i] > stu[0][2][i] and o[2][i] > stu[1][2][i])
        verdict[lab] = {"pass": bool(mean_ok and seeds >= 2), "mean_both_above": mean_ok, "seeds_both_above": seeds, "score": (p[1] + o[1]) / 2}
lines += ["", "| candidate | mean both above STU | seeds both above (of 3) | verdict |", "|---|---|---|---|"]
for lab, v in verdict.items():
    lines.append(f"| {lab} | {v['mean_both_above']} | {v['seeds_both_above']} | {'PASS' if v['pass'] else 'fail'} |")
near_pass = {k: v for k, v in verdict.items() if k.startswith("NEAR") and v["pass"]}
carried = max(near_pass, key=lambda k: near_pass[k]["score"]) if near_pass else None
lines += ["", f"G-a: {'PASS, carried ' + carried + ' (highest mean of the two top-1 among passers; selection disclosed)' if carried else 'no NEAR variant passes'}."
          f" MEAN variants passing: {[k for k, v in verdict.items() if k.startswith('MEAN') and v['pass']] or 'none'} (prediction: none).", ""]

# G-b
lines += ["## G-b, codebook use of the text centroids (slot tokens pooled from frozen keys by each plan; nearest centroid of the same space)", "",
          "| run | variant | used of 64, slots 1-4 | perplexity, slots 1-4 | agreement with own caption's centroid (chance) |", "|---|---|---|---|---|"]
gb_rows = {}
for n in COCO + OTHER:
    for lab in (["STU", "CAP|E", "MEAN|E", "NEAR|E", "NEAR-c|E"] + ([carried] if carried and carried not in ("NEAR|E", "NEAR-c|E") else [])):
        key = cands(n).get(lab, lab); sp = "c" if "-c" in lab else "raw"; cb = R[n]["codebook"][f"{key}|{sp}"]
        used = [cb[str(m)]["used"] for m in range(1, 5)]; ppl = [cb[str(m)]["perplexity"] for m in range(1, 5)]
        ag = [f"{cb[str(m)]['agree_with_caption']:.2f} ({cb[str(m)]['chance']:.2f})" for m in range(1, 5)]
        gb_rows[(n, lab)] = (used, ppl)
        lines.append(f"| {n} | {key} ({sp}) | {' / '.join(map(str, used))} | {' / '.join(f'{x:.1f}' for x in ppl)} | {' / '.join(ag)} |")
gb = None
if carried:
    ok = []
    for n in OTHER + ["coco"]:
        if n == "coco":
            used = [sum(gb_rows[(c, carried)][0][m] for c in COCO) / 3 for m in range(4)]; ppl = [sum(gb_rows[(c, carried)][1][m] for c in COCO) / 3 for m in range(4)]
        else:
            used, ppl = gb_rows[(n, carried)]
        ok.append((n, all(u >= 32 for u in used) and all(p >= 16 for p in ppl)))
    gb = ok
    lines += ["", "G-b for the carried variant (every local slot used >= 32 and perplexity >= 16): " + ", ".join(f"{n} {'PASS' if v else 'collapse risk'}" for n, v in ok)]

# G-c
st = json.load(open(os.path.join(os.path.dirname(HERE), "stagePCM", "relation", "stats_all.json")))
lines += ["", "## G-c, caption relation (read from stagePCM/relation/stats_all.json, no new computation)", "",
          "| dataset | axis | eligible rows | positive | negative | unknown | rows with no positive at B = 64 |", "|---|---|---|---|---|---|---|"]
for ds, axes in st.items():
    for ax, v in axes.items():
        lines.append(f"| {ds} | {ax} | {v['eligible_rows']:.3f} | {v['P']:.4f} | {v['N']:.3f} | {v['unknown']:.3f} | {v['no_positive_B64']:.2f} |")

# G-d
zr = max(v for n in R for k, v in R[n]["readings"].items() if k.endswith("|zero_row"))
nz = {lab: max(R[n]["readings"][f"{lab}|nearzero_row"] for n in R) for lab in ("STU", "NEAR|E", "NEAR-c|E", "CAP|E")}
lines += ["", f"## G-d: largest zero-row share over every variant and run = {zr:.4f}; near-zero (row mass < .01 x image mean), max over runs: "
          + ", ".join(f"{k} {v:.4f}" for k, v in nz.items()),
          f"Rule: {'< .01 under both operators -> step 5 needs a dustbin slot or a 1 - max-share weight (user decision)' if zr < .01 else '>= .01 -> unrouted patches exist'}."]

out = {"positive_control": pc, "matched_gamma": match, "verdict": verdict, "carried": carried, "gb": gb, "max_zero_row": zr}
json.dump(out, open(os.path.join(O, "summary_g0.json"), "w"), indent=1)
open(os.path.join(O, "SUMMARY_G0.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
