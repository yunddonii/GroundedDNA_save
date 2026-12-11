"""Addendum P15B summary: P1-P5 on the global-first DNA next to the RAW readings of addenda W / X (same definitions and thresholds)."""
import glob, json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); V6 = os.path.join(os.path.dirname(RA), "stageV6"); PB = os.path.join(RA, "postbio")
CFG = {"coco": dict(pre="mscoco_setting1_td1_coco", base="V6c1fK64apG0PS", off="S2cK64G0OFF", N=44, T=.18, ax2="C_other_object",
                    obj=["C_primary_object", "C_other_object"], labels=None, perm="coco_V6c1fK64apG0PSP_N44", raw="summary_c1f_coco.json"),
       "nus": dict(pre="nuswide_setting1_td1_nus", base="V6fK64apG0PS", off="S2cK64G0OFF", N=9, T=.15, ax2="C_condition", obj=["C_primary_object"],
                   labels=["sky", "clouds", "sunset"], perm="nus_V6fK64apG0PSP_N9", raw="summary_v6f_nus.json"),
       "flickr25k": dict(pre="flickr25k_setting1_td1_flickr", base="V6fK64apG0PS", off="S2condK64G0OFF", N=9, T=.10, ax2="C_condition",
                         obj=["C_primary_object"], labels=["sky", "clouds", "sunset", "night"], perm="flickr25k_V6fK64apG0PSP_N4", raw="summary_v6f_flickr25k.json")}
AXF = lambda c: ["C_primary_object", c["ax2"], "C_action", "C_scene_type"]
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None
L = ["# Addendum P15B — P1-P5 on the global-first DNA (BIOG) next to the RAW readings (addenda W / X)", "",
     "Same definitions and thresholds. N = the training checkpoint (--stop_after_epoch, 0-indexed: N9 = 10 epochs), not a DNA length; every code is 5 x 3 = 15 nt. P1-P4 on the final",
     "training checkpoints (COCO N44, NUS / Flickr N9); P5 on the existing permutation arms (COCO N44, NUS N9, Flickr N4 only: the Flickr P5 reading does",
     "not extend to the final N9 checkpoint as a permutation control).", "",
     "| dataset | P1 RAW / BIOG | P2 RAW / BIOG (Δ S_obj per seed, BIOG) | P3 RAW / BIOG | P4 RAW / BIOG | P5 RAW / BIOG (R[slot4, primary] per seed, BIOG) |", "|---|---|---|---|---|---|"]
out = {}
for ds, c in CFG.items():
    AX = AXF(c); g = lambda p: jl(p)["codon"]["lexical"] if jl(p) else None
    B = {s: g(os.path.join(PB, "BIOG", ds, f"{c['pre']}_{c['base']}_N{c['N']}_s{s}__e{c['N']:03d}.json")) for s in (42, 43, 44)}
    O = {s: g(os.path.join(PB, "near", "gstrat", f"{c['pre']}_{c['off']}_N{c['N']}_s{s}__e{c['N']:03d}.json")) for s in (42, 43, 44)}
    p1 = all(B[s]["S"]["ci95"][0] > 0 and sum(B[s]["per_axis"][a]["R"] > 0 for a in AX) >= 3 for s in B)
    sobj = lambda x: float(np.mean([x["per_axis"][a]["R"] for a in c["obj"]]))
    d2 = [sobj(B[s]) - sobj(O[s]) for s in B]; p2 = all(v >= c["T"] for v in d2)
    p3 = all(B[s]["per_axis"][c["ax2"]]["R"] > 0 and B[s]["per_axis"][c["ax2"]]["R"] > O[s]["per_axis"][c["ax2"]]["R"] for s in B)
    ln = jl(os.path.join(RA, "p15b", f"labelnmi_{ds}.json")); p4 = None
    if ln:
        runs = ln["runs"]; key = lambda m, s: next(k for k in runs if f"_{m}_N{c['N']}_s{s}+" in k)
        t = {s: runs[key(c["base"], s)]["nmi_corrected_per_slot"] for s in (42, 43, 44)}; o = {s: runs[key(c["off"], s)]["nmi_corrected_per_slot"] for s in (42, 43, 44)}
        if c["labels"]:
            p4 = all(all(t[s][l][2] is not None and o[s][l][2] is not None and t[s][l][2] > o[s][l][2] for s in t) for l in c["labels"])
        else:
            labs = ln["labels"]; nz = lambda v: np.nan if v is None else v; p4 = all(np.nanmean([nz(t[s][l][2]) for l in labs]) > np.nanmean([nz(o[s][l][2]) for l in labs]) for s in t)
    Ms = [jl(os.path.join(RA, "p15b", f"matrix_{c['perm']}_s{s}.json")) for s in (42, 43, 44)]; p5 = None; r41 = []
    if all(Ms):
        Rm = [np.array(m["codon"]["lexical"]["matrix"]["R_slot_by_axis"], dtype=float) for m in Ms]
        r41 = [r[3, 0] for r in Rm]; r11 = [r[0, 0] for r in Rm]; rn1 = [r[0, 1] for r in Rm]; rn2 = [r[1, 1] for r in Rm]
        p5 = ("FOLLOWS" if all(x >= c["T"] for x in r41) and all(x > y for x, y in zip(r41, r11)) else "not") + (" + slot-2 axis moves" if all(x > y for x, y in zip(rn1, rn2)) else "")
    raw = jl(os.path.join(V6, c["raw"])) or {}; rl = raw.get("lengths", {}).get(f"N{c['N']}", {})
    r4 = (raw.get("P4", {}).get(f"N{c['N']}") or {}).get("pass"); r5 = (raw.get("P5") or {}).get("primary_reading")
    out[ds] = {"P1": p1, "P2": p2, "P2_d": d2, "P3": p3, "P4": p4, "P5": p5, "P5_r41": r41}
    fm = lambda v: "PASS" if v is True else ("fail" if v is False else str(v))
    L.append(f"| {ds} | {fm(rl.get('P1'))} / {fm(p1)} | {fm(rl.get('P2'))} / {fm(p2)} ({' / '.join(f'{x:+.3f}' for x in d2)}) | {fm(rl.get('P3'))} / {fm(p3)} | "
             f"{fm(r4)} / {fm(p4)} | {r5} / {p5} ({' / '.join(f'{x:+.3f}' for x in r41)}) |")
json.dump(out, open(os.path.join(RA, "summary_p15b.json"), "w"), indent=1, default=str)
open(os.path.join(RA, "SUMMARY_P15B.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
