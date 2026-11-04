"""P5W summary (2026-11-03; decision_rgs8_completed_p5w_20261103.txt section 3) -> stageRA/SUMMARY_P5W.md.
P5 on the SELECTED recipe: permuted arm (--text_slot_permutation 1,2,3,0) vs its selected parent, global-first BIOG, codon lexical
R_slot_by_axis (rows = slots 1-4, columns = canonical axes primary / slot 2 / action / scene), the P15B rule unchanged:
  primary: R[slot4, primary] >= T and R[slot4, primary] > R[slot1, primary] on all three seeds (the P15B CFG thresholds: COCO .18, NUS .15,
  Flickr .10);
  secondary (reported separately): R[slot1, slot-2 axis] > R[slot2, slot-2 axis] on all three seeds.
A missing or non-finite value is never a pass: for COCO / Flickr the paired evidence is complete only when all 3 permuted AND all 3 selected-parent
matrices are finite (otherwise INCOMPLETE, exit 1). NUS N9 is REUSED from P15B (stageRA/p15b; no parent matrix in that branch; no NUS retraining).
Descriptive; n = 3; no test."""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); RA = os.path.join(TD, "stageRA")
CFG = {"coco_T10W15": dict(perm="td1_coco_V6c1fK64apG0PSLT10W15P_N44", parent="td1_coco_V6c1fK64apG0PSLT10W15_N44", T=0.18, dir=os.path.join(HERE, "out"), reused=False,
                           axes="primary / other object / action / scene"),
       "flickr25k_base_N9": dict(perm="td1_flickr_V6fK64apG0PSP_N9", parent="td1_flickr_V6fK64apG0PS_N9", T=0.10, dir=os.path.join(HERE, "out"), reused=False,
                                 axes="primary / condition / action / scene"),
       "nus_base_N9 (reused, P15B)": dict(perm="nus_V6fK64apG0PSP_N9", parent=None, T=0.15, dir=os.path.join(RA, "p15b"), reused=True,
                                          axes="primary / condition / action / scene")}


def R(path):
    if not os.path.exists(path):
        return None
    m = json.load(open(path))["codon"]["lexical"]["matrix"]["R_slot_by_axis"]
    return m if all(x is not None and math.isfinite(float(x)) for row in m for x in row) else None


def main():
    f = lambda row: " / ".join(f"{x:+.3f}" for x in row)
    L = ["# P5W — axis-permutation control (slot ← axis 1,2,3,0) on the SELECTED recipe, global-first BIOG", "",
         "Permuted arm = the selected parent's exact command + new tag + --text_slot_permutation 1,2,3,0 (from scratch, same seed / epochs / caches).",
         "Matrix = stagePD/slot_axis_matrix.py under stageRA/postbio_score.py --mode BIOG with the P15B arguments; canonical reference axes; codon",
         "lexical R (log ratio of own-slot to other-slot sharing; rows = slots 1-4, columns = axes). Under the permutation the primary-object caption",
         "trains slot 4 and the slot-2 caption trains slot 1. Rule (P15B, unchanged): primary R[slot4, primary] >= T and > R[slot1, primary] on all",
         "three seeds; secondary R[slot1, slot-2 axis] > R[slot2, slot-2 axis] on all three seeds. Non-finite / missing -> not a pass. n = 3; no test.", ""]
    out = {}
    for ds, c in CFG.items():
        P = {s: R(os.path.join(c["dir"], f"matrix_{c['perm']}_s{s}.json")) for s in (42, 43, 44)}
        Q = {s: R(os.path.join(c["dir"], f"matrix_{c['parent']}_s{s}.json")) for s in (42, 43, 44)} if c["parent"] else {}
        L += [f"## {ds}{' — REUSED from P15B (no retraining)' if c['reused'] else ''}", "", f"Axes (columns): {c['axes']}; T = {c['T']}.", ""]
        miss_p = [s for s, v in P.items() if v is None]; miss_q = [s for s, v in Q.items() if v is None] if c["parent"] else []
        if miss_p or miss_q:
            L += [f"INCOMPLETE — missing / non-finite matrices: permuted {miss_p or 'none'}, selected parent {miss_q or 'none'}; no reading.", ""]
            out[ds] = {"verdict": "INCOMPLETE", "missing_perm": miss_p, "missing_parent": miss_q}; continue
        L.append(f"Inputs: permuted {len(P)} / 3 finite" + (f"; selected parent {len(Q)} / 3 finite." if c["parent"] else "; no parent matrix in the reused P15B branch.") + "")
        L.append("")
        r41 = [P[s][3][0] for s in P]; r11 = [P[s][0][0] for s in P]; rn1 = [P[s][0][1] for s in P]; rn2 = [P[s][1][1] for s in P]
        prim = all(x >= c["T"] for x in r41) and all(x > y for x, y in zip(r41, r11)); sec = all(x > y for x, y in zip(rn1, rn2))
        L += ["| seed | R[slot4, primary] | R[slot1, primary] | primary rule | R[slot1, slot-2 axis] | R[slot2, slot-2 axis] | secondary |", "|---|---|---|---|---|---|---|"]
        for i, s in enumerate(P):
            L.append(f"| {s} | {r41[i]:+.3f} | {r11[i]:+.3f} | {'✓' if r41[i] >= c['T'] and r41[i] > r11[i] else '✗'} | {rn1[i]:+.3f} | {rn2[i]:+.3f} | {'✓' if rn1[i] > rn2[i] else '✗'} |")
        L += ["", f"P5 primary: {'FOLLOWS' if prim else 'NOT'} (3 / 3 required); secondary slot-2 axis move: {'yes' if sec else 'no'}.", "",
              "Full 4 × 4 matrices (rows slot 1..4; columns primary / slot 2 / action / scene):", ""]
        for s in P:
            L.append(f"- permuted s{s}: " + " | ".join(f"slot{j + 1}: {f(P[s][j])}" for j in range(4)))
        for s in Q:
            L.append(f"- selected parent s{s}: " + " | ".join(f"slot{j + 1}: {f(Q[s][j])}" for j in range(4)))
        L.append("")
        out[ds] = {"verdict": "FOLLOWS" if prim else "NOT", "secondary": sec, "r41": r41, "r11": r11, "rn1": rn1, "rn2": rn2, "perm": P, "parent": Q}
    done = [ds for ds, v in out.items() if v.get("verdict") != "INCOMPLETE"]
    L += [f"Completion: {len(done)} / {len(CFG)} dataset readings complete; new cells need 6 permuted + 6 selected-parent finite matrices "
          f"({'all present' if all(out[d].get('verdict') != 'INCOMPLETE' for d in CFG if CFG[d]['parent']) else 'NOT all present'}).", ""]
    L += ["Scope: a causal check of position meaning for the selected recipe's primary-object (and slot-2) axis. It does not show that every axis",
          "follows, and it does not address unique / retrieval / weak axes / absolute decoding reliability / unseen composition. NUS is reused."]
    open(os.path.join(RA, "SUMMARY_P5W.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_p5w.json"), "w"), indent=1)
    print("\n".join(L))
    return 0 if all(v.get("verdict") != "INCOMPLETE" for v in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
