"""Bidirectional absolute rates (2026-11-01, supervision directive_existing_bidirectional_report_20261101.txt) from EXISTING near-codon outputs only
(codon_distance_sharing.py, global-first DNA, validation pair population). For the working recipes and their OFF controls, per axis and stratum
(all_pairs, global_differs): P(d=0 | share), P(d=1 | share), the reference P(d=0), P(d=1), P(share | d=0 / 1), lift_0 / lift_1 (= P(share|d)/P(share)
= P(d|share)/P(d)), seed means over 42-44; integer counts per seed in the appendix. Missing inputs are shown as such. No new extraction or threshold."""
import json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); PB = os.path.join(RA, "postbio", "near")
AXC = ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]; AXN = ["C_primary_object", "C_condition", "C_action", "C_scene_type"]
GROUPS = [
    ("COCO", "T10W15 (working)", AXC, [os.path.join(RA, "rcd", "out", "curnear", f"coco_T10W15_s{s}.json") for s in (42, 43, 44)]),
    ("COCO", "OFF-W15 (system control, CTLW)", AXC, [os.path.join(RA, "ctlw", "out", "near", f"coco_OFFW15_s{s}.json") for s in (42, 43, 44)]),
    ("NUS", "base (working)", AXN, [os.path.join(PB, f"nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s{s}__e009.json") for s in (42, 43, 44)]),
    ("NUS", "OFF (matched to base)", AXN, [os.path.join(PB, f"nuswide_setting1_td1_nus_S2cK64G0OFF_N9_s{s}__e009.json") for s in (42, 43, 44)]),
    ("Flickr", "base (working)", AXN, [os.path.join(PB, f"flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s{s}__e009.json") for s in (42, 43, 44)]),
    ("Flickr", "OFF (matched to base)", AXN, [os.path.join(PB, f"flickr25k_setting1_td1_flickr_S2condK64G0OFF_N9_s{s}__e009.json") for s in (42, 43, 44)]),
]
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None
FIELDS = [("p_d_given_share", 0), ("p_d_given_share", 1), ("p_d", 0), ("p_d", 1), ("p_share_given_d", 0), ("p_share_given_d", 1), ("lift", 0), ("lift", 1)]


def main():
    L = ["# Bidirectional absolute rates on the global-first DNA — working recipes and their OFF controls (existing validation outputs)", "",
         "share = the two images share an element of that axis (lexical rule); d = base distance between the two images' codons in that axis's slot.",
         "lift_d = P(share | d) / P(share) = P(d | share) / P(d) (same pair population). Seed means over 42-44. global_differs = pairs whose GLOBAL",
         "CODEWORD differs (it does not control all other context and is not an unseen-combination test). OFF-W15 / OFF are system controls.", "",
         "| dataset | model | axis | stratum | P(d=0 | share) | P(d=1 | share) | P(d=0) | P(d=1) | P(share | d=0) | P(share | d=1) | lift_0 | lift_1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    A = ["", "## Appendix — integer counts per seed (pairs, share_pairs, n_d / share_d for d = 0 and 1)", "",
         "| dataset | model | axis | stratum | seed | pairs | share_pairs | n_0 | share_0 | n_1 | share_1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    missing = []
    for ds, model, AX, paths in GROUPS:
        js = [jl(p) for p in paths]
        if not all(js):
            missing.append(f"{ds} {model}: " + ", ".join(os.path.basename(p) for p, j in zip(paths, js) if not j))
            L.append(f"| {ds} | {model} | — | — | not reported (input missing) | | | | | | | |"); continue
        for ax in AX:
            for st in ("all_pairs", "global_differs"):
                rows = [j["per_axis"][ax][st] for j in js]
                vals = []
                for key, d in FIELDS:
                    v = [r["by_distance"][str(d)][key] for r in rows]
                    vals.append("—" if any(x is None for x in v) else f"{np.mean(v):.3f}" if key != "lift" else f"{np.mean(v):.2f}")
                L.append(f"| {ds} | {model} | {ax.replace('C_', '')} | {st} | " + " | ".join(vals) + " |")
                for s, r in zip((42, 43, 44), rows):
                    b0, b1 = r["by_distance"]["0"], r["by_distance"]["1"]
                    A.append(f"| {ds} | {model} | {ax.replace('C_', '')} | {st} | {s} | {r['pairs']} | {r['share_pairs']} | {b0['n']} | {b0['share']} | {b1['n']} | {b1['share']} |")
    L += ["", "Inputs missing: " + ("; ".join(missing) if missing else "none")] + A
    open(os.path.join(RA, "SUMMARY_BIDIRECTIONAL_WORKING.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L[:12])); print("missing:", missing or "none")


if __name__ == "__main__":
    main()
