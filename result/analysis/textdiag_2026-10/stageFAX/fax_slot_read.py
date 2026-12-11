"""(2026-11-30 item 1) Flickr slot reading under the CLOSED condition-axis definition (FLICKR_CONDITION_AXIS_DEFINITION_20261130.md):
groups condition = {sky, clouds, sunset, night}, scene = {indoor, sea, lake, river, water}, object = the 13 SR object labels
(portrait, plant_life ambiguous, not used). Stored SR attempt-2 validation codes (final BIOG), CURRENT and text-OFF s42/43/44.
Per slot (1..4) and group, on validation-query x opt_train-gallery pairs judged in the group (both images carry >= 1 group label):
E1 = P(same slot codon | share a group label), precision = P(share | same codon), lift = precision / base rate, U1 = P(same codon |
judged, no shared label). Also per condition label: P(same slot-2 codon | both carry the label). New measurement; it does not
relabel any earlier result. Usage: fax_slot_read.py OUT.json"""
import json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageRD")); sys.path.insert(0, os.path.join(TD, "stageSR"))
from rd_analyze import pair_stats  # noqa: E402
import sr_data as D  # noqa: E402
G = {"condition": ["sky", "clouds", "sunset", "night"], "scene": ["indoor", "sea", "lake", "river", "water"],
     "object": ["people", "car", "female", "male", "baby", "animals", "dog", "bird", "tree", "flower", "food", "structures", "transport"]}
out = {}
for arm in ("CURRENT", "OFF"):
    for s in (42, 43, 44):
        z = np.load(os.path.join(TD, f"stageSR/out/codes_attempt2_20261125/{arm}_flickr_s{s}.npz"))
        ql, gl = z["q_labels"].astype(bool), z["g_labels"].astype(bool); r = {}
        for g, names in G.items():
            ix = [D.FLICKR_COLUMNS.index(n) for n in names]
            for m in range(1, 5):
                r[f"{g}/slot{m}"] = pair_stats(z["q_slot"][:, m], z["g_slot"][:, m], ql[:, ix], gl[:, ix])
        for n in G["condition"]:
            c = D.FLICKR_COLUMNS.index(n); qi, gi = np.flatnonzero(ql[:, c]), np.flatnonzero(gl[:, c])
            eq = (z["q_slot"][qi, 2][:, None, :] == z["g_slot"][gi, 2][None, :, :]).all(-1)
            r[f"label/{n}/slot2_same_codon_rate"] = round(float(eq.mean()), 4); r[f"label/{n}/n_query"] = int(len(qi))
        out[f"{arm}_s{s}"] = r
json.dump(out, open(sys.argv[1], "x"), indent=1)
for g in G:
    for m in range(1, 5):
        k = f"{g}/slot{m}"
        print(k, " | ".join(f"{a}: lift " + "/".join(str(out[f'{a}_s{s}'][k]['lift']) for s in (42, 43, 44)) +
                            " E1 " + "/".join(str(out[f'{a}_s{s}'][k]['E1']) for s in (42, 43, 44)) for a in ("CURRENT", "OFF")))
for n in G["condition"]:
    print(n, {a: [out[f"{a}_s{s}"][f"label/{n}/slot2_same_codon_rate"] for s in (42, 43, 44)] for a in ("CURRENT", "OFF")}, out["CURRENT_s42"][f"label/{n}/n_query"])
