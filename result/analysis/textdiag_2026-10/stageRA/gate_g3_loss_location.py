"""Addendum GATE G3 (2026-10-31): where slot meaning is lost — codeword vs RAW codon vs BIOG codon, v6 base finals, 3 seeds, from existing outputs
only (cwm_D_<ds>/decoding and /gstrat: codeword + codon levels on RAW; postbio/decoding_BIOG and postbio/BIOG: BIOG codon). Decoding = own-slot AP;
sharing = own-slot lift (lexical, all pairs). Descriptive, no test."""
import json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__))
DS = {"coco": ("mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44", "e044", ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]),
      "nus": ("nuswide_setting1_td1_nus_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"]),
      "flickr25k": ("flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"])}
L = ["# Addendum GATE G3 — where slot meaning is lost (v6 base, validation, seed means)", "",
     "codeword = before the codon head; RAW codon = codon-head output; BIOG = after the adopted projection. Each decoding level has its own dictionary.", ""]
out = {}
for ds, (pre, e, AX) in DS.items():
    dec = {"codeword": [], "codon_raw": [], "codon_biog": []}; lift = {"codeword": [], "codon_raw": [], "codon_biog": []}
    for s in (42, 43, 44):
        n = f"{pre}_s{s}__{e}"
        d = json.load(open(os.path.join(RA, f"cwm_D_{ds}", "decoding", n + ".json")))
        dec["codeword"].append(d["codeword"]["own_slot"]); dec["codon_raw"].append(d["codon"]["own_slot"])
        dec["codon_biog"].append(json.load(open(os.path.join(RA, "postbio", "decoding_BIOG", ds, n + ".json")))["codon"]["own_slot"])
        g = json.load(open(os.path.join(RA, f"cwm_D_{ds}", "gstrat", n + ".json")))
        lift["codeword"].append([g["codeword"]["lexical"]["per_axis"][a]["lift_own"] for a in AX])
        lift["codon_raw"].append([g["codon"]["lexical"]["per_axis"][a]["lift_own"] for a in AX])
        b = json.load(open(os.path.join(RA, "postbio", "BIOG", ds, n + ".json")))
        lift["codon_biog"].append([b["codon"]["lexical"]["per_axis"][a]["lift_own"] for a in AX])
    L += [f"## {ds} (axes {' / '.join(a[2:] for a in AX)})", "", "| level | decoding AP | own-slot lift |", "|---|---|---|"]
    for k in dec:
        L.append(f"| {k} | " + " / ".join(f"{x:.3f}" for x in np.mean(dec[k], 0)) + " | " + " / ".join(f"{x:.2f}" for x in np.mean(lift[k], 0)) + " |")
    dd = np.mean(dec["codon_raw"], 0) - np.mean(dec["codeword"], 0); db = np.mean(dec["codon_biog"], 0) - np.mean(dec["codon_raw"], 0)
    L += [f"| codeword -> RAW codon | " + " / ".join(f"{x:+.3f}" for x in dd) + " | " + " / ".join(f"{x:+.2f}" for x in np.mean(lift['codon_raw'], 0) - np.mean(lift['codeword'], 0)) + " |",
          f"| RAW -> BIOG codon | " + " / ".join(f"{x:+.3f}" for x in db) + " | " + " / ".join(f"{x:+.2f}" for x in np.mean(lift['codon_biog'], 0) - np.mean(lift['codon_raw'], 0)) + " |", ""]
    out[ds] = {k: {"dec": np.mean(dec[k], 0).tolist(), "lift": np.mean(lift[k], 0).tolist()} for k in dec}
json.dump(out, open(os.path.join(RA, "gate_g3_loss_location.json"), "w"), indent=1)
open(os.path.join(RA, "GATE_G3_LOSS_LOCATION.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
