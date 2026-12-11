"""Q1 R4 table: router_probe readings BU0 vs BU0TW on COCO (12 cells, modes D and T). Descriptive; per seed; Δ = BU0TW - BU0 of the
image means on the same 1,000 validation rows (no paired interval). Usage: q1_router_table.py CELLS_DIR OUT_MD"""
import json, os, sys

D_ = sys.argv[1]
SEEDS, EPS = (42, 43, 44), ("044", "059")
L = []
w = L.append


def load(arm, s, ep):
    return json.load(open(os.path.join(D_, f"rp_{arm}_s{s}_e{ep}.json")))


def get(r, mode, key, slot=None, sub=None):
    M = r["modes"][mode]
    if key.startswith("mass_ratio_"):
        x = M[key]
        if sub == "slot1_minus_mean234":
            return x["slot1_minus_mean234"]["mean"]
        return x["per_slot"][slot]["mean"]
    if key.endswith("_per_slot"):
        return M[key][slot]
    return M[key]["mean"]


ROWS = [("k_mean", None, None, "patches: mean slots per patch"),
        ("eff_frac_per_slot", 0, None, "slot1 effective patch fraction"),
        ("eff_frac_per_slot", 1, None, "slot2 effective patch fraction"),
        ("slot_mass_per_slot", 0, None, "slot1 mass share"),
        ("mass_ratio_primary", 0, None, "slot1 mass ratio on primary-object map (chance 1)"),
        ("mass_ratio_primary", 1, None, "slot2 mass ratio on primary-object map"),
        ("mass_ratio_primary", None, "slot1_minus_mean234", "primary map: slot1 − mean(slot2-4)"),
        ("mass_ratio_other", 1, None, "slot2 mass ratio on other-object map"),
        ("mass_ratio_other", 0, None, "slot1 mass ratio on other-object map"),
        ("mass_ratio_fg", 0, None, "slot1 mass ratio on foreground map"),
        ("mass_ratio_largest", 0, None, "slot1 mass ratio on largest-object map"),
        ("HI_pairs_mean", None, None, "slot overlap (histogram intersection, mean over pairs)"),
        ("slot_token_cos", None, None, "slot-token cosine (mean over pairs)")]

w("# Stage TW follow-up Q1 R4: where the local slots route on COCO (router_probe, BU0 vs BU0TW)")
w("")
w("Post hoc, descriptive; 1,000 validation rows; GT maps from stageRA/coco_targets_v6c1f.npz (primary = caption primary object matched "
  "to a COCO category; mass ratio = Σ_p w_m(p)·cov(p) / mean_p cov(p), chance 1; rows with coverage outside [.01, .80] skipped by the "
  "probe). Route D = deployment (caption-free student, the route of the scored codes); route T = caption route seen in training. "
  "Per seed BU0 → BU0TW; Δ signs over s42/s43/s44. Slot numbering: slot1 = object, slot2 = other objects, slot3 = action, slot4 = place.")
w("")
for mode in ("D", "T"):
    for ep in EPS:
        w(f"## route {mode}, e{ep}")
        w("")
        w("| reading | s42 | s43 | s44 | Δ signs |")
        w("|---|---|---|---|---|")
        for key, slot, sub, label in ROWS:
            cells, sg = [], ""
            for s in SEEDS:
                b, t = get(load("BU0", s, ep), mode, key, slot, sub), get(load("BU0TW", s, ep), mode, key, slot, sub)
                cells.append(f"{b:.3f} → {t:.3f}")
                sg += "+" if t > b else ("−" if t < b else "0")
            w(f"| {label} | " + " | ".join(cells) + f" | {sg} |")
        n = load("BU0", 42, ep)["modes"][mode]["mass_ratio_primary"]["n"]
        w("")
        w(f"(primary-map rows n = {n})")
        w("")
open(sys.argv[2], "x").write("\n".join(L) + "\n")
print("\n".join(L))
