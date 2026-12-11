"""ED0 primary report (supervision 78 corrections, 2026-12-07): primary = 6 states s42 (P and L) x route B (fixed bank); required gate =
Euclidean recompute on the same bank / support / tokens equals the frozen-bank lookup (k = 0, else stop); ties / degenerate tokens from
ed0_ties.py. Supplementary (separate denominators): s43 / s44 route B and route A. Reads existing outputs only."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, "out")
P = {"coco": "e044", "nus": "e009", "flickr": "e009"}
L = ["# ED0 primary report (route B fixed bank, CURRENT-BU0 s42; supervision-78 definition; descriptive, not a verdict)", "",
     "Unit: image-slot observation; 8 opt-train batches x 64 rows; the same 512 rows per slot are reused across states (not independent).",
     "Text mismatch = cosine mode (text_code_kl geometry, tau_t .07, conf = 1 - H(p_t)/log 64, accepted if conf > .2) != Euclidean mode",
     "on the same bank / support / tokens (= the text quantizer's codeword; required gate below). W = sum(conf x mismatch) / sum(conf),",
     "descriptive, not the loss value or a share of the gradient.", ""]
gate_ok = True; rows = []
for ds in ("coco", "nus", "flickr"):
    for tag, ep in (("P", P[ds]), ("L", "e059")):
        d = json.load(open(os.path.join(O, f"ed0_{ds}_s42_{ep}.json")))
        t = json.load(open(os.path.join(O, f"ties_{ds}_s42_{ep}.json")))
        for m in ("1", "2", "3", "4"):
            b, tt = d["route_B"][m], t["slots"][m]
            g = b["k_euc_recompute_img_differs"] + b["k_euc_recompute_txt_differs_valid"]
            gate_ok &= (g == 0) and t["reproduces_ed0_counts"][m]
            f = lambda x: "NA" if isinstance(x, str) else f"{x:.4f}"
            rows.append(f"| {ds} | {tag} {ep} | {m} | {b['n_rows']} | {b['n_valid_caption']} | {b['active_support']} | "
                        f"{tt['nonfinite_img']+tt['nonfinite_txt']}/{tt['zero_norm_img']+tt['zero_norm_txt']} | "
                        f"{tt['cos_tie_exact_img']+tt['cos_tie_exact_txt']}/{tt['cos_near_tie_img']+tt['cos_near_tie_txt']}/"
                        f"{tt['euc_tie_exact_img']+tt['euc_tie_exact_txt']}/{tt['euc_near_tie_img']+tt['euc_near_tie_txt']} | "
                        f"{b['k_img_all']}/{b['n_rows']} | {b['k_txt_valid']}/{b['n_valid_caption']} | {b['n_conf_pass']} | "
                        f"{b['k_txt_conf']}/{b['n_conf_pass']} | {f(b['W_txt'])} | {f(b['W_img'])} | {g} |")
if not gate_ok:
    raise SystemExit("required gate failed: Euclidean recompute != frozen-bank lookup, or ties run did not reproduce ed0 counts")
L += [f"**Required gate (Euclidean recompute = frozen-bank lookup, image and captioned text, all 24 slot-states): {'PASS' if gate_ok else 'FAIL'}.**", "",
      "| dataset | state | slot | N | captioned | active support | non-finite / zero-norm tokens | ties cos exact / cos <1e-6 / euc exact / euc near | image mismatch k/N | text mismatch k/N (captioned) | conf>.2 accepted | text mismatch among accepted | W_txt | W_img | gate k |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows
# supplementary
S = ["", "## Supplementary (separate denominators; same tool, run before the supervision-78 review)", "",
     "| dataset | state | slot | route B W_txt s43 / s44 | route A W_txt s42 / s43 / s44 (bank after both views' EMA writes; stored indices from the pre-write bank) |", "|---|---|---|---|---|"]
for ds in ("coco", "nus", "flickr"):
    for tag, ep in (("P", P[ds]), ("L", "e059")):
        D = {s: json.load(open(os.path.join(O, f"ed0_{ds}_s{s}_{ep}.json"))) for s in (42, 43, 44)}
        for m in ("1", "2", "3", "4"):
            f = lambda x: "NA" if isinstance(x, str) else f"{x:.4f}"
            S.append(f"| {ds} | {tag} {ep} | {m} | {f(D[43]['route_B'][m]['W_txt'])} / {f(D[44]['route_B'][m]['W_txt'])} | "
                     + " / ".join(f(D[s]['route_A'][m]['W_txt']) for s in (42, 43, 44)) + " |")
open(os.path.join(O, "ED0_PRIMARY_REPORT.md"), "w").write("\n".join(L + S) + "\n")
print("gate", gate_ok)
