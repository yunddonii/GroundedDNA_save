"""stageED0 table (fixed before any full-run output): per dataset x endpoint x local slot, route B (fixed bank) conf-weighted text
mismatch W_txt per seed and mean, pooled k/N counts, image-side W_img, route A W_txt mean; triage per PREREGISTRATION_ED0 section 5."""
import glob, json, os, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
P = {"coco": "e044", "nus": "e009", "flickr": "e009"}
rows, allW, pW = [], [], []
for ds in ("coco", "nus", "flickr"):
    for tag, ep in (("P", P[ds]), ("L", "e059")):
        D = {s: json.load(open(os.path.join(HERE, f"out/ed0_{ds}_s{s}_{ep}.json"))) for s in (42, 43, 44)}
        for m in ("1", "2", "3", "4"):
            B = {s: D[s]["route_B"][m] for s in D}
            A = {s: D[s]["route_A"][m] for s in D}
            def num(x): return None if isinstance(x, str) else x
            wt = [num(B[s]["W_txt"]) for s in D]; wi = [num(B[s]["W_img"]) for s in D]; wa = [num(A[s]["W_txt"]) for s in D]
            mean = lambda v: (sum(v) / len(v)) if all(x is not None for x in v) else None
            kt = sum(B[s]["k_txt_conf"] for s in D); nc = sum(B[s]["n_conf_pass"] for s in D)
            kv = sum(B[s]["k_txt_valid"] for s in D); nv = sum(B[s]["n_valid_caption"] for s in D)
            ki = sum(B[s]["k_img_all"] for s in D); ni = sum(B[s]["n_rows"] for s in D)
            chk = sum(B[s]["k_euc_recompute_img_differs"] + B[s]["k_euc_recompute_txt_differs_valid"] + B[s]["n_conf_pass_without_caption"] for s in D)
            rows.append(dict(ds=ds, ep=f"{tag} {ep}", slot=int(m), W_txt=wt, W_txt_mean=mean(wt), k_txt_conf=f"{kt}/{nc}",
                             k_txt_valid=f"{kv}/{nv}", W_img_mean=mean(wi), k_img=f"{ki}/{ni}", W_txt_A_mean=mean(wa), checks=chk))
            allW += [x for x in wt if x is not None]
            if tag == "P":
                pW += [x for x in wt if x is not None]
nas = sum(1 for r in rows for x in r["W_txt"] if x is None)
if allW and max(allW) <= 0.05 and nas == 0:
    tri = "all W_txt <= .05: mismatch not active in practice; no change recommended"
elif pW and max(pW) >= 0.20:
    tri = "some W_txt >= .20 at a P checkpoint: a Euclidean text_code_kl training arm is a candidate (user decides)"
else:
    tri = "between the marks (max W_txt %.4f, max at P %.4f, NA %d): report; the user decides" % (max(allW), max(pW), nas)
f = lambda x: "NA" if x is None else f"{x:.4f}"
L = ["# ED0: text_code_kl cosine mode vs the quantizer's Euclidean codeword (CURRENT-BU0; route B = fixed bank; opt-train 8 x 64 per checkpoint)",
     "", "W_txt = sum(conf x [cos-mode(text) != text VQ codeword]) / sum(conf), conf thresholded as in the loss; per seed s42/s43/s44. "
     "k/N pooled over 3 seeds (unit: image-slot observation). checks = Euclidean recompute differences + conf-pass rows without caption "
     "(expected 0). Triage only (PREREGISTRATION_ED0 sec. 5); not a significance test; P and L are not independent replications.", "",
     f"**Triage: {tri}.**", "",
     "| dataset | endpoint | slot | W_txt s42 / s43 / s44 | mean | text mismatch, conf-pass k/N | text mismatch, captioned k/N | W_img mean | image mismatch k/N | route A W_txt mean | checks |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['ds']} | {r['ep']} | {r['slot']} | {' / '.join(f(x) for x in r['W_txt'])} | {f(r['W_txt_mean'])} | {r['k_txt_conf']} | "
             f"{r['k_txt_valid']} | {f(r['W_img_mean'])} | {r['k_img']} | {f(r['W_txt_A_mean'])} | {r['checks']} |")
json.dump({"rows": rows, "triage": tri}, open(os.path.join(HERE, "out/TABLE_ED0.json"), "w"), indent=1)
open(os.path.join(HERE, "out/TABLE_ED0.md"), "w").write("\n".join(L) + "\n")
print(tri)
