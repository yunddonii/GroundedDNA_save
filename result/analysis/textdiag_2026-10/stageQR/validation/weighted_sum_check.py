"""Smoke check: logged train_loss = sum over logged terms of lambda (args.txt) x unweighted term, for both QR smokes and the BU0
reference (Flickr s42, epochs 0-1); shows which terms enter the total. text_hash_ntxent is logged as train_loss_text_hash_ntxent_add;
dna components (entropy, base_balance) are inside loss_dna and are not added separately."""
import csv, importlib.util, os, re
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
spec = importlib.util.spec_from_file_location("c", os.path.join(TD, "stageQR", "check_qr.py")); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
ALIAS = {"text_hash_ntxent_add": "text_hash_ntxent"}
SKIP = {"entropy", "base_balance", "cb_balance", "cb_uncorr"}
def wsum(run, ep):
    a = c.arg_values(os.path.join(run, "args.txt"))
    r = [x for x in csv.DictReader(open(os.path.join(run, "log.csv"))) if x["epoch"] == str(ep)][0]
    tot, used = 0.0, []
    for k, v in r.items():
        m = re.match(r"^train_loss_(.+)$", k)
        if not m or m.group(1) in SKIP: continue
        t = ALIAS.get(m.group(1), m.group(1))
        if ("lambda_" + t) in a and float(a["lambda_" + t]) > 0:
            tot += float(a["lambda_" + t]) * float(v); used.append(t)
    return float(r["train_loss"]), tot, sorted(used), a["lambda_quant"], a["lambda_dna"]
runs = [("BU0 ref", c.bu0_dir("flickr", 42))] + [(arm, c.run_dirs("flickr", c.G.smoke_tag(arm))[0][0]) for arm in sorted(c.G.ARMS)]
for name, run in runs:
    for ep in (0, 1):
        tl, ws, used, lq, ld = wsum(run, ep)
        print(f"{name} e{ep}: train_loss {tl:.6f} weighted sum {ws:.6f} diff {tl - ws:+.1e} n_terms {len(used)} lambda_quant {lq} lambda_dna {ld}"
              f" quant_in {'quant' in used} dna_in {'dna' in used}")
