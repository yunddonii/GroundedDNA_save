"""Smoke check: logged train_loss = sum over terms of lambda (from args.txt) x logged unweighted term, for the BU0CJ1 smoke and the BU0
reference (Flickr s42, epochs 0-1). text_hash_ntxent is logged as train_loss_text_hash_ntxent_add."""
import csv, importlib.util, os, re
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
spec = importlib.util.spec_from_file_location("c", os.path.join(TD, "stageCJ", "check_cj.py")); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
ALIAS = {"text_hash_ntxent_add": "text_hash_ntxent"}
def wsum(run, ep):
    a = c.arg_values(os.path.join(run, "args.txt"))
    r = [x for x in csv.DictReader(open(os.path.join(run, "log.csv"))) if x["epoch"] == str(ep)][0]
    tot, used = 0.0, []
    for k, v in r.items():
        m = re.match(r"^train_loss_(.+)$", k)
        if not m: continue
        t = ALIAS.get(m.group(1), m.group(1))
        if ("lambda_" + t) in a and float(a["lambda_" + t]) > 0:
            tot += float(a["lambda_" + t]) * float(v); used.append(t)
    return float(r["train_loss"]), tot, sorted(used), a["lambda_codon_joint"]
for name, run in (("BU0CJ1 smoke", c.run_dirs("flickr", c.G.SMOKE)[0][0]), ("BU0 ref", c.bu0_dir("flickr", 42))):
    for ep in (0, 1):
        tl, ws, used, lam = wsum(run, ep)
        print(f"{name} e{ep}: train_loss {tl:.6f} weighted sum {ws:.6f} diff {tl - ws:+.1e} n_terms {len(used)} lambda_codon_joint {lam}")
print("terms:", used)
