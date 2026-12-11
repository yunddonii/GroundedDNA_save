"""stageQD/table_qd.py -- one table from the 9 qdgrad.py outputs (means over 8 batches). Descriptive only."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CK = [("coco", 4), ("coco", 44), ("coco", 59), ("nus", 4), ("nus", 9), ("nus", 59), ("flickr", 4), ("flickr", 9), ("flickr", 59)]
f = lambda x, n=3: (f"{x:.{n}f}" if isinstance(x, float) else str(x))
g = lambda x: (f"{x:.2e}" if isinstance(x, float) else str(x))
L = ["# QD: per-term gradients of quant / dna on CURRENT-BU0 seed 42 (means over 8 fixed opt-train batches; descriptive)", "",
     "Weights: quant = lambda_quant .05 x MSE(u, onehot); ent = lambda_dna .05 x entropy; bal = lambda_dna .05 x eta .3 x base balance.",
     "rel = ||g_term|| / ||g_total||; logit = d/dlogit of the codon-head softmax (all 15 positions).", "",
     "## A. values and the state of u", "",
     "| ckpt | quant | ent | bal | dna | total | mean max p | mean entropy (nats; max 1.386) | share max p < .5 |", "|---|---|---|---|---|---|---|---|---|"]
rows = {}
for ds, e in CK:
    p = os.path.join(HERE, "out", f"qd_{ds}_s42_e{e:03d}.json")
    d = json.load(open(p)); rows[(ds, e)] = d
    m = d["mean"]; v, u = m["values"], m["u_summary"]
    L.append(f"| {ds} e{e:03d} | {g(v['quant'])} | {g(v['ent'])} | {g(v['bal'])} | {g(v['dna'])} | {f(v['total'])} | {f(u['mean_max_prob'])} | {f(u['mean_entropy_nats'])} | {f(u['share_max_prob_lt_.5'])} |")
L += ["", "## B. logit space (the codon-head output, all positions)", "",
      "| ckpt | rel quant | rel ent | rel bal | rel cj | cos(quant, ent) | cos(quant, bal) | cos(ent, bal) | cos(quant, dna) | cos(dna, cj) | cos(quant+dna, rest) |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for k, d in rows.items():
    s = d["mean"]["logit_space"]["all"]; r, c = s["rel_to_total"], s["cos"]
    L.append(f"| {k[0]} e{k[1]:03d} | {f(r['quant'])} | {f(r['ent'])} | {f(r['bal'])} | {f(r['cj'])} | {f(c['quant|ent'])} | {f(c['quant|bal'])} | {f(c['ent|bal'])} | {f(c['quant|dna'])} | {f(c['dna|cj'])} | {f(c['qd|rest'])} |")
for grp in ("all", "codon_heads", "visual_adapter"):
    L += ["", f"## C. parameter space, group {grp}", "",
          "| ckpt | rel quant | rel ent | rel bal | rel quant+dna | cos(quant, ent) | cos(quant, dna) | cos(quant+dna, rest) |", "|---|---|---|---|---|---|---|---|"]
    for k, d in rows.items():
        s = d["mean"]["param"][grp]; r, c = s["rel_to_total"], s["cos"]
        L.append(f"| {k[0]} e{k[1]:03d} | {f(r['quant'])} | {f(r['ent'])} | {f(r['bal'])} | {f(r['qd'])} | {f(c['quant|ent'])} | {f(c['quant|dna'])} | {f(c['qd|rest'])} |")
L += ["", "## D. where each term still pushes: mean |d term / d logit| by the position's max probability (share of positions in brackets)", "",
      "| ckpt | bin | share | quant | ent | bal | cos(quant, ent) |", "|---|---|---|---|---|---|---|"]
for k, d in rows.items():
    for b, x in d["mean"]["logit_by_maxprob"].items():
        L.append(f"| {k[0]} e{k[1]:03d} | {b} | {f(x['share'])} | {g(x['mean_abs_dlogit_quant'])} | {g(x['mean_abs_dlogit_ent'])} | {g(x['mean_abs_dlogit_bal'])} | {f(x['cos_dlogit_quant_ent'])} |")
gates = {f"{k[0]} e{k[1]:03d}": d["gate_vs_wdiag"]["pass"] for k, d in rows.items()}
L += ["", f"gate vs wdiag (batch 0, bitwise): {gates}", ""]
out = os.path.join(HERE, "out", "TABLE_QD.md")
if os.path.lexists(out):
    sys.exit(f"refusing to overwrite {out}")
open(out, "x").write("\n".join(L) + "\n")
print("\n".join(L))
