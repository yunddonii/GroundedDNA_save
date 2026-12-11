"""(2026-11-25) Table of the approved 112-measurement W gradient diagnosis (out/prod_W_20261125). Reads the 14 JSON outputs only;
written once to out/prod_W_20261125_TABLE.{md,json}. Per checkpoint and parameter group over the 8 fixed batches: relative norm
||g_W|| / ||g_total|| (median, min-max), cos(g_W, g_rest) (median, min-max), fraction of elements reached by g_W, and NA counts with
their reasons. Descriptive; fresh-state reconstruction per batch (non-persistent counters at constructor values), not Adam update shares."""
import json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "out", "prod_W_20261125")
MD = D + "_TABLE.md"; JS = D + "_TABLE.json"
if os.path.exists(MD) or os.path.exists(JS):
    sys.exit("refused: written once")
summ = json.load(open(os.path.join(D, "summary.json"))); assert summ["status"] == "complete"
G = ["visual_adapter", "text_adapter_slot1", "text_adapter_slot2", "text_adapter_slot3", "text_adapter_slot4", "codon_heads", "other", "text_adapter_slot0"]
order = [f"{a}_{d}_{e}" for a in ("CPD", "CURRENT") for d, es in (("coco", ("e004", "e019", "e044")), ("nus", ("e004", "e009")), ("flickr25k", ("e004", "e009"))) for e in es]
J = {"summary_status": summ["status"], "items": {}}
fmt = lambda v: "NA" if v is None else f"{v:.4f}"
L = ["# W gradient diagnosis — 14 checkpoints × 8 fixed opt_train batches (approved production run, 2026-11-25 02:57:42 – 03:04:11 KST)", "",
     "Relative norm = ||∇(λ_W·W)|| / ||∇ total|| per parameter group (can exceed 1 under cancellation; NA when ||∇ total|| = 0). cos = cos(∇λW, ∇rest), "
     "rest = total − λW from the same graph (NA when a vector is 0). Median over the 8 batches [min – max]. W = first view's ot_cost mean. "
     "Fresh model per batch from the checkpoint; non-persistent counters at constructor values (not the full historical training state); "
     "not an Adam update share; no causal claim about λ. CPD vs CURRENT compares two separately trained recipes (descriptive).", "",
     "| checkpoint | W mean | visual adapter rel (cos) | text adapters 1–4 rel (cos), medians | codon heads / other / text slot 0 | NA |", "|---|---|---|---|---|---|"]
for name in order:
    d = json.load(open(os.path.join(D, name + ".json"))); b = [d["batches"][k] for k in sorted(d["batches"], key=int)]
    row = {"W_mean": d["mean_W"], "groups": {}}
    na = {}
    for g in G:
        rel = [x["groups"][g]["rel_norm"] for x in b]; cos = [x["groups"][g]["cos_gW_grest"] for x in b]
        reach = [x["groups"][g]["frac_elements_gW_nonzero"] for x in b]
        for x in b:
            for k, r in x["groups"][g].get("na_reason", {}).items():
                na[f"{g}.{k}: {r}"] = na.get(f"{g}.{k}: {r}", 0) + 1
        num = lambda v: [y for y in v if not isinstance(y, str)]
        rr, cc = num(rel), num(cos)
        row["groups"][g] = {"rel_median": st.median(rr) if rr else None, "rel_min": min(rr) if rr else None, "rel_max": max(rr) if rr else None,
                            "cos_median": st.median(cc) if cc else None, "cos_min": min(cc) if cc else None, "cos_max": max(cc) if cc else None,
                            "reach_min": min(reach), "reach_max": max(reach), "n_rel_NA": len(rel) - len(rr), "n_cos_NA": len(cos) - len(cc)}
    row["na"] = na; J["items"][name] = row
    gg = row["groups"]; va = gg["visual_adapter"]
    ta = " ; ".join(f"{fmt(gg[f'text_adapter_slot{m}']['rel_median'])} ({fmt(gg[f'text_adapter_slot{m}']['cos_median'])})" for m in (1, 2, 3, 4))
    zero = " / ".join(f"reach {gg[g]['reach_max']:.0f}" for g in ("codon_heads", "other", "text_adapter_slot0"))
    L.append(f"| {name} | {d['mean_W']:.4f} | {fmt(va['rel_median'])} [{fmt(va['rel_min'])} – {fmt(va['rel_max'])}] ({fmt(va['cos_median'])} [{fmt(va['cos_min'])} – {fmt(va['cos_max'])}]) | {ta} | {zero} | "
             + "; ".join(f"{k} ×{v}" for k, v in sorted(na.items())) + " |")
L.append("")
json.dump(J, open(JS, "w"), indent=1, allow_nan=False); open(MD, "w").write("\n".join(L) + "\n"); print("\n".join(L))
