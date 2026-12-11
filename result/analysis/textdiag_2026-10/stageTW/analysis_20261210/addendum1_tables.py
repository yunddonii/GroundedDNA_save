"""Addendum 1 appendix tables (supervision TW_followup_supervision_20261210.json, item 9): report-only aggregation of EXISTING JSON outputs.
stdlib only; no model import, no forward, no score_model, no bootstrap. Usage: addendum1_tables.py OUT_MD"""
import json, os, sys

A = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/analysis_20261210"
OLD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/sr/out/score/F3/flickr"
SEEDS, EPS = (42, 43, 44), ("e009", "e059")
OWN = {"object": 1, "condition": 2, "scene": 4}
q2 = json.load(open(os.path.join(A, "out_q2/q2_flickr_rescore.json")))
L = []
w = L.append


def sym(b):
    return "▲" if b["lo"] > 0 else ("▼" if b["hi"] < 0 else "○")


def res(ep, s):
    return q2["results"][f"{ep}_s{s}"]


w("# Addendum 1 appendix tables (report-only aggregation of existing JSON; 2026-12-10)")
w("")
w("Sources: out_q2/q2_flickr_rescore.json, the stored stage-TW Flickr score files (old grouping), out_q1_router/cells/rp_*.json. "
  "No recomputation. ▲ / ▼ / ○ = stored paired-bootstrap interval above / below / containing 0 (uncorrected).")
w("")
w("## A. Flickr (closed-label-group adapter v1) — whole-DNA (A-layer) AP per axis")
w("")
w("| endpoint | axis | n query | BU0 s42/43/44 | BU0TW s42/43/44 | Δ mean | signs |")
w("|---|---|---|---|---|---|---|")
for ep in EPS:
    for ax in OWN:
        b = [res(ep, s)["models"][f"BU0_s{s}"]["A"][ax]["ap"] for s in SEEDS]
        t = [res(ep, s)["models"][f"BU0TW_s{s}"]["A"][ax]["ap"] for s in SEEDS]
        bt = [res(ep, s)[f"bootstrap_vs_BU0_s{s}"][f"BU0TW_s{s}"][f"A/{ax}/ap"] for s in SEEDS]
        n = res(ep, 42)["models"]["BU0_s42"]["A"][ax]["ap_n"]
        w(f"| {ep} | {ax} | {n} | {' / '.join(f'{x:.4f}' for x in b)} | {' / '.join(f'{x:.4f}' for x in t)} | "
          f"{sum(x['diff'] for x in bt) / 3:+.7f} | {''.join(sym(x) for x in bt)} |")
w("")
w("## B. Flickr own-slot exact-codon pair readings: lift (stored scorer pairs) and selectivity S")
w("")
w("Lift = precision / base rate of the axis. Selectivity S as computed by sr_score (slot1: object | scene; slot4: scene | object). "
  "Per seed BU0 → BU0TW.")
w("")
w("| endpoint | reading | s42 | s43 | s44 |")
w("|---|---|---|---|---|")
for ep in EPS:
    for ax, m in OWN.items():
        cells = [f"{res(ep, s)['models'][f'BU0_s{s}']['pairs'][f'slot{m}/{ax}']['lift']:.3f} → "
                 f"{res(ep, s)['models'][f'BU0TW_s{s}']['pairs'][f'slot{m}/{ax}']['lift']:.3f}" for s in SEEDS]
        w(f"| {ep} | lift {ax} (slot{m}) | " + " | ".join(cells) + " |")
    for key in ("slot1/selectivity(object|scene)", "slot4/selectivity(scene|object)"):
        cells = [f"{res(ep, s)['models'][f'BU0_s{s}']['pairs'][key]['S']:+.4f} → "
                 f"{res(ep, s)['models'][f'BU0TW_s{s}']['pairs'][key]['S']:+.4f}" for s in SEEDS]
        w(f"| {ep} | S {key} | " + " | ".join(cells) + " |")
w("")
w("## C. Flickr coverage of the adapter axes (validation queries, BU0 e009 s42; identical across arms, seeds, endpoints by construction)")
w("")
w("| axis | observed queries (of 500) | coverage | queries with no judged gallery item | mean judged-pair exclusion rate |")
w("|---|---|---|---|---|")
cov = res("e009", 42)["models"]["BU0_s42"]["coverage"]
for ax in OWN:
    c = cov[ax]
    w(f"| {ax} | {round(c['coverage'] * 500)} | {c['coverage']:.3f} | {c['queries_without_judged_gallery']} | {c['judged_exclusion_rate_mean']:.3f} |")
w("")
w("## D. Regrouping sensitivity (old merged-scene grouping vs adapter v1), numeric comparison of stored outputs")
w("")
w("| endpoint | seed | object A-AP equal (both arms) | slot1/object B-AP equal (both arms) | scene A-AP differs | scene coverage differs | graded nDCG@100 differs |")
w("|---|---|---|---|---|---|---|")
for ep in EPS:
    for s in SEEDS:
        old = json.load(open(os.path.join(OLD, ep, f"flickr_BU0TW_vs_BU0_s{s}.json")))["models"]
        new = res(ep, s)["models"]
        arms = (f"BU0_s{s}", f"BU0TW_s{s}")
        oa = all(old[a]["A"]["object"] == new[a]["A"]["object"] for a in arms)
        ob = all(old[a]["B"]["slot1/object"] == new[a]["B"]["slot1/object"] for a in arms)
        sa = all(old[a]["A"]["scene"]["ap"] != new[a]["A"]["scene"]["ap"] for a in arms)
        sc = all(old[a]["coverage"]["scene"]["coverage"] != new[a]["coverage"]["scene"]["coverage"] for a in arms)
        gd = all(old[a]["A"]["graded"]["ndcg100"] != new[a]["A"]["graded"]["ndcg100"] for a in arms)
        # "object" A dicts differ only in the provisional flag if any: compare ap values too
        oa_ap = all(old[a]["A"]["object"]["ap"] == new[a]["A"]["object"]["ap"] for a in arms)
        w(f"| {ep} | {s} | {'yes' if oa else ('AP yes (flag differs)' if oa_ap else 'no')} | {'yes' if ob else 'no'} | "
          f"{'yes' if sa else 'no'} | {'yes' if sc else 'no'} | {'yes' if gd else 'no'} |")
w("")
w("## E. COCO router_probe, every local slot (image means; BU0 → BU0TW per seed; Δ signs)")
w("")
w("eff_frac = exp(H(normalised slot weights)) / 196 (entropy-based effective support, not a count of nonzero or object patches). "
  "Mass ratio = Σ_p w_m(p)·cov(p) / mean_p cov(p) on the caption-primary-category / other-object / foreground / largest-object maps "
  "(chance 1; primary map 821 valid rows). Route T = fixed-checkpoint diagnostic forward with captions, not the stochastic training trajectory.")
w("")


def rp(arm, s, ep):
    return json.load(open(os.path.join(A, "out_q1_router/cells", f"rp_{arm}_s{s}_e{ep}.json")))


READS = [("eff_frac_per_slot", None), ("slot_mass_per_slot", None), ("max_ratio_per_slot", None),
         ("mass_ratio_primary", "per_slot"), ("mass_ratio_other", "per_slot"), ("mass_ratio_fg", "per_slot"),
         ("mass_ratio_largest", "per_slot")]
for mode in ("D", "T"):
    for ep in ("044", "059"):
        w(f"### route {mode}, e{ep}")
        w("")
        w("| reading | slot | s42 | s43 | s44 | signs |")
        w("|---|---|---|---|---|---|")
        for key, sub in READS:
            for m in range(4):
                cells, sg = [], ""
                for s in SEEDS:
                    vals = []
                    for arm in ("BU0", "BU0TW"):
                        M = rp(arm, s, ep)["modes"][mode]
                        vals.append(M[key][m] if sub is None else M[key][sub][m]["mean"])
                    cells.append(f"{vals[0]:.3f} → {vals[1]:.3f}")
                    sg += "+" if vals[1] > vals[0] else ("−" if vals[1] < vals[0] else "0")
                w(f"| {key.replace('_per_slot', '')} | {m + 1} | " + " | ".join(cells) + f" | {sg} |")
        w("")
open(sys.argv[1], "x").write("\n".join(L) + "\n")
print("\n".join(L[:60]))
