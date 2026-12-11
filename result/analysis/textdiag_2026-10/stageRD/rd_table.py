"""Markdown tables of out/RD_coco.json and out/RD_nus.json (3 seeds, s42 / s43 / s44 values)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); S = ["s42", "s43", "s44"]


def v(x):
    return x[0] if isinstance(x, list) and len(x) == 3 and isinstance(x[0], (int, float)) else x


def f3(xs, nd=3):
    return " / ".join(f"{x:.{nd}f}" for x in xs)


L = []
for ds in ("coco", "nus"):
    r = json.load(open(os.path.join(H, "out", f"RD_{ds}.json")))
    L.append(f"\n## {ds.upper()}\n\n### Step 1 — same deployment forward, anchors swapped (S = student, T = caption teacher)\n")
    L.append("| reading | split | S | T |\n|---|---|---|---|")
    for k, nm in (("eff_slots", "effective slots per patch exp(H)"), ("support_q>0", "support count (q > 0)"),
                  ("cost_margin_top2", "cost margin 2nd - best"), ("frac_patch_margin_lt_eps", "patches with margin < eps .1"),
                  ("anchor_pair_cos", "mean pairwise cos of the 4 anchors")):
        for sp in ("val", "train"):
            L.append(f"| {nm} | {sp} | {f3([v(r[s]['step1'][sp]['S'][k]) for s in S])} | {f3([v(r[s]['step1'][sp]['T'][k]) for s in S])} |")
    L.append("\n| S vs T agreement | split | value (s42 / s43 / s44) |\n|---|---|---|")
    for sp in ("val", "train"):
        L.append(f"| top-1 slot of a patch | {sp} | {f3([v(r[s]['step1'][sp]['S_vs_T']['top1_patch_agreement']) for s in S])} |")
        L.append(f"| full final 15-nt DNA identical | {sp} | {f3([r[s]['step1'][sp]['S_vs_T']['full_final_dna_identical'] for s in S])} |")
        for k, nm in (("anchor_cross_cos_per_slot", "cos(S anchor, T anchor), slots 1-4"), ("codeword_agree_per_slot", "codeword agreement, slots 0-4"),
                      ("final_codon_agree_per_slot", "final codon agreement, slots 0-4")):
            L.append(f"| {nm} | {sp} | " + " ; ".join("(" + ", ".join(f"{x:.2f}" for x in r[s]['step1'][sp]['S_vs_T'][k]) + ")" for s in S) + " |")
    L.append("\n### Step 2 — per slot (validation)\n")
    keys = [k for k in r["s42"]["step2"]["S"]["slot1"]]
    L.append("| slot | reading | S | T |\n|---|---|---|---|")
    for m in ("slot1", "slot2", "slot3", "slot4"):
        for k in keys:
            sv = [v(r[s]["step2"]["S"][m][k]) for s in S]; tv = [v(r[s]["step2"]["T"][m].get(k)) for s in S]
            L.append(f"| {m} | {k} | {f3(sv)} | {f3(tv) if None not in tv else '—'} |")
    if ds == "coco":
        L.append("\n| patches shared by two slots (q >= .25 in both) | S: share of patches / on primary / other / background | T: same |\n|---|---|---|")
        for k in [k for k in r["s42"]["step2"]["S"] if k.startswith("shared")]:
            fs = lambda c: " ; ".join(f"{r[s]['step2'][c][k]['frac_patches_shared']:.2f} / {r[s]['step2'][c][k]['on_primary']:.2f} / {r[s]['step2'][c][k]['on_other']:.2f} / {r[s]['step2'][c][k]['on_background']:.2f}" for s in S)
            L.append(f"| {k} | {fs('S')} | {fs('T')} |")
        L.append("\n### Step 3 — action visibility groups (validation; human captions: V >= 2 agree, W one, N none)\n")
        L.append("| group | n | action mass S / T | recall of T action top-1 patches by S | action codeword S=T | action codon top-5 share S / T | V pairs S: E1 / prec / lift | V pairs T |\n|---|---|---|---|---|---|---|---|")
        for gname in r["s42"]["step3"]:
            g = [r[s]["step3"][gname] for s in S]
            pr = lambda c: (" ; ".join(f"{x[c + '_pairs']['E1']:.3f} / {x[c + '_pairs']['precision']:.3f} / {x[c + '_pairs']['lift']:.2f}" for x in g) if c + "_pairs" in g[0] else "—")
            L.append(f"| {gname} | {g[0]['n']} | {f3([v(x['S_action_mass_share']) for x in g])} / {f3([v(x['T_action_mass_share']) for x in g])} | "
                     f"{f3([v(x['recall_of_T_action_top1_patches_by_S']) for x in g])} | {f3([x['action_codeword_agree_S_T'] for x in g])} | "
                     f"{f3([x['S_action_codon_top5_share'] for x in g])} / {f3([x['T_action_codon_top5_share'] for x in g])} | {pr('S')} | {pr('T')} |")
    L.append("\n### Step 4 — stage chain per axis (validation queries x opt_train gallery; E1 / precision / lift; s42 ; s43 ; s44)\n")
    L.append("| axis slot | anchors | codeword | raw codon | final codon | full 15-nt AP@R on the axis |\n|---|---|---|---|---|---|")
    for ax in r["s42"]["step4"]:
        for c in "ST":
            cell = lambda st: " ; ".join(f"{r[s]['step4'][ax][c][st]['E1']:.3f}/{r[s]['step4'][ax][c][st]['precision']:.3f}/{r[s]['step4'][ax][c][st]['lift']:.2f}" for s in S)
            L.append(f"| {ax} | {c} | {cell('codeword')} | {cell('raw_codon')} | {cell('final_codon')} | {f3([r[s]['step4'][ax][c]['full15_APR_axis'] for s in S])} |")
print("\n".join(L))
