"""Stage S0 summary: D7 (pointing game), D8 (caption distinctness, S_probe per feature), D9 (headroom), PC5.
Writes s0_summary.json and SUMMARY.md next to this file.
"""
import glob, json, os
import numpy as np

S0 = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(S0)
AXES = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_color_texture"]
SETS = {"flickr25k": ("flickr25k_v4", 0.10, "stage1/a3v2_2000/flickr25k_setting1_td1_flickr_H2_s{}.json"),
        "nuswide": ("nuswide_v4", 0.15, "stage3/a3v2_nuscoco/nuswide_setting1_td3_nus_H2_s{}.json"),
        "mscoco": ("mscoco_v5b", 0.18, "stage3/a3v2_nuscoco/mscoco_setting1_td3_coco_H2_s{}.json")}
FEATS = ["visual_global", "clear_mean", "current_mean"]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def perax(d, key):
    return {ax: (v["R"] if v else None) for ax, v in d[key]["lexical"]["per_axis"].items()}


def main():
    out = {}
    d7 = load(os.path.join(S0, "d7_pointing.json")); d7c = load(os.path.join(S0, "d7c_router_mass.json"))
    wc = load(os.path.join(S0, "d7_posthoc_wrongcat.json")); d8 = load(os.path.join(S0, "d8_caption_distinctness.json"))
    out["D7"] = d7["results"] if d7 else None; out["S1_pass_rule"] = d7["S1_pass_rule"] if d7 else None
    out["D7c"] = d7c; out["D7_posthoc_wrongcat"] = wc; out["D8"] = d8
    # PC5: S0 visual_global probe reproduces the existing d3 JSON
    pc5 = {}
    for ds, (tag, T, b1pat) in SETS.items():
        new = load(os.path.join(S0, "d3", f"{tag}_visual_global.json")); old = load(os.path.join(TD, "d3", f"{tag}.json"))
        if new and old:
            pc5[ds] = all(abs((perax(new, "probe")[ax] or 0) - (perax(old, "probe")[ax] or 0)) < 1e-9 for ax in AXES)
    out["PC5_d3_reproduces_existing"] = pc5
    # D8e + D9
    d9 = {}
    for ds, (tag, T, b1pat) in SETS.items():
        probes = {}
        for f in FEATS:
            d = load(os.path.join(S0, "d3", f"{tag}_{f}.json"))
            if d:
                probes[f] = {"probe_R": perax(d, "probe"), "oracle_R": perax(d, "oracle"), "probe_S": d["probe"]["lexical"]["S"]["value"],
                             "probe_top1": {ax: d["probe_accuracy"][ax]["top1"] for ax in AXES}}
        b1 = [load(os.path.join(TD, b1pat.format(s))) for s in (42, 43, 44)]
        b1 = [x for x in b1 if x]
        b1R = {ax: float(np.mean([x["codon"]["lexical"]["per_axis"][ax]["R"] for x in b1 if x["codon"]["lexical"]["per_axis"][ax]])) for ax in AXES} if b1 else {}
        rows = {}
        for ax in AXES:
            best_f, best = None, None
            for f, p in probes.items():
                v = p["probe_R"].get(ax)
                if v is not None and (best is None or v > best):
                    best_f, best = f, v
            rows[ax] = {"best_probe_R": None if best is None else round(best, 4), "best_feature": best_f,
                        "probe_R_by_feature": {f: (None if p["probe_R"].get(ax) is None else round(p["probe_R"][ax], 4)) for f, p in probes.items()},
                        "oracle_R": None if "visual_global" not in probes else round(probes["visual_global"]["oracle_R"][ax], 4),
                        "B1_deployed_codon_R_mean": None if ax not in b1R else round(b1R[ax], 4),
                        "headroom": None if (best is None or ax not in b1R) else round(best - b1R[ax], 4),
                        "kept_in_claim": None if best is None else bool(best >= T)}
        d9[ds] = {"T": T, "axes": rows, "probe_S_by_feature": {f: round(p["probe_S"], 4) for f, p in probes.items()}}
    out["D9"] = d9
    json.dump(out, open(os.path.join(S0, "s0_summary.json"), "w"), indent=1)
    L = ["# Stage S0 summary (input-side diagnostics, no training)", ""]
    if d7:
        r = d7["results"]; L.append("## D7 MS-COCO pointing game (1,000 held-out images)"); L.append("")
        L.append("| test | feature | hit − chance | mass ratio (chance 1) | AUC (chance .5) |"); L.append("|---|---|---|---|---|")
        for t in ("D7a", "D7b"):
            for f in ("current", "clear", "value", "oracle", "shuffled_current", "shuffled_clear"):
                v = r.get(f"{t}/{f}")
                if v:
                    L.append(f"| {t} | {f} | {v['hit_minus_chance']['mean']:+.3f} {v['hit_minus_chance']['ci95']} | {v['mass_ratio']['mean']:.2f} {v['mass_ratio']['ci95']} | {v['auc']['mean']:.3f} |")
        L.append(""); L.append(f"S1 pass rule: {d7['S1_pass_rule']}"); L.append("")
    if wc:
        L.append("Post-hoc (not pre-registered) same-image wrong-category control: " + "; ".join(
            f"{k} right {wc[k]['ratio_right']['mean']:.2f} vs wrong {wc[k]['ratio_wrong_same_image']['mean']:.2f}" for k in ("current", "clear", "value")))
        L.append("")
    if d7c:
        L.append("## D7c trained B1 router (slot mass ratio on the named object; chance 1)"); L.append("")
        L.append("| seed | routing | primary | secondary | activity | colour | primary − others |"); L.append("|---|---|---|---|---|---|---|")
        for rd, v in d7c["runs"].items():
            s = rd.split("_s")[-1][:2]
            for m in ("caption_routed", "deployed"):
                p = v[m]["per_slot_mean"]; dd = v[m]["slot1_minus_slots2_4"]
                L.append(f"| {s} | {m} | {p[0]:.2f} | {p[1]:.2f} | {p[2]:.2f} | {p[3]:.2f} | {dd['mean']:+.2f} {dd['ci95']} |")
        L.append("")
    if d8:
        L.append("## D8 axis-caption distinctness"); L.append("")
        L.append("| dataset | space | within-image cross-axis cos | cross-image same-axis cos | axis-id acc (chance .25) |"); L.append("|---|---|---|---|---|")
        for ds, v in d8.items():
            for sp in ("raw", "whitened"):
                x = v[sp]; L.append(f"| {ds} | {sp} | {x['within_image_cross_axis_cos']:.3f} | {x['cross_image_same_axis_cos_mean']:.3f} | {x['axis_identification_acc']:.3f} |")
        L.append("")
    L.append("## D8e / D9 probe ceiling per axis and headroom over B1"); L.append("")
    L.append("| dataset (T) | axis | probe R global | probe R clear-mean | probe R current-mean | oracle R | B1 deployed codon R | headroom | kept |"); L.append("|---|---|---|---|---|---|---|---|---|")
    for ds, v in d9.items():
        for ax, x in v["axes"].items():
            pf = x["probe_R_by_feature"]
            L.append(f"| {ds} ({v['T']}) | {ax[2:]} | {pf.get('visual_global')} | {pf.get('clear_mean')} | {pf.get('current_mean')} | {x['oracle_R']} | {x['B1_deployed_codon_R_mean']} | {x['headroom']} | {x['kept_in_claim']} |")
    L.append(""); L.append(f"PC5 (modified d3 reproduces existing probe R with the original feature): {pc5}")
    L.append("Note: Flickr B1 scores use 2,000 rows (500 val + 1,500 eval-DB); the probe uses the 500 validation rows.")
    open(os.path.join(S0, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
