"""Addendum CB summary (2026-10-30): four cause-separation arms (S, SN, SG, P) and the existing AA2 (G) against the v6 base finals, MS-COCO N44,
seed-paired (42-44), deployed codes. Primary endpoint (pre-registered): per-axis own lift, codon level, mean relative change vs the base
(kept if >= -.05, raised if > +.05); arm "promising" iff all four axes kept AND mean dS4 >= 0 AND mean d val mAP@R >= -.008 AND mean
d unique >= -.05. Reported: exclusive-pair own lift, other-slot lift, R, S4 before / after the bio projection (current DP and global-first),
slot cosine, slots per patch, Code-to-Word AP, Train-Deploy Agreement, router top-1 / entries. n = 3, descriptive, no test."""
import csv, json, os
import numpy as np

V = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(V); RA = os.path.join(TD, "stageRA"); RO = os.path.join(RA, "out")
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"; SEEDS = (42, 43, 44)
AX = ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]
BASE = "V6c1fK64apG0PS"
# arm: (label, score dir for gstrat/slot/decoding/d7c, postbio subdir, router prefixes)
ARMS = {"V6c1fK64apG0PSLA2": ("S  (patch marginal relaxed)", "vcb_coco", "cb", ("cb",)),
        "V6c1fK64apG0PSLA2NP": ("SN (S + no top-p mask)", "vcb_coco", "cb", ("cb",)),
        "V6c1fK64apG0PSAe15": ("G  (AA2 grounded keys, existing)", "vaa2_coco", "cb", ("aa2",)),
        "V6c1fK64apG0PSAe15LA02": ("SG (AA2 + relaxed marginal)", "vcb_coco", "cb", ("cb",)),
        "V6c1fK64apG0PSKN": ("P  (text_code_kl on the deployed path)", "vcb_coco", "cb", ("cb",))}
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None
nm = lambda arm, s: f"mscoco_setting1_td1_coco_{arm}_N44_s{s}__e044"


def logged(arm, s):
    d = [x for x in os.listdir(R) if x.endswith(f"+mscoco_setting1_td1_coco_{arm}_N44_s{s}{SUF}")]
    assert len(d) == 1, (arm, s, d)
    r = {int(x["epoch"]): x for x in csv.DictReader(open(os.path.join(R, d[0], "log.csv")))}
    f = lambda k: float(r[44][k]) if r[44].get(k) not in ("", None) else None
    return {"mAP": f("eval_mAP_at_R"), "unique": f("eval_unique_code_ratio"), "dead": f("eval_dead_code_ratio_mean"), "agree": f("train_free_plan_agree")}


def gst(path):
    g = jl(path)
    if not g:
        return None
    c = g["codon"]; lx, ex = c["lexical"], c["lexical_axis_exclusive"]
    o = {"S4": lx["S"]["value"], "xS4": ex["S"]["value"]}
    for a in AX:
        o[f"own_{a}"] = lx["per_axis"][a]["lift_own"]; o[f"oth_{a}"] = lx["per_axis"][a]["lift_other_mean"]; o[f"R_{a}"] = lx["per_axis"][a]["R"]
        o[f"xown_{a}"] = ex["per_axis"][a]["lift_own"]
    return o


def read(arm, s, sdir, pdir, rpre):
    n = nm(arm, s); o = dict(logged(arm, s))
    g = gst(os.path.join(V if sdir != "cwm_D_coco" else RA, sdir, "gstrat", n + ".json")); o.update(g or {})
    for m in ("BIO", "BIOG"):
        b = gst(os.path.join(RA, "postbio", m, pdir, n + ".json"))
        if b:
            o[f"S4_{m}"] = b["S4"]
            for a in AX:
                o[f"own_{a}_{m}"] = b[f"own_{a}"]
    sl = jl(os.path.join(V if sdir != "cwm_D_coco" else RA, sdir, "slot", n + ".json"))
    if sl:
        d = list(sl.values())[0]["deployed"]; o["cos"] = d["slot_token_cos_mean"]; o["spp"] = d.get("eff_slots_per_patch")
    dec = jl(os.path.join(V if sdir != "cwm_D_coco" else RA, sdir, "decoding", n + ".json"))
    if dec:
        o["c2w"] = float(np.mean(dec["codon"]["own_slot"]))
    for q in rpre:
        t1 = jl(os.path.join(RO, f"{q}_t1_{arm}_N44_s{s}.json")); gr = jl(os.path.join(RO, f"{q}_gr_{arm}_N44_s{s}.json"))
        if t1:
            Dd = t1["spaces"]["adapted_D"]; o["top1_D"] = float(np.mean([Dd["primary_top1_plan_premask"]["mean"], Dd["other_top1_plan_premask"]["mean"]]))
        if gr:
            Dd = gr["modes"]["D"]; o["entry_p"] = Dd["primary"]["entry"][0]["mean"]; o["entry_o"] = Dd["other"]["entry"][1]["mean"]
    return o


def main():
    B = {s: read(BASE, s, "cwm_D_coco", "coco", ("aa2",)) for s in SEEDS}
    for s in SEEDS:   # the base's postbio files live under postbio/<m>/coco
        pass
    L = ["# Addendum CB — cause separation (MS-COCO N44, seed-paired vs the v6 base finals; deployed codes, codon level)", "",
         "Primary: own lift per axis, mean relative change (kept ≥ −.05). n = 3, descriptive, no test.", ""]
    hdr = ["arm", "own Δ% primary / other / action / scene (all pairs)", "own Δ% (axis-exclusive pairs)", "ΔS4 pre / BIO / BIOG", "Δ val mAP@R",
           "Δ unique", "Δ slot cos / Δ slots per patch", "Δ Code-to-Word AP", "Δ Agreement", "Δ top-1 D / entry p / entry o", "reading"]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    out = {}
    for arm, (lab, sdir, pdir, rpre) in ARMS.items():
        A = {s: read(arm, s, sdir, pdir, rpre) for s in SEEDS}
        def md(k, rel=False):
            v = [((A[s][k] / B[s][k] - 1) if rel else (A[s][k] - B[s][k])) for s in SEEDS if A[s].get(k) is not None and B[s].get(k) is not None]
            return float(np.mean(v)) if len(v) == 3 else None
        own = {a: md(f"own_{a}", True) for a in AX}; xown = {a: md(f"xown_{a}", True) for a in AX}
        d = {k: md(k) for k in ("S4", "S4_BIO", "S4_BIOG", "mAP", "unique", "cos", "spp", "c2w", "agree", "top1_D", "entry_p", "entry_o")}
        ok = all(v is not None for v in own.values()) and None not in (d["S4"], d["mAP"], d["unique"])
        prom = ok and all(v >= -0.05 for v in own.values()) and d["S4"] >= 0 and d["mAP"] >= -0.008 and d["unique"] >= -0.05
        f = lambda x, p=3, pct=False: "—" if x is None else (f"{100 * x:+.1f}" if pct else f"{x:+.{p}f}")
        L.append(f"| {lab} | " + " / ".join(f(own[a], pct=True) for a in AX) + " | " + " / ".join(f(xown[a], pct=True) for a in AX)
                 + f" | {f(d['S4'])} / {f(d['S4_BIO'])} / {f(d['S4_BIOG'])} | {f(d['mAP'], 4)} | {f(d['unique'])} | {f(d['cos'])} / {f(d['spp'], 2)}"
                 + f" | {f(d['c2w'])} | {f(d['agree'])} | {f(d['top1_D'])} / {f(d['entry_p'])} / {f(d['entry_o'])} | "
                 + ("PROMISING" if prom else ("incomplete" if not ok else "not promising")) + " |")
        out[arm] = {"label": lab, "own_rel": own, "xown_rel": xown, "d": d, "promising": prom,
                    "kept": {a: (own[a] is not None and own[a] >= -0.05) for a in AX}, "raised": {a: (own[a] is not None and own[a] > 0.05) for a in AX},
                    "per_seed": {s: A[s] for s in SEEDS}}
    L += ["", "Base per-seed reference: " + "; ".join(f"s{s} mAP {B[s]['mAP']:.4f} S4 {B[s].get('S4', float('nan')):.3f}" for s in SEEDS), ""]
    json.dump({"arms": out, "base": {s: B[s] for s in SEEDS}}, open(os.path.join(V, "summary_cb_coco.json"), "w"), indent=1, default=float)
    open(os.path.join(V, "SUMMARY_CB_COCO.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
