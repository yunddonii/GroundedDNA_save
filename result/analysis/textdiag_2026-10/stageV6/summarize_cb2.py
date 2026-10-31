"""Addendum CB2 summary (2026-10-30): SG, P and SGP against each dataset's v6 base finals (COCO N44, NUS / Flickr N9), seed-paired 42-44, deployed
codes, codon level. Rule (pre-registered, = addendum CB): promising iff all four axes own lift mean Δ_rel >= -.05 (all pairs), mean ΔS4 >= 0,
mean Δ val mAP@R >= -.008, mean Δ unique >= -.05; uniform candidate = promising on all three; preferred = largest minimum mean ΔS4 on the
adopted global-first DNA (BIOG). Reported: guard (나), S4 raw / BIOG, R, exclusive-pair own lift, slot cosine, Code-to-Word AP, Agreement.
n = 3, descriptive, no test."""
import csv, json, os
import numpy as np

V = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(V); RA = os.path.join(TD, "stageRA")
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"; SEEDS = (42, 43, 44)
DS = {"coco": dict(pre="mscoco_setting1_td1_coco", base="V6c1fK64apG0PS", N=44, B0=.6356, slot2="C_other_object",
                   arms={"SG": ("V6c1fK64apG0PSAe15LA02", "vcb_coco", "cb"), "P": ("V6c1fK64apG0PSKN", "vcb_coco", "cb"),
                         "SGP": ("V6c1fK64apG0PSAe15LA02KN", "vcb2_coco", "cb2")}),
      "nus": dict(pre="nuswide_setting1_td1_nus", base="V6fK64apG0PS", N=9, B0=.7255, slot2="C_condition",
                  arms={"SG": ("V6fK64apG0PSAe15LA02", "vcb2_nus", "cb2"), "P": ("V6fK64apG0PSKN", "vcb2_nus", "cb2"),
                        "SGP": ("V6fK64apG0PSAe15LA02KN", "vcb2_nus", "cb2")}),
      "flickr25k": dict(pre="flickr25k_setting1_td1_flickr", base="V6fK64apG0PS", N=9, B0=.7479, slot2="C_condition",
                        arms={"SG": ("V6fK64apG0PSAe15LA02", "vcb2_flickr25k", "cb2"), "P": ("V6fK64apG0PSKN", "vcb2_flickr25k", "cb2"),
                              "SGP": ("V6fK64apG0PSAe15LA02KN", "vcb2_flickr25k", "cb2")})}
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None


def logged(pre, arm, N, s):
    d = [x for x in os.listdir(R) if x.endswith(f"+{pre}_{arm}_N{N}_s{s}{SUF}")]
    assert len(d) == 1, (arm, s, d)
    r = {int(x["epoch"]): x for x in csv.DictReader(open(os.path.join(R, d[0], "log.csv")))}
    f = lambda k: float(r[N][k]) if r[N].get(k) not in ("", None) else None
    return {"mAP": f("eval_mAP_at_R"), "unique": f("eval_unique_code_ratio"), "agree": f("train_free_plan_agree")}


def gst(path, AX):
    g = jl(path)
    if not g:
        return {}
    c = g["codon"]; lx, ex = c["lexical"], c["lexical_axis_exclusive"]; o = {"S4": lx["S"]["value"]}
    for a in AX:
        o[f"own_{a}"] = lx["per_axis"][a]["lift_own"]; o[f"R_{a}"] = lx["per_axis"][a]["R"]; o[f"xown_{a}"] = ex["per_axis"][a]["lift_own"]
    return o


def read(cfg, ds, arm, s, sroot, pdir, AX):
    n = f"{cfg['pre']}_{arm}_N{cfg['N']}_s{s}__e{cfg['N']:03d}"; o = logged(cfg["pre"], arm, cfg["N"], s)
    o.update(gst(os.path.join(sroot, "gstrat", n + ".json"), AX))
    b = gst(os.path.join(RA, "postbio", "BIOG", pdir, n + ".json"), AX)
    if b:
        o["S4_BIOG"] = b["S4"]
    sl = jl(os.path.join(sroot, "slot", n + ".json"))
    if sl:
        o["cos"] = list(sl.values())[0]["deployed"]["slot_token_cos_mean"]
    dec = jl(os.path.join(sroot, "decoding", n + ".json"))
    if dec:
        o["c2w"] = float(np.mean(dec["codon"]["own_slot"]))
    return o


def main():
    L = ["# Addendum CB2 — SG / P / SGP on all three datasets (seed-paired vs each v6 base; deployed codes, codon level)", "",
         "own Δ% = mean relative change of the axis's own-slot lift (all pairs); S4 BIOG = on the adopted global-first DNA. n = 3, descriptive, no test.", ""]
    out = {}
    for ds, cfg in DS.items():
        AX = ["C_primary_object", cfg["slot2"], "C_action", "C_scene_type"]
        B = {s: read(cfg, ds, cfg["base"], s, os.path.join(RA, f"cwm_D_{ds}"), ds, AX) for s in SEEDS}
        L += [f"## {ds} (anchor recipe − .008 = {cfg['B0'] - .008:.4f})", "",
              "| arm | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ Code-to-Word AP | Δ Agreement | guard (나) | reading |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, (arm, sdir, pdir) in cfg["arms"].items():
            A = {s: read(cfg, ds, arm, s, os.path.join(V, sdir), pdir, AX) for s in SEEDS}
            def md(k, rel=False):
                v = [((A[s][k] / B[s][k] - 1) if rel else (A[s][k] - B[s][k])) for s in SEEDS if A[s].get(k) is not None and B[s].get(k) is not None]
                return float(np.mean(v)) if len(v) == 3 else None
            own = {a: md(f"own_{a}", True) for a in AX}; xown = {a: md(f"xown_{a}", True) for a in AX}
            d = {k: md(k) for k in ("S4", "S4_BIOG", "mAP", "unique", "cos", "c2w", "agree")}
            ok = all(v is not None for v in own.values()) and None not in (d["S4"], d["mAP"], d["unique"])
            prom = ok and all(v >= -0.05 for v in own.values()) and d["S4"] >= 0 and d["mAP"] >= -0.008 and d["unique"] >= -0.05
            mm = float(np.mean([A[s]["mAP"] for s in SEEDS])) if all(A[s].get("mAP") is not None for s in SEEDS) else None
            na = mm is not None and mm >= cfg["B0"] - 0.008
            f = lambda x, p=3, pct=False: "—" if x is None else (f"{100 * x:+.1f}" if pct else f"{x:+.{p}f}")
            L.append(f"| {lab} {arm} | " + " / ".join(f(own[a], pct=True) for a in AX) + " | " + " / ".join(f(xown[a], pct=True) for a in AX)
                     + f" | {f(d['S4'])} / {f(d['S4_BIOG'])} | {f(d['mAP'], 4)} ({'—' if mm is None else f'{mm:.4f}'}) | {f(d['unique'])} | {f(d['cos'])}"
                     + f" | {f(d['c2w'])} | {f(d['agree'])} | {'✓' if na else '✗'} | " + ("PROMISING" if prom else ("incomplete" if not ok else "not promising")) + " |")
            out.setdefault(lab, {})[ds] = {"arm": arm, "own_rel": own, "xown_rel": xown, "d": d, "promising": prom, "mean_mAP": mm, "guard_na": na,
                                           "per_seed": A}
        L.append("")
    cands = []
    for lab, r in out.items():
        if len(r) == 3 and all(r[ds]["promising"] for ds in DS):
            cands.append((min(r[ds]["d"]["S4_BIOG"] for ds in DS), lab))
    L += ["Reading (pre-registered): " + ("uniform candidate(s): " + ", ".join(f"{l} (min ΔS4 BIOG {m:+.3f})" for m, l in sorted(cands, reverse=True))
          + f" — preferred {max(cands)[1]}" if cands else "NO arm is promising on all three datasets")]
    json.dump(out, open(os.path.join(V, "summary_cb2.json"), "w"), indent=1, default=float)
    open(os.path.join(V, "SUMMARY_CB2.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
