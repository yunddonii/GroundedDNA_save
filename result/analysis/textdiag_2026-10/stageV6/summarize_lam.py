"""Addendum LAM summary (2026-10-31, plan v5 stage B): the loss-weight grid cells against each dataset's v6 base finals (COCO N44, NUS / Flickr N9), seed-paired 42-44, deployed
codes, codon level. Rule (pre-registered, = addendum CB): promising iff all four axes own lift mean Δ_rel >= -.05 (all pairs), mean ΔS4 >= 0,
mean Δ val mAP@R >= -.008, mean Δ unique >= -.05; uniform candidate = promising on all three; preferred = largest minimum mean ΔS4 on the
adopted global-first DNA (BIOG). Reported: guard (나), S4 raw / BIOG, R, exclusive-pair own lift, slot cosine, Code-to-Word AP, Agreement.
n = 3, descriptive, no test."""
import csv, json, os
import numpy as np

V = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(V); RA = os.path.join(TD, "stageRA")
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"; SEEDS = (42, 43, 44)
GRID = {"T05W05": (.05, .05), "T05W15": (.05, .15), "T10W05": (.10, .05), "T10W15": (.10, .15)}
BASEPT = {"coco": "T10W05", "nus": "T05W15", "flickr25k": "T05W15"}
DS = {"coco": dict(pre="mscoco_setting1_td1_coco", base="V6c1fK64apG0PS", N=44, B0=.6356, slot2="C_other_object",
                   arms={g: (f"V6c1fK64apG0PSL{g}", "vlam_coco", "lam") for g in GRID if g != BASEPT["coco"]}),
      "nus": dict(pre="nuswide_setting1_td1_nus", base="V6fK64apG0PS", N=9, B0=.7255, slot2="C_condition",
                  arms={g: (f"V6fK64apG0PSL{g}", "vlam_nus", "lam") for g in GRID if g != BASEPT["nus"]}),
      "flickr25k": dict(pre="flickr25k_setting1_td1_flickr", base="V6fK64apG0PS", N=9, B0=.7479, slot2="C_condition",
                        arms={g: (f"V6fK64apG0PSL{g}", "vlam_flickr25k", "lam") for g in GRID if g != BASEPT["flickr25k"]})}
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None


def pick_uniform(cands):
    """Pre-registered LAM rule: the candidate with the largest minimum ΔS4 (BIOG); if that maximum is shared, keep the base points (None)."""
    if not cands:
        return None
    best = max(m for m, _ in cands); top = [g for m, g in cands if m == best]
    return top[0] if len(top) == 1 else None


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
    db = jl(os.path.join(RA, "postbio", "decoding_BIOG", ds, n + ".json"))
    if db:
        o["decB"] = float(np.mean(db["codon"]["own_slot"]))
    dec = jl(os.path.join(sroot, "decoding", n + ".json"))
    if dec:
        o["c2w"] = float(np.mean(dec["codon"]["own_slot"]))
    return o


def main():
    L = ["# Addendum LAM — loss-weight grid on the v6 base of each dataset (seed-paired vs that base; deployed codes, codon level)", "",
         "own Δ% = mean relative change of the axis's own-slot lift (all pairs); S4 BIOG = on the adopted global-first DNA. n = 3, descriptive, no test.", ""]
    out = {}
    for ds, cfg in DS.items():
        AX = ["C_primary_object", cfg["slot2"], "C_action", "C_scene_type"]
        B = {s: read(cfg, ds, cfg["base"], s, os.path.join(RA, f"cwm_D_{ds}"), ds, AX) for s in SEEDS}
        L += [f"## {ds} (anchor recipe − .008 = {cfg['B0'] - .008:.4f})", "",
              "| grid point (text v, wasserstein w) | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ decoding AP (BIOG, axis mean) | Δ Agreement | guard (나) | reading |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, (arm, sdir, pdir) in cfg["arms"].items():
            A = {s: read(cfg, ds, arm, s, os.path.join(V, sdir), pdir, AX) for s in SEEDS}
            def md(k, rel=False):
                v = [((A[s][k] / B[s][k] - 1) if rel else (A[s][k] - B[s][k])) for s in SEEDS if A[s].get(k) is not None and B[s].get(k) is not None]
                return float(np.mean(v)) if len(v) == 3 else None
            own = {a: md(f"own_{a}", True) for a in AX}; xown = {a: md(f"xown_{a}", True) for a in AX}
            d = {k: md(k) for k in ("S4", "S4_BIOG", "mAP", "unique", "cos", "c2w", "agree", "decB")}
            ok = all(v is not None for v in own.values()) and None not in (d["S4"], d["mAP"], d["unique"])
            prom = ok and d["S4_BIOG"] is not None and all(v >= -0.05 for v in own.values()) and d["S4_BIOG"] >= 0 and d["mAP"] >= -0.008 and d["unique"] >= -0.05
            mm = float(np.mean([A[s]["mAP"] for s in SEEDS])) if all(A[s].get("mAP") is not None for s in SEEDS) else None
            na = mm is not None and mm >= cfg["B0"] - 0.008
            f = lambda x, p=3, pct=False: "—" if x is None else (f"{100 * x:+.1f}" if pct else f"{x:+.{p}f}")
            L.append(f"| {lab} {arm} | " + " / ".join(f(own[a], pct=True) for a in AX) + " | " + " / ".join(f(xown[a], pct=True) for a in AX)
                     + f" | {f(d['S4'])} / {f(d['S4_BIOG'])} | {f(d['mAP'], 4)} ({'—' if mm is None else f'{mm:.4f}'}) | {f(d['unique'])} | {f(d['cos'])}"
                     + f" | {f(d['decB'])} | {f(d['agree'])} | {'✓' if na else '✗'} | " + ("PROMISING" if prom else ("incomplete" if not ok else "not promising")) + " |")
            out.setdefault(lab, {})[ds] = {"arm": arm, "own_rel": own, "xown_rel": xown, "d": d, "promising": prom, "mean_mAP": mm, "guard_na": na,
                                           "per_seed": A}
        L.append("")
    cands = []
    for g in GRID:
        ok_all, mins = True, []
        for ds in DS:
            if BASEPT[ds] == g:
                mins.append(0.0); continue
            r = out.get(g, {}).get(ds)
            if not r or not r["promising"]:
                ok_all = False; break
            mins.append(r["d"]["S4_BIOG"])
        if ok_all and any(BASEPT[ds] != g for ds in DS):
            cands.append((min(mins), g))
    L += ["Base grid points: " + ", ".join(f"{ds} {BASEPT[ds]}" for ds in DS) + ".",
          "Screen only: 'promising' mixes RAW own lift, RAW val mAP@R and RAW unique with S4 on the global-first DNA; a surviving grid point is a screen",
          "pass, not a final pass. Survivors alone get the same-output global-first evaluation (retrieval, diversity, decoding, near-codon). No grid extension.",
          "Reading (pre-registered): " + ("uniform lambda set(s): " + ", ".join(f"{g} (min ΔS4 BIOG {m:+.3f})" for m, g in sorted(cands, reverse=True))
          + (f" — preferred {pick_uniform(cands)}" if pick_uniform(cands) else " — the largest minimum ΔS4 is tied: keep each dataset's base weights (pre-registered tie rule)")
          if cands else "NO grid point is the base or promising on all three datasets — keep each dataset's base weights")]
    json.dump(out, open(os.path.join(V, "summary_lam.json"), "w"), indent=1, default=float)
    open(os.path.join(V, "SUMMARY_LAM.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
