"""Addendum COMP summary: held-out composition (primary x scene) on the global-first DNA, ON (v6 base) vs matched OFF, per dataset, with the
pre-registered support rule and reading. Observational (validation reused many times); caption absence is not image / pre-training absence."""
import json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(RA, "comp"); SEEDS = (42, 43, 44)
L = ["# Addendum COMP — held-out composition (primary x scene) on the global-first DNA", "",
     "U = held-out images all of whose (primary, scene) element pairs never co-occur in the model's training captions (trainer rows = decoder fit rows,",
     "checked); S = all pairs seen >= 5 times. Recovery = a true element in the top-5 of that slot's codon-only ranking. Observational; no test.", ""]
out = {}
rng = np.random.default_rng(1234)
for ds in ("coco", "nus", "flickr25k"):
    on = {s: json.load(open(os.path.join(C, f"{ds}_base_s{s}.json"))) for s in SEEDS}; off = {s: json.load(open(os.path.join(C, f"{ds}_off_s{s}.json"))) for s in SEEDS}
    scope = on[42]["scope"]; recs0 = on[42]["records"]; cnt = {k: sum(r["cls"] == k for r in recs0) for k in ("U", "S", "mixed", "none")}
    res = {"scope": scope, "counts": cnt, "seeds": {}}
    em_all = {"p": [], "s": []}; jd = []
    for s in SEEDS:
        R, Ro = on[s]["records"], off[s]["records"]
        U = [i for i, r in enumerate(R) if r["cls"] == "U"]; S = [i for i, r in enumerate(R) if r["cls"] == "S"]
        jr = lambda X, idx: float(np.mean([X[i]["r_p"] * X[i]["r_s"] for i in idx])) if idx else None
        d = np.array([R[i]["r_p"] * R[i]["r_s"] - Ro[i]["r_p"] * Ro[i]["r_s"] for i in U], dtype=float)
        bs = [rng.choice(d, len(d)).mean() for _ in range(1000)] if len(d) else []
        em = {}
        for ax, key, hk in (("p", "P", "hit_p"), ("s", "S", "hit_s")):
            by = {}
            for i in U + S:
                for e, h in zip(R[i][key], R[i][hk]):
                    by.setdefault(e, {"U": [], "S": []})["U" if R[i]["cls"] == "U" else "S"].append(h)
            q = [np.mean(v["U"]) - np.mean(v["S"]) for v in by.values() if len(v["U"]) >= 3 and len(v["S"]) >= 3]
            em[ax] = {"n_elements": len(q), "U_minus_S": float(np.mean(q)) if q else None}
        res["seeds"][s] = {"joint_U_on": jr(R, U), "joint_U_off": jr(Ro, U), "joint_S_on": jr(R, S), "joint_S_off": jr(Ro, S),
                           "on_minus_off_U": float(d.mean()) if len(d) else None,
                           "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))] if bs else None, "element_matched": em}
        jd.append(res["seeds"][s]["on_minus_off_U"])
        for ax in ("p", "s"):
            em_all[ax].append(em[ax]["U_minus_S"])
    support = cnt["U"] >= 30 and all(res["seeds"][s]["element_matched"][ax]["n_elements"] >= 10 for s in SEEDS for ax in ("p", "s"))
    if not support:
        reading = "INCONCLUSIVE (support below the pre-registered minimum)"
    else:
        ok_em = all(np.mean(em_all[ax]) >= -.05 for ax in ("p", "s")); ok_j = all(x is not None and x > 0 for x in jd)
        reading = "SUPPORTED" if ok_em and ok_j else "not supported"
    res["reading"] = reading; out[ds] = res
    L += [f"## {ds}", "", f"scope: {scope}; held-out classes U {cnt['U']} / S {cnt['S']} / mixed {cnt['mixed']} / no element {cnt['none']}", "",
          "| seed | joint recovery U: ON / OFF | ON − OFF on U [95 % CI] | joint recovery S: ON / OFF | element-matched U − S: primary (n) / scene (n) |", "|---|---|---|---|---|"]
    for s in SEEDS:
        x = res["seeds"][s]; em = x["element_matched"]; f = lambda v: "—" if v is None else f"{v:.3f}"
        dm = "—" if x["on_minus_off_U"] is None else "%+.3f" % x["on_minus_off_U"]; ci = "[%+.3f, %+.3f]" % tuple(x["ci95"]) if x["ci95"] else ""
        ep = "—" if em["p"]["U_minus_S"] is None else "%+.3f" % em["p"]["U_minus_S"]; es = "—" if em["s"]["U_minus_S"] is None else "%+.3f" % em["s"]["U_minus_S"]
        L.append(f"| {s} | {f(x['joint_U_on'])} / {f(x['joint_U_off'])} | {dm} {ci} | {f(x['joint_S_on'])} / {f(x['joint_S_off'])} | "
                 f"{ep} ({em['p']['n_elements']}) / {es} ({em['s']['n_elements']}) |")
    L += ["", f"Pre-registered reading: {reading}", ""]
json.dump(out, open(os.path.join(RA, "summary_comp.json"), "w"), indent=1, default=str)
open(os.path.join(RA, "SUMMARY_COMP.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
