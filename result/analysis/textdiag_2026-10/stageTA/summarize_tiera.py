"""Tier A stage 1 summary (PREREGISTRATION_TIERA.md). Reads out/tiera_s{42,43,44}.json; refuses unless every seed's positive controls
passed and the held-out image-id order is identical across seeds. Per seed and stratum (frequent / mid / rare / zero / all), each with
all pairs and pairs without 'person': counts (pairs, unavailable R_AND = 0, available), mean over available pairs of AND AP / P@10 / P@50
for the pair query, A-only, B-only, the better single object per pair (max over A-only / B-only), chance (all tied) and the CLIP
reference; mean top-50 composition; bootstrap (1,000 resamples over pairs, seed 0) 95 % interval of mean pair AP and of
mean (pair AP - better single AP). Seeds: mean / SD. Not a test. Writes out/SUMMARY_TIERA.md + .json once."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); SEEDS = (42, 43, 44)
STRATA = ("frequent", "mid", "rare", "zero", "all")


def load():
    R = {}
    for s in SEEDS:
        d = json.load(open(os.path.join(OUT, f"tiera_s{s}.json")))
        assert d["seed"] == s and d["positive_controls_ok"] is True and isinstance(d["pairs"], list), f"seed {s}: controls not passed"
        R[s] = d
    assert len({R[s]["val_ids_sha"] for s in SEEDS}) == 1, "held-out image ids differ across seeds"
    assert len({tuple(R[s]["names"]) for s in SEEDS}) == 1
    return R


def boot(x, rng, n=1000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def block(rows, rng):
    av = [r for r in rows if r["eligible"]]
    out = {"pairs": len(rows), "unavailable": len(rows) - len(av), "available": len(av)}
    if not av:
        return out
    f = lambda key, m: [((r[key]["ap"]) if m == "ap" else r[key]["p"][m] if m in r[key]["p"] else r[key]["p"][str(m)]) for r in av]
    for key in ("pair", "a_only", "b_only", "chance", "clip"):
        out[key] = {"ap": float(np.mean(f(key, "ap"))), "p10": float(np.mean(f(key, "10"))), "p50": float(np.mean(f(key, "50")))}
    best = [max(r["a_only"]["ap"], r["b_only"]["ap"]) for r in av]
    out["best_single_ap"] = float(np.mean(best))
    pair_ap = [r["pair"]["ap"] for r in av]
    out["pair_minus_best_single_ap"] = float(np.mean(np.subtract(pair_ap, best)))
    out["pair_ap_ci"] = boot(pair_ap, rng); out["pair_minus_best_single_ci"] = boot(np.subtract(pair_ap, best), rng)
    out["frac_pairs_pair_ap_gt_best_single"] = float(np.mean(np.subtract(pair_ap, best) > 0))
    out["top50"] = {k: float(np.mean([r["top50"][k] for r in av])) for k in ("both", "A_only", "B_only", "neither")}
    out["oracle_p50"] = float(np.mean([r["pair"]["oracle_p"]["50"] if "50" in r["pair"]["oracle_p"] else r["pair"]["oracle_p"][50] for r in av]))
    return out


def main():
    mp, jp = os.path.join(OUT, "SUMMARY_TIERA.md"), os.path.join(OUT, "SUMMARY_TIERA.json")
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    R = load(); rng = np.random.default_rng(0); J = {}
    for s in SEEDS:
        rows = R[s]["pairs"]; J[s] = {}
        for st in STRATA:
            sel = [r for r in rows if st == "all" or r["stratum"] == st]
            J[s][st] = {"all": block(sel, rng), "no_person": block([r for r in sel if not r["person"]], rng)}
    L = ["# Tier A stage 1 — CURRENT COCO object-pair retrieval (PREREGISTRATION_TIERA.md; validation rows, not a test)", "",
         "DB = 1,000 held-out training rows, final BIOG codons at object slots 1-2; queries = every unordered pair of the 80 categories "
         "(no selection); relevance = both labels present (AND). Means over available pairs (R_AND > 0). Positive controls PC1-PC4 passed "
         "for every seed; held-out image ids identical across seeds.", ""]
    for sub in ("all", "no_person"):
        L += [f"## Pairs: {sub.replace('_', ' ')}", "",
              "| stratum | seed | pairs / unavail. / avail. | pair AP | pair P@10 | pair P@50 | A-only AP | B-only AP | better single AP | pair − better single [95 % CI] | chance AP | CLIP AP | CLIP P@10 | top-50 both / A / B / none | oracle P@50 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for st in STRATA:
            for s in SEEDS:
                b = J[s][st][sub]
                if not b.get("available"):
                    L.append(f"| {st} | {s} | {b['pairs']} / {b['unavailable']} / 0 | unavailable |" + " |" * 13); continue
                t = b["top50"]
                L.append(f"| {st} | {s} | {b['pairs']} / {b['unavailable']} / {b['available']} | {b['pair']['ap']:.3f} | {b['pair']['p10']:.3f} | {b['pair']['p50']:.3f} | "
                         f"{b['a_only']['ap']:.3f} | {b['b_only']['ap']:.3f} | {b['best_single_ap']:.3f} | {b['pair_minus_best_single_ap']:+.3f} "
                         f"[{b['pair_minus_best_single_ci'][0]:+.3f}, {b['pair_minus_best_single_ci'][1]:+.3f}] | {b['chance']['ap']:.3f} | {b['clip']['ap']:.3f} | "
                         f"{b['clip']['p10']:.3f} | {t['both']:.1f} / {t['A_only']:.1f} / {t['B_only']:.1f} / {t['neither']:.1f} | {b['oracle_p50']:.3f} |")
            vals = [J[s][st][sub] for s in SEEDS if J[s][st][sub].get("available")]
            if len(vals) == 3:
                ms = lambda g: f"{np.mean([g(v) for v in vals]):.3f} ± {np.std([g(v) for v in vals], ddof=1):.3f}"
                L.append(f"| {st} | mean ± SD | | {ms(lambda v: v['pair']['ap'])} | {ms(lambda v: v['pair']['p10'])} | {ms(lambda v: v['pair']['p50'])} | | | "
                         f"{ms(lambda v: v['best_single_ap'])} | {ms(lambda v: v['pair_minus_best_single_ap'])} | {ms(lambda v: v['chance']['ap'])} | "
                         f"{ms(lambda v: v['clip']['ap'])} | | | |")
        L.append("")
    L += ["Readings are descriptive. 'pair − better single' > 0 means the two-object query ranks the AND images above what the better single-object "
          "query alone does (the co-occurrence shortcut is separated by this control). Scope: unordered object-set retrieval only; no claim about "
          "same element -> same codon, scene / action / role binding or general compositionality."]
    json.dump({"seeds": {str(s): J[s] for s in SEEDS}}, open(jp, "w"), indent=1); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
