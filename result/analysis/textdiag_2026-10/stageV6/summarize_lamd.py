"""Addendum LAMD summary (2026-10-31): per-dataset loss-weight selection. Candidates per dataset = the v6 base, the three LAM grid points (seen before this
rule was written — disclosed) and the four LAMD single changes (CBH / CBL / THH / TMH). Eligible = the LAM screen unchanged (all four axes own-lift mean
Δ_rel >= -.05; mean ΔS4 on the global-first DNA >= 0; mean Δ val mAP@R (log) >= -.008; mean Δ unique >= -.05). Selection (pre-registered): among
eligible ∪ {base}, the highest mean val mAP@R on the global-first DNA (postbio BIOG around offline_mideval, final checkpoint, every candidate scored the
same way); tie set = that candidate and every eligible candidate within .003 of it; within it the largest mean ΔS4 (BIOG; base = 0). Implementation
detail for an exact ΔS4 tie (stated here before any result; added to the pre-registration): the base wins, else the first label in table order.
Any required input of the base or any candidate that is missing, NaN or Inf leaves the dataset INCOMPLETE (no choice). Seed-paired 42-44; n = 3, no test."""
import json, os, sys
import numpy as np

V = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V)
import summarize_lam as SL          # noqa: E402  (same read() / DS config as addendum LAM)

RA = SL.RA; SEEDS = SL.SEEDS
LAMD = ("CBH", "CBL", "THH", "TMH")
TIE = 0.003


def finite_inputs(rows, keys):
    """True iff every required raw input of every seed is present and finite (None, NaN or Inf -> False)."""
    try:
        return all(r.get(k) is not None and np.isfinite(float(r[k])) for r in rows for k in keys)
    except (TypeError, ValueError):
        return False


def biog_map(cfg, ds, arm, s, base):
    n = f"{cfg['pre']}_{arm}_N{cfg['N']}_s{s}__e{cfg['N']:03d}"
    p = (os.path.join(RA, "postbio", "mideval", f"{ds}_base_s{s}_BIOG.json") if base else
         os.path.join(RA, "postbio", "mideval_lamd" if arm.endswith(LAMD) else "mideval_lam", n + "_BIOG.json"))
    d = SL.jl(p)
    return None if d is None else float(d["eval_mAP_at_R"])


def select(rows):
    """rows: list of (label, eligible, mean BIOG mAP, ΔS4 BIOG) with the base first as ("base", True, m, 0.0). Returns the chosen label."""
    pool = [r for r in rows if r[1] and r[2] is not None]
    best = max(pool, key=lambda r: r[2])
    ties = [r for r in pool if r[2] >= best[2] - TIE]
    top = max(r[3] for r in ties)
    win = [r for r in ties if r[3] == top]
    return "base" if any(r[0] == "base" for r in win) else win[0][0]


def main(out_dir=V):
    f = lambda x, p=3, pct=False: "—" if x is None else (f"{100 * x:+.1f}" if pct else f"{x:+.{p}f}")
    L = ["# Addendum LAMD — per-dataset loss-weight selection (v6 base + one weight change; seed-paired; final checkpoints)", "",
         "own Δ% = mean relative change of the axis's own-slot lift; ΔS4 / decoding on the adopted global-first DNA; 'val mAP@R BIOG' = offline_mideval",
         "through the global-first projection (the selection input); 'Δ val mAP@R log' = the trainer's RAW mid-eval (screen input). n = 3, no test.", ""]
    out = {}
    for ds, cfg in SL.DS.items():
        AX = ["C_primary_object", cfg["slot2"], "C_action", "C_scene_type"]
        B = {s: SL.read(cfg, ds, cfg["base"], s, os.path.join(RA, f"cwm_D_{ds}"), ds, AX) for s in SEEDS}
        bm = [biog_map(cfg, ds, cfg["base"], s, True) for s in SEEDS]
        bmean = float(np.mean(bm)) if None not in bm else None
        REQ = [f"own_{a}" for a in AX] + ["S4_BIOG", "mAP", "unique"]
        valid = finite_inputs([B[s] for s in SEEDS], REQ) and finite_inputs([{"m": x} for x in bm], ["m"])
        cands = [(lab, arm, sd, pd) for lab, (arm, sd, pd) in cfg["arms"].items()]
        pre = "V6c1fK64apG0PS" if ds == "coco" else "V6fK64apG0PS"
        cands += [(lab, f"{pre}L{lab}", f"vlamd_{ds}", "lamd") for lab in LAMD]
        L += [f"## {ds} (base val mAP@R BIOG {'—' if bmean is None else f'{bmean:.4f}'})", "",
              "| candidate | own Δ% primary / slot 2 / action / scene | ΔS4 BIOG | Δ val mAP@R log | val mAP@R BIOG (Δ) | Δ unique | Δ decoding AP BIOG | Δ slot cos | eligible |",
              "|---|---|---|---|---|---|---|---|---|"]
        rows = [("base", True, bmean, 0.0)]; res = {}
        for lab, arm, sd, pd in cands:
            A = {s: SL.read(cfg, ds, arm, s, os.path.join(V, sd), pd, AX) for s in SEEDS}
            def md(k, rel=False):
                v = [((A[s][k] / B[s][k] - 1) if rel else (A[s][k] - B[s][k])) for s in SEEDS if A[s].get(k) is not None and B[s].get(k) is not None]
                return float(np.mean(v)) if len(v) == 3 else None
            own = {a: md(f"own_{a}", True) for a in AX}
            d = {k: md(k) for k in ("S4_BIOG", "mAP", "unique", "cos", "decB")}
            am = [biog_map(cfg, ds, arm, s, False) for s in SEEDS]; amean = float(np.mean(am)) if None not in am else None
            valid = valid and finite_inputs([A[s] for s in SEEDS], REQ) and finite_inputs([{"m": x} for x in am], ["m"])
            ok = all(v is not None for v in own.values()) and None not in (d["S4_BIOG"], d["mAP"], d["unique"], amean)
            elig = ok and all(v >= -0.05 for v in own.values()) and d["S4_BIOG"] >= 0 and d["mAP"] >= -0.008 and d["unique"] >= -0.05
            rows.append((lab, elig, amean, d["S4_BIOG"]))
            res[lab] = {"arm": arm, "own_rel": own, "d": d, "biog_map": am, "biog_map_mean": amean, "eligible": elig, "complete": ok}
            dm = None if (amean is None or bmean is None) else amean - bmean
            L.append(f"| {lab} | " + " / ".join(f(own[a], pct=True) for a in AX) + f" | {f(d['S4_BIOG'])} | {f(d['mAP'], 4)} | "
                     + ("—" if amean is None else f"{amean:.4f} ({f(dm, 4)})") + f" | {f(d['unique'])} | {f(d['decB'])} | {f(d['cos'])} | "
                     + ("✓" if elig else ("incomplete" if not ok else "✗")) + " |")
        complete = valid and bmean is not None and all(r["complete"] for r in res.values())   # any missing / NaN / Inf input -> no choice for the dataset
        choice = select(rows) if complete else None
        L += ["", f"Selection ({ds}): " + (("INCOMPLETE — not decided" + ("" if valid else " (a required input is missing or non-finite)")) if choice is None else
              ("keep the base weights" if choice == "base" else f"{choice} ({res[choice]['arm']})")), ""]
        out[ds] = {"base_biog_map": bm, "candidates": res, "choice": choice, "inputs_finite": valid}
    L += ["LAM points were seen before this rule was written (disclosed). A second stage combining single changes is not automatic.",
          "Official-test floor (best 30-bit baseline + .01) is checked only on the official test of a final setting; validation gains are not converted."]
    json.dump(out, open(os.path.join(out_dir, "summary_lamd.json"), "w"), indent=1, default=float)
    open(os.path.join(out_dir, "SUMMARY_LAMD.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
