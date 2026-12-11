"""fig3n (2026-12-03): fig3b-style validation top-10 for CURRENT s42 and the FOUR native-DNA predecessors, COCO and NUS.
Written and fixed BEFORE any native result exists; rows are fixed now and do not depend on results:
  CURRENT s42 (final BIOG 15-nt; label-free but trained with caption text) | DNA24-15 [U0-FD] | PRIMO-15 [U0-FD, diagnostic,
  frozen 80-nt predictor length transfer] | Koike DATE/DAC 2024 [S, train labels] | Koike TCBB 2026 [S, train labels;
  primary code = author HP output -> GF].
Same queries and the same single gallery tie permutation as stageVIZ/make_figs.py (RNG seed 20261130), replayed step by step
exactly as stageVIZ/fig3b.py does; gates: the 4 queries, the fig2 codon picks and CURRENT's top-10 lists equal the stored
record stageVIZ/out_20261201_gf/figs_record.json. Native codes come ONLY from cells that native_score.py accepts (its
classify + check_cell input-link checks), already globally-first projected (no packing, no other projection).
Readings kept apart: the per-row P@10 here is a SINGLE-permutation precision (shares >= 1 label) -- not the tie-aware
mAP@R or s@10 of native_score.py; P(d10 = 0) (= share of queries with >= 10 gallery items at distance 0, col_ties) is
printed per row because a tie group larger than 10 makes the shown top-10 an arbitrary draw from it.
One figure per (dataset, query): 5 rows x (query + top 10). Missing native cells -> refused unless --allow-missing (dry run).

usage: fig3n.py --lane-roots ROOT [ROOT ...] --out OUTDIR [--allow-smoke-cells --allow-missing]   (OUTDIR must not exist)
"""
import argparse
import json
import os
import sys
import textwrap

import numpy as np

ND = os.path.dirname(os.path.abspath(__file__))
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
for _p in (ND, os.path.join(TD, "stageVIZ")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import make_figs as M  # noqa: E402
import native_score as NSC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

NS = NSC.NS
REC0_PATH = os.path.join(TD, "stageVIZ/out_20261201_gf/figs_record.json")
ROWS = [("CURRENT", "CURRENT s42\n(captions in training)"),
        ("bee2018", "DNA24-15\n[U0-FD]"),
        ("bee2021", "PRIMO-15 (diag.)\n[U0-FD, frozen 80-nt pred.]"),
        ("koike2024", "Koike 2024\n[S, train labels]"),
        ("koike2026", "Koike 2026\n[S, train labels; HP->GF]")]
DS_NAME = {"coco": "MSCOCO", "nus": "NUSWIDE"}


def native_codes(lane_roots, allow_smoke):
    """{(method, ds): (qg, gg)} for accepted, link-checked cells of COCO and NUS."""
    lanes, records = NS.read_lanes(lane_roots)
    accepted, refused, missing = NSC.classify(records, lanes)
    out, problems = {}, dict(refused)
    for ds, dataset in DS_NAME.items():
        ctx = NS.Ctx(ds, axes=NS.AX.build_axes("coco") if ds == "coco" else None, emb=NS.EMB if ds == "coco" else None)
        for method, *_ in ROWS[1:]:
            cell = f"{method}:{dataset}"
            if cell not in accepted:
                continue
            data, errs = NSC.check_cell(accepted[cell], ctx, allow_smoke)
            if errs:
                problems[cell] = "; ".join(errs); continue
            d = data["pairs"]["primary"]
            out[(method, ds)] = (d["qg"], d["gg"], data["smoke"])
    return out, problems, missing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane-roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-smoke-cells", action="store_true")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args(argv)
    man_files, man_sha = NS.load_scoring_manifest(NSC.NATIVE_MANIFEST)
    man_start = NS.verify_scoring_manifest("start", man_files)
    if not man_start["ok"]:
        raise SystemExit(f"NATIVE_SCORING_MANIFEST check failed at start: {man_start}")
    os.makedirs(a.out, exist_ok=False)
    codes, problems, missing = native_codes(a.lane_roots, a.allow_smoke_cells)
    REC0 = json.load(open(REC0_PATH))
    rng = np.random.default_rng(M.SEED)
    rec = {"tool": "stageNDB/fig3n.py", "sha256": NS.sha(os.path.abspath(__file__)), "rows": [r for r, _ in ROWS],
           "gates": {}, "datasets": {}, "cell_problems": problems, "missing_cells": missing,
           "dry_run": bool(a.allow_smoke_cells or a.allow_missing or any(v[2] for v in codes.values())),
           "reference_record": {"path": REC0_PATH, "sha256": NS.sha(REC0_PATH)}}
    for ds in ("coco", "nus"):
        z = np.load(os.path.join(M.CODES, f"CURRENT_{ds}_s42.npz")); AXS = M.axes_for(ds, z); NG = len(z["g_paths"])
        perm_rank = np.empty(NG, int); perm_rank[rng.permutation(NG)] = np.arange(NG)
        if ds == "coco":
            elig = np.flatnonzero(AXS["O"][0].any(1) & AXS["A"][0].any(1) & AXS["L"][0].any(1))
        else:
            elig = np.flatnonzero(AXS["object"][0].any(1) & AXS["scene"][0].any(1))
        Q = rng.choice(elig, 4, replace=False)
        picks = {}
        for s, nm, _ in M.SLOTS[ds]:                                   # replay fig2's RNG use (as fig3b.py, no plotting)
            gc = z["g_slot"][:, s]; key = gc[:, 0] * 16 + gc[:, 1] * 4 + gc[:, 2]
            vals, cnt = np.unique(key, return_counts=True); cand = vals[cnt >= 15]
            pick = rng.choice(cand, min(3, len(cand)), replace=False); picks[nm] = []
            for cv in pick:
                mem = np.flatnonzero(key == cv); rng.choice(mem, min(8, len(mem)), replace=False)
                picks[nm].append("".join("ACGT"[x] for x in (cv // 16, (cv // 4) % 4, cv % 4)))
        R0 = REC0["datasets"][ds]
        g_q = [int(x) for x in Q] == [e["q_index"] for e in R0["top10"]]
        g_p = picks == {k: [c["codon"] for c in v] for k, v in R0["codon_dict"].items()}
        g_t = all([int(x) for x in M.ranked(z["q_dna"][e["q_index"]], z["g_dna"], perm_rank, 10)[0]] == e["CURRENT"]["top"]
                  for e in R0["top10"])
        rec["gates"][ds] = {"queries_equal_stored": g_q, "codon_picks_equal_stored": g_p, "current_top10_equal_stored": bool(g_t)}
        assert g_q and g_p and g_t, rec["gates"][ds]
        meths = [("CURRENT", ROWS[0][1], z["q_dna"].astype(np.int8), z["g_dna"].astype(np.int8))]
        absent = []
        for method, label in ROWS[1:]:
            if (method, ds) in codes:
                qg, gg, _ = codes[(method, ds)]; meths.append((method, label, qg, gg))
            else:
                absent.append(method)
        if absent and not a.allow_missing:
            raise SystemExit(f"{ds}: native rows not available {absent}: {[problems.get(f'{m}:{DS_NAME[ds]}', 'missing') for m in absent]}")
        lab = AXS["labels"]; anyq = np.flatnonzero(lab[0].any(1))
        R = {"absent_rows": absent, "mean_P10_single_permutation": {}, "P_d10_eq_0": {}, "top10": []}
        for nm, _, qc, gc in meths:
            R["P_d10_eq_0"][nm] = NS.CT.stats(qc, gc, z["q_labels"], z["g_labels"])["share_q_ge10_at_d0"]
            for pop, qs in (("eligible", elig), ("all_labelled", anyq)):
                ps = []
                for qi in qs:
                    top, _ = M.ranked(qc[qi], gc, perm_rank, 10); r = [x for x in M.relevant(lab, qi, top) if x is not None]
                    if r:
                        ps.append(np.mean(r))
                R["mean_P10_single_permutation"].setdefault(nm, {})[pop] = {"mean": float(np.mean(ps)), "n": len(ps)}
        for k, qi in enumerate(Q):
            ent = {"q_index": int(qi)}
            fig, axs = plt.subplots(len(meths), 11, figsize=(11 * 1.45, len(meths) * 2.05 + 1.0), squeeze=False)
            for j, (nm, label, qc, gc) in enumerate(meths):
                top, dist = M.ranked(qc[qi], gc, perm_rank, 10); rv = M.relevant(lab, qi, top)
                p10 = np.mean([x for x in rv if x is not None]) if any(x is not None for x in rv) else float("nan")
                a_ = axs[j, 0]; a_.imshow(M.img(ds, z["q_paths"][qi])); a_.set_xticks([]); a_.set_yticks([])
                M.border(a_, "#2166ac"); a_.set_ylabel(f"{label}\nP@10 {p10:.1f}", fontsize=6.5)
                a_.set_xlabel(", ".join(M.words(lab[0][qi], lab[2])), fontsize=6)
                for c, (g, dd, rr) in enumerate(zip(top, dist, rv)):
                    a2 = axs[j, c + 1]; a2.imshow(M.img(ds, z["g_paths"][g])); a2.set_xticks([]); a2.set_yticks([])
                    M.border(a2, M.COL[rr], 4); a2.set_title(f"d={dd}", fontsize=6)
                    a2.set_xlabel(", ".join(M.words(lab[1][g], lab[2], 2)), fontsize=5)
                ent[nm] = {"top": [int(x) for x in top], "dist": [int(x) for x in dist], "relevant": rv, "P10": float(p10)}
            R["top10"].append(ent)
            pd0 = "; ".join(f"{nm} {R['P_d10_eq_0'][nm]:.3f}" for nm, *_ in meths)
            mp = "; ".join(f"{nm} {R['mean_P10_single_permutation'][nm]['eligible']['mean']:.3f}" for nm, *_ in meths)
            title = (("DRY RUN ON FIXTURE / SMOKE CODES - NOT A RESULT. " if rec["dry_run"] else "") +
                     f"{ds.upper()} validation query {k + 1}/4, deployed whole 15-nt retrieval, top-10 by nucleotide Hamming d; "
                     f"ties broken by ONE fixed gallery permutation (seed {M.SEED}), same queries as fig3/fig3b. Native rows: "
                     f"seed-42 stage-1 E* validation codes -> the same global-first projection. U0-FD = no labels in the objective; "
                     f"S = supervised with train labels; PRIMO-15 = frozen 80-nt predictor, diagnostic only; CURRENT trained "
                     f"with captions. Green = shares >= 1 label, red = none, grey = not judged. P@10 here is a single-permutation "
                     f"precision, not the tie-aware mAP@R / s@10. P(d10 = 0): {pd0}. Mean single-permutation P@10 over "
                     f"{len(elig)} eligible queries: {mp}." + (f" Absent rows: {absent}." if absent else ""))
            fig.suptitle("\n".join(textwrap.wrap(title, 200)), fontsize=7.5)
            fig.subplots_adjust(left=0.055, right=0.995, bottom=0.03, top=0.875, wspace=0.05, hspace=0.45)
            for ext in ("png", "pdf"):
                fig.savefig(os.path.join(a.out, f"fig3n_{ds}_q{k + 1}.{ext}"), dpi=110)
            plt.close(fig)
        rec["datasets"][ds] = R; print(ds, rec["gates"][ds], R["P_d10_eq_0"], flush=True)
    rec["missing_images"] = sorted(set(M.MISSING))
    man_end = NS.end_manifest_check(man_files, man_sha, None, path=NSC.NATIVE_MANIFEST)
    unlisted = [p for p in NS.loaded_repo_modules() if p not in {e["path"] for e in man_files}]
    rec["scoring_manifest"] = {"path": NSC.NATIVE_MANIFEST, "sha256": man_sha, "start": man_start, "end": man_end,
                               "loaded_not_in_manifest": unlisted}
    json.dump(rec, open(os.path.join(a.out, "fig3n_record.json"), "x"), indent=1, default=str)
    if not man_end["ok"] or unlisted:
        print(f"[fig3n] MANIFEST PROBLEM: end {man_end}, unlisted {unlisted}", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
