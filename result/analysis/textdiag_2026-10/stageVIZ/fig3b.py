"""(2026-12-02 user order item 4) fig3 extended with a second high-mAP baseline. Same queries, same codes, same tie permutation and
the same global-first (GF) projection for the baselines as stageVIZ/out_20261201_gf (make_figs.py run under stageGF/gf_wrap.py).
Baselines = the two best methods by the stored OFFICIAL-test mAP (stageT/out/terminal_compare_*.json, 3-seed means):
  COCO: CroVCA (.8148, already in fig3) + SDC-paper (.8106);  NUS: OH (.8049, already in fig3) + CroVCA (.8009).
Codes: seed-42 E* validation codes (native 30 bits -> pair packing -> GF projection), CURRENT s42 stored final BIOG codes.
The RNG of make_figs.py (seed 20261130) is replayed step by step so the 4 queries and the gallery tie permutation are identical;
gates: replayed queries / codon picks equal the stored record, CURRENT and the first baseline top-10 equal the stored fig3 lists.
Also: mean P@10 (shares >= 1 label, same tie rule) over ALL eligible queries for the three methods. Usage: fig3b.py OUTDIR"""
import json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageVIZ")); sys.path.insert(0, os.path.join(TD, "stageRA"))
import make_figs as M  # noqa: E402
from slot_aware_projection import gf_batch_project_to_valid  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
REC0 = json.load(open(os.path.join(TD, "stageVIZ/out_20261201_gf/figs_record.json")))
B2 = {"coco": [(os.path.join(TD, "stageSR/baseline/out_s42/extract14/crovca_estar.npz"), "CroVCA", .8148),
               (os.path.join(TD, "stageSR/baseline/out_s42/extract14/sdc_paper_estar.npz"), "SDC", .8106)],
      "nus": [(os.path.join(TD, "stageSR/baseline/dna_nf/out_20261129/extract/nus/oh_estar.npz"), "OH", .8049),
              (os.path.join(TD, "stageSR/baseline/dna_nf/out_20261129/extract/nus/crovca_estar.npz"), "CroVCA", .8009)]}
OURS_OFFICIAL = {"coco": .7777, "nus": .8065}


def gf(bits):
    return gf_batch_project_to_valid(M.pack(bits), progress=False)["projected_codes"].astype(np.int8)


def main(out):
    os.makedirs(out, exist_ok=False); rng = np.random.default_rng(M.SEED); rec = {"gates": {}, "datasets": {}}
    for ds in ("coco", "nus"):
        z = np.load(os.path.join(M.CODES, f"CURRENT_{ds}_s42.npz")); AXS = M.axes_for(ds, z); NG = len(z["g_paths"])
        perm_rank = np.empty(NG, int); perm_rank[rng.permutation(NG)] = np.arange(NG)
        if ds == "coco":
            elig = np.flatnonzero(AXS["O"][0].any(1) & AXS["A"][0].any(1) & AXS["L"][0].any(1))
        else:
            elig = np.flatnonzero(AXS["object"][0].any(1) & AXS["scene"][0].any(1))
        Q = rng.choice(elig, 4, replace=False)
        picks = {}
        for s, nm, a in M.SLOTS[ds]:                                  # replay fig2's RNG use (no plotting)
            gc = z["g_slot"][:, s]; key = gc[:, 0] * 16 + gc[:, 1] * 4 + gc[:, 2]
            vals, cnt = np.unique(key, return_counts=True); cand = vals[cnt >= 15]
            pick = rng.choice(cand, min(3, len(cand)), replace=False); picks[nm] = []
            for cv in pick:
                mem = np.flatnonzero(key == cv); rng.choice(mem, min(8, len(mem)), replace=False)
                picks[nm].append("".join("ACGT"[x] for x in (cv // 16, (cv // 4) % 4, cv % 4)))
        R0 = REC0["datasets"][ds]
        g_q = [int(x) for x in Q] == [e["q_index"] for e in R0["top10"]]
        g_p = picks == {k: [c["codon"] for c in v] for k, v in R0["codon_dict"].items()}
        meths = [("CURRENT", z["q_dna"], z["g_dna"], OURS_OFFICIAL[ds])]
        for bp, bn, off in B2[ds]:
            b = np.load(bp)
            assert [M.rel(x) for x in b["g_paths"]] == [M.rel(x) for x in z["g_paths"]] and [M.rel(x) for x in b["q_paths"]] == [M.rel(x) for x in z["q_paths"]]
            meths.append((bn, gf(b["q_bits"]), gf(b["g_bits"]), off))
        g_t = True
        for e in R0["top10"]:
            for nm, qc, gc, _ in meths[:2]:
                top, _ = M.ranked(qc[e["q_index"]], gc, perm_rank, 10); g_t &= [int(x) for x in top] == e[nm]["top"]
        rec["gates"][ds] = {"queries_equal_stored": g_q, "codon_picks_equal_stored": g_p, "top10_current_and_first_baseline_equal_stored": bool(g_t)}
        assert g_q and g_p and g_t, rec["gates"][ds]
        # mean P@10 over all eligible queries (and over all queries with >= 1 label)
        lab = AXS["labels"]; anyq = np.flatnonzero(lab[0].any(1)); R = {"mean_P10": {}, "top10": []}
        for nm, qc, gc, _ in meths:
            for pop, qs in (("eligible", elig), ("all_labelled", anyq)):
                ps = []
                for qi in qs:
                    top, _ = M.ranked(qc[qi], gc, perm_rank, 10); r = [x for x in M.relevant(lab, qi, top) if x is not None]
                    if r:
                        ps.append(np.mean(r))
                R["mean_P10"].setdefault(nm, {})[pop] = {"mean": float(np.mean(ps)), "n": len(ps)}
        nrow = len(Q) * len(meths)
        fig, axs = plt.subplots(nrow, 11, figsize=(11 * 1.45, nrow * 1.75))
        for k, qi in enumerate(Q):
            ent = {"q_index": int(qi)}
            for j, (nm, qc, gc, off) in enumerate(meths):
                top, dist = M.ranked(qc[qi], gc, perm_rank, 10); rv = M.relevant(lab, qi, top)
                p10 = np.mean([x for x in rv if x is not None]) if any(x is not None for x in rv) else float("nan")
                r_i = len(meths) * k + j; a_ = axs[r_i, 0]; a_.imshow(M.img(ds, z["q_paths"][qi])); a_.set_xticks([]); a_.set_yticks([])
                M.border(a_, "#2166ac"); a_.set_ylabel(f"{nm}\nP@10 {p10:.1f}", fontsize=8)
                a_.set_xlabel(", ".join(M.words(lab[0][qi], lab[2])), fontsize=6)
                for c, (g, dd, rr) in enumerate(zip(top, dist, rv)):
                    a2 = axs[r_i, c + 1]; a2.imshow(M.img(ds, z["g_paths"][g])); a2.set_xticks([]); a2.set_yticks([]); M.border(a2, M.COL[rr], 4)
                    a2.set_title(f"d={dd}", fontsize=6); a2.set_xlabel(", ".join(M.words(lab[1][g], lab[2], 2)), fontsize=5)
                ent[nm] = {"top": [int(x) for x in top], "dist": [int(x) for x in dist], "relevant": rv, "P10": float(p10)}
            R["top10"].append(ent)
        mp = "; ".join(f"{nm} {R['mean_P10'][nm]['eligible']['mean']:.3f}" for nm, *_ in meths)
        fig.suptitle("\n".join(__import__("textwrap").wrap(f"{ds.upper()} validation top-10, deployed full-code retrieval: CURRENT s42 final BIOG 15-nt vs the two best baselines by official-test "
                     f"mAP ({', '.join(f'{nm} {off:.4f}' for nm, _, _, off in meths[1:])}; CURRENT {OURS_OFFICIAL[ds]:.4f}),\n"
                     f"seed-42 E* validation codes, 30 bits -> 15 bases -> the SAME global-first projection; nucleotide Hamming d, one fixed tie "
                     f"permutation; green = shares >= 1 label, red = none, grey = not judged. Mean P@10 over all {len(elig)} eligible queries: {mp}".replace("\n", " "), 190)),
                     fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.955))
        names = "_".join(nm for nm, *_ in meths[1:])
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"fig3b_{ds}_top10_vs_{names}.{ext}"), dpi=110)
        plt.close(fig); rec["datasets"][ds] = R; print(ds, rec["gates"][ds], R["mean_P10"], flush=True)
    rec["missing_images"] = sorted(set(M.MISSING))
    json.dump(rec, open(os.path.join(out, "fig3b_record.json"), "x"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
