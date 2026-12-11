"""(2026-12-03 user order: fig3-style visual for the retrained baselines) fig3c = fig3b with the baseline rows replaced by the NDB
seed-42 E* codes: binary rerun (B2) and 15x4 quaternary (Q4) of the same two methods fig3b showed (COCO CroVCA + SDC-paper, NUS OH + CroVCA),
both through the same single global-first projection (NDB GF files, /home/yschoi/gdna_ndb_runs/full/lane*/codes). Same queries / codon picks / tie
permutation (RNG replay); gates: queries, codon picks and CURRENT top-10 equal the stored fig3 record; NDB paths and labels equal CURRENT order.
(fig3b docstring follows) (2026-12-02 user order item 4) fig3 extended with a second high-mAP baseline. Same queries, same codes, same tie permutation and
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
import glob  # noqa: E402
NDB = "/home/yschoi/gdna_ndb_runs/full"
def ndb(tag):
    f = glob.glob(f"{NDB}/lane*/codes/{tag}_s42_gf.npz"); assert len(f) == 1, (tag, f); return f[0]
B2 = {"coco": [(ndb("crovca_mscoco"), "CroVCA-B2", None), (ndb("crovca_q4_mscoco"), "CroVCA-Q4", None),
               (ndb("sdc_paper_mscoco"), "SDC-B2", None), (ndb("sdc_paper_q4_mscoco"), "SDC-Q4", None)],
      "nus": [(ndb("oh_nuswide"), "OH-B2", None), (ndb("oh_q4_nuswide"), "OH-Q4", None),
              (ndb("crovca_nuswide"), "CroVCA-B2", None), (ndb("crovca_q4_nuswide"), "CroVCA-Q4", None)]}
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
            rl = lambda x: str(x)[str(x).index("images/"):]               # NDB stores "images/..." relative paths
            assert [rl(x) for x in b["g_paths"]] == [rl(x) for x in z["g_paths"]] and [rl(x) for x in b["q_paths"]] == [rl(x) for x in z["q_paths"]]
            assert (b["q_labels"] == z["q_labels"]).all() and (b["g_labels"] == z["g_labels"]).all()
            for k in ("q_dna", "g_dna"):
                assert b[k].ndim == 2 and b[k].shape[1] == 15 and np.issubdtype(b[k].dtype, np.integer) and b[k].min() >= 0 and b[k].max() <= 3, (bp, k)
            meths.append((bn, b["q_dna"].astype(np.int8), b["g_dna"].astype(np.int8), off))
        g_t = True
        for e in R0["top10"]:
            for nm, qc, gc, _ in meths[:1]:                              # fig3c: CURRENT only (baseline codes are new)
                top, _ = M.ranked(qc[e["q_index"]], gc, perm_rank, 10); g_t &= [int(x) for x in top] == e[nm]["top"]
        rec["gates"][ds] = {"queries_equal_stored": g_q, "codon_picks_equal_stored": g_p, "top10_current_equal_stored": bool(g_t), "ndb_files": {nm: bp for bp, nm, _ in B2[ds]}}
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
        pd10 = {}
        for nm, qc, gc, _ in meths:                                             # share of ALL queries whose 10th neighbour is at d = 0
            D = (qc[:, None, :] != gc[None, :, :]).sum(-1); pd10[nm] = float((np.sort(D, 1)[:, 9] == 0).mean())
        R["P_d10_eq_0_all_queries"] = pd10
        pdt = "; ".join(f"{nm} {v:.2f}" for nm, v in pd10.items())
        fig.suptitle("\n".join(__import__("textwrap").wrap(f"{ds.upper()} validation top-10 (whole 15-nt code; CURRENT trained with captions, baselines without): CURRENT s42 final BIOG vs a baseline retrained (NDB, seed 42, substitute caches): "
                     f"B2 = binary rerun (30 bits packed), Q4 = trained as 15 x 4 bases; E* by RAW validation mAP; one global-first projection; "
                     f"nucleotide Hamming d, one fixed tie "
                     f"permutation (individual cases; P@10 here is one permutation, not the tie-aware mAP); green = shares >= 1 label, red = none, grey = not judged. Mean P@10 over all {len(elig)} eligible queries: {mp}. P(d10 = 0) over all queries: {pdt}".replace("\n", " "), 190)),
                     fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.955))
        names = "_".join(nm for nm, *_ in meths[1:])
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"fig3c_{ds}_top10_vs_{names}.{ext}"), dpi=110)
        plt.close(fig); rec["datasets"][ds] = R; print(ds, rec["gates"][ds], R["mean_P10"], flush=True)
    rec["missing_images"] = sorted(set(M.MISSING))
    json.dump(rec, open(os.path.join(out, "fig3c_record.json"), "x"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
