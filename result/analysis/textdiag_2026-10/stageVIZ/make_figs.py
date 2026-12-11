"""(2026-11-30 user order item 4) interpretation figures for CURRENT seed 42, COCO and NUS, from STORED validation codes
(stageSR/out/codes_attempt2_20261125; validation queries vs the opt_train gallery). No model, no forward. Images from the remote copy.
Rules fixed before looking at any figure (RNG seed 20261130):
  queries   COCO: 4 random validation queries whose O, A and L elements are all observed (human labels / >=2 human captions);
            NUS : 4 random queries with >= 1 object label and >= 1 scene label.
  ranking   nucleotide Hamming on the row's code (full 15-nt DNA, or one slot's 3-nt codon); ties broken by ONE fixed random
            permutation of the gallery (the same for every row and query).
  relevance full DNA row: shares >= 1 dataset label; slot rows: the SR axis of that slot (COCO slot1 O / slot3 A / slot4 L;
            NUS slot1 object / slot4 scene); NUS slot2 (condition) has no human label group -> grey (not judged).
  fig1 per-slot retrieval: per query 4 rows x top-6;   fig2 codon dictionary: per slot 3 random codons among those with >= 15
  gallery members, 8 random members each, elements ranked by lift among elements with count >= max(3, 20 % of members);
  fig3 top-10, CURRENT vs best official baseline (COCO CroVCA E*, NUS OH E*; seed 42 validation codes, packbio DNA).
Also: mean P@6 per row over ALL eligible queries (same tie rule), so the 4 shown queries can be compared with the average.
Usage: make_figs.py OUTDIR"""
import json, os, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageSR")); sys.path.insert(0, "/home/yschoi/gdna_textdiag")
import sr_axes as AX, sr_data as D  # noqa: E402
from dna_utils.bio_constraints import batch_project_to_valid  # noqa: E402
SEED = 20261130
REMOTE = {"coco": "/home/yschoi/remote_data_ailab/MSCOCO/images/", "nus": "/home/yschoi/remote_data_ailab/NUSWIDE/images/"}
CODES = os.path.join(TD, "stageSR/out/codes_attempt2_20261125")
BASEL = {"coco": (os.path.join(TD, "stageSR/baseline/out_s42/extract14/crovca_estar.npz"), "CroVCA"),
         "nus": (os.path.join(TD, "stageSR/baseline/dna_nf/out_20261129/extract/nus/oh_estar.npz"), "OH")}
SLOTS = {"coco": [(1, "slot1 primary object", "O"), (3, "slot3 action", "A"), (4, "slot4 scene/place", "L")],
         "nus": [(1, "slot1 primary object", "object"), (2, "slot2 condition", None), (4, "slot4 scene", "scene")]}


def rel(p):
    return str(p).split("/images/", 1)[1]


MISSING = []


def img(ds, p, size=150):
    try:
        im = Image.open(REMOTE[ds] + rel(p)).convert("RGB")
    except Exception:
        MISSING.append(rel(p))
        a = np.full((size, size, 3), 255, np.uint8); a[::8] = 120
        return a
    w, h = im.size; s = min(w, h); im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size))
    return np.asarray(im)


def pack(bits01):
    p = np.asarray(bits01).astype(np.int8).reshape(len(bits01), 15, 2); return (2 * p[..., 0] + p[..., 1]).astype(np.int8)


def axes_for(ds, z):
    q, g = [rel(p) for p in z["q_paths"]], [rel(p) for p in z["g_paths"]]
    lab = np.concatenate([z["q_labels"], z["g_labels"]]).astype(bool); nq = len(q)
    out = {}
    if ds == "coco":
        names = D.coco_category_names_alphabetical()
        out["O"] = (lab, names)
        A, L, av, lv = AX.caption_axes(["images/" + x for x in q + g], k=2)
        out["A"] = (AX._to_matrix(A, av), av); out["L"] = (AX._to_matrix(L, lv), lv)
        out["labels"] = (lab, names)
    else:
        cols = D.NUS_COLUMNS
        for gname in ("object", "scene"):
            idx = [cols.index(m) for m in D.GROUPS["nus"][gname]]; out[gname] = (lab[:, idx], D.GROUPS["nus"][gname])
        out["labels"] = (lab, cols)
    return {k: (M[:nq], M[nq:], v) for k, (M, v) in out.items()}


def words(row, vocab, k=3):
    return [vocab[i] for i in np.flatnonzero(row)][:k]


def ranked(qc, gc, perm_rank, top):
    d = (gc != qc[None, :]).sum(1)
    o = np.lexsort((perm_rank, d))
    return o[:top], d[o[:top]]


def relevant(ax, qi, gis):
    if ax is None:
        return [None] * len(gis)
    Mq, Mg, _ = ax
    if not Mq[qi].any():
        return [None] * len(gis)
    return [bool((Mq[qi] & Mg[g]).any()) if Mg[g].any() else None for g in gis]


def border(ax_, color, lw=5):
    for s in ax_.spines.values():
        s.set_visible(True); s.set_color(color); s.set_linewidth(lw)


COL = {True: "#1a9850", False: "#d73027", None: "#999999"}


def main(out):
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(SEED); rec = {"seed": SEED, "datasets": {}}
    for ds in ("coco", "nus"):
        z = np.load(os.path.join(CODES, f"CURRENT_{ds}_s42.npz"))
        assert (z["g_slot"].reshape(len(z["g_slot"]), 15) == z["g_dna"]).all(), "slot != dna split"
        AXS = axes_for(ds, z); NG = len(z["g_paths"]); perm_rank = np.empty(NG, int); perm_rank[rng.permutation(NG)] = np.arange(NG)
        if ds == "coco":
            elig = np.flatnonzero(AXS["O"][0].any(1) & AXS["A"][0].any(1) & AXS["L"][0].any(1))
        else:
            elig = np.flatnonzero(AXS["object"][0].any(1) & AXS["scene"][0].any(1))
        Q = rng.choice(elig, 4, replace=False)
        rows = [("full 15-nt DNA", None, "labels")] + [(nm, s, a) for s, nm, a in SLOTS[ds]]
        R = {"eligible_queries": int(len(elig)), "queries": [], "mean_P6_all_eligible": {}}
        # mean P@6 over all eligible queries
        for nm, s, a in rows:
            if a is None:
                continue
            ps = []
            for qi in elig:
                qc = z["q_dna"][qi] if s is None else z["q_slot"][qi, s]; gc = z["g_dna"] if s is None else z["g_slot"][:, s]
                top, _ = ranked(qc, gc, perm_rank, 6); r = [x for x in relevant(AXS[a], qi, top) if x is not None]
                if r:
                    ps.append(np.mean(r))
            base = AXS[a]; Mq, Mg, _ = base
            chance = float(np.mean([np.mean([(Mq[qi] & Mg[g]).any() for g in np.flatnonzero(Mg.any(1))]) for qi in elig[:200]]))
            R["mean_P6_all_eligible"][nm] = {"axis": a, "mean_P6": float(np.mean(ps)), "n": len(ps), "chance_first200q": chance}
        # fig1
        for k, qi in enumerate(Q):
            fig, axs = plt.subplots(len(rows), 7, figsize=(7 * 1.9, len(rows) * 2.5), gridspec_kw={"hspace": 0.55})
            qrec = {"q_index": int(qi), "q_path": rel(z["q_paths"][qi]), "rows": {}}
            for r_i, (nm, s, a) in enumerate(rows):
                qc = z["q_dna"][qi] if s is None else z["q_slot"][qi, s]; gc = z["g_dna"] if s is None else z["g_slot"][:, s]
                top, dist = ranked(qc, gc, perm_rank, 6); rv = relevant(AXS[a] if a else None, qi, top)
                vocab_ax = AXS[a] if a else AXS["labels"]
                axq = axs[r_i, 0]; axq.imshow(img(ds, z["q_paths"][qi])); axq.set_xticks([]); axq.set_yticks([]); border(axq, "#2166ac")
                axq.set_title(f"query / {nm}", fontsize=8)
                axq.set_xlabel(", ".join(words(vocab_ax[0][qi], vocab_ax[2])) or "-", fontsize=7)
                for c, (g, dd, rr) in enumerate(zip(top, dist, rv)):
                    a_ = axs[r_i, c + 1]; a_.imshow(img(ds, z["g_paths"][g])); a_.set_xticks([]); a_.set_yticks([]); border(a_, COL[rr])
                    a_.set_title(f"d={dd}", fontsize=7); a_.set_xlabel(", ".join(words(vocab_ax[1][g], vocab_ax[2])) or "-", fontsize=7)
                qrec["rows"][nm] = {"top": [int(x) for x in top], "dist": [int(x) for x in dist], "relevant": rv}
            fig.suptitle(f"{ds.upper()} CURRENT s42, validation query {k+1} vs opt_train gallery. Row 1 = deployed full 15-nt retrieval; "
                         f"rows 2-4 = DIAGNOSTIC retrieval by one slot's 3-nt codon only.\nRanking: nucleotide Hamming d, ties by one fixed "
                         f"random gallery permutation. Border: green = shares the row's human-label element, red = not, grey = not judged.",
                         fontsize=8.5)
            fig.subplots_adjust(top=0.88, bottom=0.04, left=0.02, right=0.99, wspace=0.08)
            for ext in ("png", "pdf"):
                fig.savefig(os.path.join(out, f"fig1_{ds}_slot_retrieval_q{k+1}.{ext}"), dpi=110)
            plt.close(fig)
            R["queries"].append(qrec)
        # fig2 codon dictionary
        R["codon_dict"] = {}
        for s, nm, a in SLOTS[ds]:
            gc = z["g_slot"][:, s]; key = gc[:, 0] * 16 + gc[:, 1] * 4 + gc[:, 2]
            vals, cnt = np.unique(key, return_counts=True); cand = vals[cnt >= 15]
            pick = rng.choice(cand, min(3, len(cand)), replace=False)
            Mq, Mg, vocab = AXS[a] if a else AXS["labels"]; baser = Mg.mean(0)
            fig, axs = plt.subplots(len(pick), 8, figsize=(8 * 1.7, len(pick) * 2.45), gridspec_kw={"hspace": 0.6}); R["codon_dict"][nm] = []
            for r_i, cv in enumerate(pick):
                mem = np.flatnonzero(key == cv); cnts = Mg[mem].sum(0); thr = max(3, 0.2 * len(mem))
                el = [(vocab[j], int(cnts[j]), cnts[j] / len(mem) / max(baser[j], 1e-9)) for j in np.flatnonzero(cnts >= thr)]
                el.sort(key=lambda t: -t[2]); el = el[:3]
                show = rng.choice(mem, min(8, len(mem)), replace=False)
                codon = "".join("ACGT"[x] for x in (cv // 16, (cv // 4) % 4, cv % 4))
                for c in range(8):
                    a_ = axs[r_i, c]; a_.set_xticks([]); a_.set_yticks([])
                    if c < len(show):
                        a_.imshow(img(ds, z["g_paths"][show[c]])); a_.set_xlabel(", ".join(words(Mg[show[c]], vocab)) or "-", fontsize=6)
                axs[r_i, 0].set_ylabel(f"codon {codon}\n(n={len(mem)})", fontsize=8)
                bb = axs[r_i, 0].get_position()
                fig.text(0.02, 0.0, "", fontsize=1)
                axs[r_i, 3].set_title("elements (count / codon size, lift vs gallery rate): " +
                                      ("   ".join(f"{w} {n}/{len(mem)} (x{l:.1f})" for w, n, l in el) or "none reaches the threshold"),
                                      fontsize=8)
                R["codon_dict"][nm].append({"codon": codon, "n": int(len(mem)), "elements": [(w, n, float(l)) for w, n, l in el],
                                            "shown": [int(x) for x in show]})
            fig.suptitle(f"{ds.upper()} CURRENT s42, codon dictionary of {nm}: 3 random codons with >= 15 members in the opt_train gallery "
                         f"(TRAINING images), 8 random members each.\nElements = human labels of axis {a or '(none; all labels shown, not judged)'}; "
                         f"listed if count >= max(3, 20 % of members), ranked by lift.", fontsize=8.5)
            fig.subplots_adjust(top=0.86, bottom=0.04, left=0.05, right=0.99, wspace=0.06)
            for ext in ("png", "pdf"):
                fig.savefig(os.path.join(out, f"fig2_{ds}_codon_dict_{nm.split()[0]}.{ext}"), dpi=110)
            plt.close(fig)
        # fig3 top-10 vs baseline
        bp, bname = BASEL[ds]; b = np.load(bp)
        assert [rel(x) for x in b["g_paths"]] == [rel(x) for x in z["g_paths"]] and [rel(x) for x in b["q_paths"]] == [rel(x) for x in z["q_paths"]]
        bq = batch_project_to_valid(pack(b["q_bits"]), progress=False)["projected_codes"].astype(np.int8)
        bg = batch_project_to_valid(pack(b["g_bits"]), progress=False)["projected_codes"].astype(np.int8)
        fig, axs = plt.subplots(8, 11, figsize=(11 * 1.45, 8 * 1.75)); R["top10"] = []
        for k, qi in enumerate(Q):
            ent = {"q_index": int(qi)}
            for j, (nm, qc, gc) in enumerate((("CURRENT", z["q_dna"][qi], z["g_dna"]), (bname, bq[qi], bg))):
                top, dist = ranked(qc, gc, perm_rank, 10); rv = relevant(AXS["labels"], qi, top)
                r_i = 2 * k + j; a_ = axs[r_i, 0]; a_.imshow(img(ds, z["q_paths"][qi])); a_.set_xticks([]); a_.set_yticks([])
                border(a_, "#2166ac"); a_.set_ylabel(nm, fontsize=8)
                a_.set_xlabel(", ".join(words(AXS["labels"][0][qi], AXS["labels"][2])), fontsize=6)
                for c, (g, dd, rr) in enumerate(zip(top, dist, rv)):
                    a2 = axs[r_i, c + 1]; a2.imshow(img(ds, z["g_paths"][g])); a2.set_xticks([]); a2.set_yticks([]); border(a2, COL[rr], 4)
                    a2.set_title(f"d={dd}", fontsize=6); a2.set_xlabel(", ".join(words(AXS["labels"][1][g], AXS["labels"][2], 2)), fontsize=5)
                ent[nm] = {"top": [int(x) for x in top], "dist": [int(x) for x in dist], "relevant": rv,
                           "P10": float(np.mean([x for x in rv if x is not None])) if any(x is not None for x in rv) else None}
            R["top10"].append(ent)
        fig.suptitle(f"{ds.upper()} validation top-10 (deployed full-code retrieval): CURRENT s42 final BIOG 15-nt vs {bname} E* s42 "
                     f"(native 30 bits -> 15 bases -> DP projection to the same DNA constraints); nucleotide Hamming d, same tie permutation;"
                     f" green = shares >= 1 label", fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"fig3_{ds}_top10_vs_{bname}.{ext}"), dpi=110)
        plt.close(fig)
        rec["datasets"][ds] = R; print(ds, "done", flush=True)
    rec["missing_images"] = sorted(set(MISSING))
    rec["meta"] = {"model": "CURRENT seed 42 (COCO e044 / NUS e009), stored SR attempt-2 validation codes", "codes": "final BIOG 15-nt (global-first projection)",
                   "distance": "nucleotide Hamming", "ties": f"one fixed random gallery permutation (seed {SEED})",
                   "population": "validation queries vs opt_train gallery (COCO 1000/9000, NUS 1050/9450)", "baseline": "seed-42 E* validation codes, packbio"}
    json.dump(rec, open(os.path.join(out, "figs_record.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
