"""fig3cmp (2026-12-03, user order): descriptive VALIDATION side-by-side comparison of CURRENT P vs CPD+RO L top-10, from STORED
codes only (no training, no model forward, no checkpoint, no official-test file). Pre-specification: out_20261203_cmp20/PRENOTE_CMP20.md
(sha256 pinned below; the script refuses to run if it differs).
  models  CURRENT P  = stageSR/out/codes_attempt2_20261125/CURRENT_{ds}_s42.npz (fig3ro's CURRENT; COCO e044 / NUS e009)  [drawn]
          CPD+RO L   = stageRO/score/out/codes/{ds}/e059/CPDXBRO_{ds}_s42.npz (fig3ro's CPD+RO)                           [drawn]
          CURRENT L / CPD L / CPD+RO P = CURB e059 / CPDXB e059 / CPDXBRO (COCO e044, NUS e009)                            [numbers only]
  ranking whole 15-nt GF DNA, nucleotide Hamming, ties by fig3ro's fixed gallery permutation (make_figs RNG 20261130 replayed); top-10
  measures (eligible queries; COCO O, A, L observed / NUS >= 1 object and >= 1 scene label): COCO s@10 (cs_score.s_at_k, k 10),
          label P@10 (fig3ro mean_p10), label Jaccard@10, d1, n_d0@10; NUS the same without s@10
  stats   paired X - CURRENT P, cs_score.boot_diff with default_rng(20261203).integers(0, n, (2000, n)), fresh per comparison
  sample  20 eligible queries per dataset, one default_rng(20261203): COCO draw first, then NUS; 4 PNGs x 5 queries per dataset
Controls (prenote section 6) must pass before anything is rendered: else CMP20_RECORD.FAILED.json, exit 3.
Usage: fig3cmp.py            (outputs into out_20261203_cmp20/, refuses to overwrite)
       fig3cmp.py --layout-test DIR   (synthetic images and values only, no real data read; layout check of render_page)"""
import hashlib, importlib.util, json, os, subprocess, sys, textwrap

FORBIDDEN = ("/setting1/test.txt", "/setting1/database.txt", "test_coco_refit_pds_q10.json", "quarantine_unread", "/stageROT/official/")
FORBIDDEN_EXT = (".pth", ".pt", ".ckpt", ".safetensors", ".bin")
OPENED = []


def _guard(event, args):
    if event != "open" or not args or not isinstance(args[0], (str, bytes)):
        return
    p = os.fsdecode(args[0])
    if any(f in p for f in FORBIDDEN) or p.endswith(FORBIDDEN_EXT):
        raise PermissionError(f"fig3cmp guard: refused open of {p}")
    OPENED.append(p)


sys.addaudithook(_guard)

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
OUTD = os.path.join(TD, "stageVIZ/out_20261203_cmp20")
PRENOTE = os.path.join(OUTD, "PRENOTE_CMP20.md")
PRENOTE_SHA = "a3e3113c3686f28e7fc50d17f74831e6f0ce567fd6aa686b171985533abd6a45"
SEED_CMP = 20261203
B_BOOT = 2000
N_DRAW, PER_PAGE = 20, 5
EQ_TOL = 1e-12
DSN = {"coco": "MSCOCO", "nus": "NUSWIDE"}
NPOP = {"coco": (1000, 9000), "nus": (1050, 9450)}
EP_P = {"coco": "e044", "nus": "e009"}
ELIG_N_EXPECTED = {"coco": 225, "nus": 433}
EXPECT_CURRENT_SHA = {"coco": "f44f7eb0", "nus": "7e3c9d1e"}
RO = os.path.join(TD, "stageRO/score/out")
REC0_PATH = os.path.join(TD, "stageVIZ/out_20261201_gf/figs_record.json")
F3RO_PATH = os.path.join(TD, "stageVIZ/out_20261203_fig3ro/FIG3RO_RECORD.json")
EMB = os.path.join(TD, "stageCS/out/caption_emb_mpnet.npz")
EMB_SHA = "4a0f1353a3c8560d93168d00c9c4eb613b23ea64fc02f32344ce9ee7a123cacb"     # = ro_primary.EMB_SHA
CS_PATH = os.path.join(TD, "stageCS/cs_score.py")
MODELS = ["CURRENT_P", "CPDRO_L", "CURRENT_L", "CPD_L", "CPDRO_P"]
LABEL = {"CURRENT_P": "CURRENT P", "CPDRO_L": "CPD+RO L", "CURRENT_L": "CURRENT L", "CPD_L": "CPD L", "CPDRO_P": "CPD+RO P"}
DRAWN = ["CURRENT_P", "CPDRO_L"]
COMPS = [("CPDRO_L", "CURRENT_P", "main"), ("CURRENT_L", "CURRENT_P", "context"), ("CPD_L", "CURRENT_P", "context"),
         ("CPDRO_P", "CURRENT_P", "context"), ("CPD_L", "CURRENT_L", "stepwise (base)"), ("CPDRO_L", "CPD_L", "stepwise (RO)"),
         ("CPDRO_L", "CPDRO_P", "stepwise (length within CPD+RO)")]
MEASURES = {"coco": ["s10", "p10", "jac10", "d1", "nd0"], "nus": ["p10", "jac10", "d1", "nd0"]}
SECONDARY = {"coco": ["s10_all1000", "shown10_sim"], "nus": []}
MNAME = {"s10": "s@10 (caption sim., tie-aware)", "p10": "label P@10", "jac10": "label Jaccard@10", "d1": "d1 (nearest d)",
         "nd0": "n_d0@10 (#top-10 at d=0)", "s10_all1000": "s@10 over all 1000 queries (secondary)",
         "shown10_sim": "shown-10 mean caption sim. (secondary)"}
# prenote section 6 (b): RO-table s@10 values (4 decimals) and the primary json holding the stored float
S10_TABLE = {"CPDRO_L": (0.3987, "primary/CPDXB/coco/e059/coco_CPDXBRO_vs_CPDXB_s42_primary.json", "arm"),
             "CURRENT_P": (0.3952, "primary/CURB/coco/e044/coco_CURBRO_vs_CURB_s42_primary.json", "base"),
             "CURRENT_L": (0.3959, "primary/CURB/coco/e059/coco_CURBRO_vs_CURB_s42_primary.json", "base"),
             "CPD_L": (0.3943, "primary/CPDXB/coco/e059/coco_CPDXBRO_vs_CPDXB_s42_primary.json", "base"),
             "CPDRO_P": (0.4039, "primary/CPDXB/coco/e044/coco_CPDXBRO_vs_CPDXB_s42_primary.json", "arm")}
FIG3Q = {"coco": 541, "nus": 579}
COL = {True: "#1a9850", False: "#d73027", None: "#999999"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M:%S %Z"], capture_output=True, text=True, timeout=10).stdout.strip()


def model_path(key, ds):
    if key == "CURRENT_P":
        return None                                                    # resolved from make_figs.CODES
    ep = "e059" if key.endswith("_L") else EP_P[ds]
    nm = {"CPDRO_L": "CPDXBRO", "CURRENT_L": "CURB", "CPD_L": "CPDXB", "CPDRO_P": "CPDXBRO"}[key]
    return os.path.join(RO, f"codes/{ds}/{ep}/{nm}_{ds}_s42.npz")


def endpoint(key, ds):
    return "e059" if key.endswith("_L") else EP_P[ds]


# ------------------------------------------------------------------ per-query measures (pure functions; tested with fixtures)
def p10_of(rv):
    r = [x for x in rv if x is not None]
    return float(np.mean(r)) if r else None


def jac_of(lq, LG, top):
    lq = np.asarray(lq, bool); vals = []
    for g in top:
        lg = np.asarray(LG[g], bool)
        if not lg.any():
            continue
        vals.append((lq & lg).sum() / (lq | lg).sum())
    return float(np.mean(vals)) if vals else None


def paired(a, b, seed=SEED_CMP, B=B_BOOT, boot_diff=None):
    a, b = np.asarray(a, float), np.asarray(b, float); m = np.isfinite(a) & np.isfinite(b); n = int(m.sum())
    if n == 0:
        return {"n": 0}
    idx = np.random.default_rng(seed).integers(0, n, (B, n))
    mean, (lo, hi) = boot_diff(a[m], b[m], idx)
    d = a[m] - b[m]
    return {"n": n, "mean_X": float(a[m].mean()), "mean_ref": float(b[m].mean()), "diff": mean, "lo": lo, "hi": hi,
            "frac_lower": float((d < -EQ_TOL).mean()), "frac_equal": float((np.abs(d) <= EQ_TOL).mean()),
            "frac_higher": float((d > EQ_TOL).mean())}


def label_text(names_q, names_g, k=3):
    sh = [w for w in names_g if w in names_q]; ot = [w for w in names_g if w not in names_q]
    show = (sh + ot)[:k]; rest = len(names_g) - len(show)
    return ", ".join(show) + (f" +{rest}" if rest > 0 else "") if names_g else "(no label)"


# ------------------------------------------------------------------ rendering (data in, png out)
def render_page(path, header, blocks, img_fn, dpi=120):
    """blocks: list of {"title": str, "q_img": (ds, p), "q_xlabel": str, "rows": [{"label": str, "items": [{"img": (ds, p),
    "text": str, "rel": True/False/None}] * 10}]}"""
    W_Q, W_L, W_I, ROW_H, HEAD_H = 1.9, 1.15, 1.3, 1.82, 0.42
    hdr_lines = []
    for para in header:
        hdr_lines += textwrap.wrap(para, 205)
    cap_h = 0.17 * len(hdr_lines) + 0.25
    blk_h = HEAD_H + 2 * ROW_H + 0.25
    fig_w = W_Q + W_L + 10 * W_I + 0.4
    fig = plt.figure(figsize=(fig_w, cap_h + len(blocks) * blk_h))
    gs = GridSpec(1 + len(blocks), 1, figure=fig, height_ratios=[cap_h] + [blk_h] * len(blocks), hspace=0.0,
                  left=0.01, right=0.995, top=0.997, bottom=0.003)
    fig.text(0.008, 1 - 0.08 / (cap_h + len(blocks) * blk_h), "\n".join(hdr_lines), fontsize=8.3, va="top", ha="left")
    for b_i, blk in enumerate(blocks):
        sg = GridSpecFromSubplotSpec(4, 12, subplot_spec=gs[1 + b_i], height_ratios=[HEAD_H, ROW_H, ROW_H, 0.25],
                                     width_ratios=[W_Q, W_L] + [W_I] * 10, hspace=0.0, wspace=0.05)
        ah = fig.add_subplot(sg[0, :]); ah.axis("off")
        ah.text(0.0, 0.25, blk["title"], fontsize=8.6, fontweight="bold", va="bottom", ha="left", transform=ah.transAxes)
        ah.axhline(0.97, color="#444444", lw=0.8)
        aq = fig.add_subplot(sg[1:3, 0]); aq.imshow(img_fn(*blk["q_img"])); aq.set_xticks([]); aq.set_yticks([]); aq.set_anchor("N")
        for s in aq.spines.values():
            s.set_visible(True); s.set_color("#2166ac"); s.set_linewidth(4)
        aq.set_xlabel("\n".join(textwrap.wrap(blk["q_xlabel"], 34)), fontsize=6.6, labelpad=2)
        for r_i, row in enumerate(blk["rows"]):
            al = fig.add_subplot(sg[1 + r_i, 1]); al.axis("off")
            al.text(0.96, 0.62, row["label"], fontsize=7.2, va="center", ha="right", transform=al.transAxes, linespacing=1.25)
            for c, it in enumerate(row["items"]):
                a2 = fig.add_subplot(sg[1 + r_i, 2 + c]); a2.imshow(img_fn(*it["img"])); a2.set_xticks([]); a2.set_yticks([])
                a2.set_anchor("N")
                for s in a2.spines.values():
                    s.set_visible(True); s.set_color(COL[it["rel"]]); s.set_linewidth(3.5)
                a2.set_xlabel(it["text"], fontsize=5.9, labelpad=3.5, linespacing=1.1)
    fig.savefig(path, dpi=dpi); plt.close(fig)


def wrap_label(s, n=24):
    return "\n".join(textwrap.wrap(s, n))


# ------------------------------------------------------------------ main
def main():
    t0 = now(); me = os.path.abspath(__file__); me_sha = sha(me)
    try:                                                                # the guard must be able to fail (no real file touched)
        open("/nonexistent_fig3cmp_guard_probe/stageROT/official/out/x.json"); probe = "NOT RAISED"
    except PermissionError:
        probe = "raised PermissionError"
    assert probe == "raised PermissionError", probe
    pre_sha = sha(PRENOTE)
    if pre_sha != PRENOTE_SHA:
        print("PRENOTE sha256 differs from the pinned value; refusing", pre_sha, flush=True); return 2
    outs = ["CMP20_RECORD.json", "CMP20_RECORD.FAILED.json", "CMP20_TABLE.md"] + [f"CMP20_{d}_{k}.png" for d in ("coco", "nus") for k in range(1, 5)]
    ex = [o for o in outs if os.path.exists(os.path.join(OUTD, o))]
    if ex:
        print("outputs exist; refusing:", ex, flush=True); return 2

    sys.path.insert(0, os.path.join(TD, "stageVIZ"))
    import make_figs as M                                              # read-only import (ranked / relevant / axes_for / img / SEED / CODES)
    import sr_data as D                                                # on sys.path via make_figs (stageSR)
    from dna_utils.bio_constraints import is_valid_batch
    spec = importlib.util.spec_from_file_location("cs_score", CS_PATH); CS = importlib.util.module_from_spec(spec); spec.loader.exec_module(CS)

    inputs, gates, problems, info = {}, {}, [], {}

    def reg(key, p, expect=None, what=""):
        s = sha(p); inputs[key] = {"path": p, "sha256": s}
        if expect is not None and s != expect:
            problems.append(f"{key}: sha256 {s} != {expect} ({what})")
        return s

    def code_ok(qc, gc, ds):
        nq, ng = NPOP[ds]
        return bool(qc.shape == (nq, 15) and gc.shape == (ng, 15) and np.issubdtype(qc.dtype, np.integer) and np.issubdtype(gc.dtype, np.integer)
                    and min(qc.min(), gc.min()) >= 0 and max(qc.max(), gc.max()) <= 3 and is_valid_batch(qc).all() and is_valid_batch(gc).all())

    REC0 = json.load(open(REC0_PATH)); reg("ref/fig3_record", REC0_PATH)
    F3RO = json.load(open(F3RO_PATH)); reg("ref/fig3ro_record", F3RO_PATH)
    reg("code/make_figs.py", os.path.join(TD, "stageVIZ/make_figs.py")); reg("code/cs_score.py", CS_PATH)
    reg("code/fig3ro.py", os.path.join(TD, "stageVIZ/fig3ro.py"))
    reg("code/bio_constraints.py", "/home/yschoi/gdna_textdiag/dna_utils/bio_constraints.py")
    reg("prenote", PRENOTE, PRENOTE_SHA, "pinned prenote")
    gates["static"] = {"fig3ro_record_no_failed_gates": F3RO["failed_gates"] == [] and F3RO["script_unchanged_during_run"] is True}

    rng = np.random.default_rng(M.SEED); R = {}
    for ds in ("coco", "nus"):
        G = gates[ds] = {}
        cur_p = os.path.join(M.CODES, f"CURRENT_{ds}_s42.npz")
        s_cur = reg(f"{ds}/CURRENT_P", cur_p, F3RO["inputs"][f"{ds}/CURRENT_s42"]["sha256"], "fig3ro record CURRENT")
        G["current_sha_prefix_as_ordered"] = s_cur.startswith(EXPECT_CURRENT_SHA[ds])
        z = np.load(cur_p); AXS = M.axes_for(ds, z); NG = len(z["g_paths"])
        perm_rank = np.empty(NG, int); perm_rank[rng.permutation(NG)] = np.arange(NG)
        if ds == "coco":
            elig = np.flatnonzero(AXS["O"][0].any(1) & AXS["A"][0].any(1) & AXS["L"][0].any(1))
        else:
            elig = np.flatnonzero(AXS["object"][0].any(1) & AXS["scene"][0].any(1))
        Q = rng.choice(elig, 4, replace=False)
        picks = {}
        for s_, nm, _ in M.SLOTS[ds]:                                  # replay fig2's RNG use exactly as fig3ro.py (no plotting)
            gcs = z["g_slot"][:, s_]; key = gcs[:, 0] * 16 + gcs[:, 1] * 4 + gcs[:, 2]
            vals, cnt = np.unique(key, return_counts=True); cand = vals[cnt >= 15]
            pick = rng.choice(cand, min(3, len(cand)), replace=False); picks[nm] = []
            for cv in pick:
                mem = np.flatnonzero(key == cv); rng.choice(mem, min(8, len(mem)), replace=False)
                picks[nm].append("".join("ACGT"[x] for x in (cv // 16, (cv // 4) % 4, cv % 4)))
        R0 = REC0["datasets"][ds]
        G["replay_queries_equal_stored"] = [int(x) for x in Q] == [e["q_index"] for e in R0["top10"]]
        G["replay_codon_picks_equal_stored"] = picks == {k: [c["codon"] for c in v] for k, v in R0["codon_dict"].items()}
        G["replay_current_top10_equal_stored"] = all([int(x) for x in M.ranked(z["q_dna"][e["q_index"]], z["g_dna"], perm_rank, 10)[0]]
                                                     == e["CURRENT"]["top"] for e in R0["top10"])
        G["eligible_n_as_prenote"] = int(len(elig)) == ELIG_N_EXPECTED[ds]
        lab = AXS["labels"]; vocab = list(lab[2])

        codes, meta = {"CURRENT_P": (z["q_dna"].astype(np.int8), z["g_dna"].astype(np.int8))}, {"CURRENT_P": {"path": cur_p, "sha256": s_cur, "endpoint": EP_P[ds]}}
        G["CURRENT_P_codes_ok"] = code_ok(z["q_dna"], z["g_dna"], ds)
        for key in MODELS[1:]:
            p = model_path(key, ds); side = json.load(open(p[:-4] + ".json")); reg(f"{ds}/{key}/sidecar", p[:-4] + ".json")
            s = reg(f"{ds}/{key}", p, side["npz_sha256"], "sidecar npz_sha256")
            b = np.load(p); ep = int(endpoint(key, ds)[1:])
            run = {"CPDRO_L": "CPDXBRO_N59_s42", "CPDRO_P": "CPDXBRO_N59_s42", "CURRENT_L": "CURB_N59_s42", "CPD_L": "CPDXB_N59_s42"}[key]
            g = {"sidecar_sha": side["npz_sha256"] == s, "sidecar_epoch": side["epoch"] == ep and side["result_dir"].endswith(f"/epoch_ckpt/e{ep:03d}"),
                 "sidecar_run": run in side["result_dir"], "sidecar_dataset_n": side["dataset"] == DSN[ds] and (side["n_query"], side["n_gallery"]) == NPOP[ds],
                 "codes_ok": code_ok(b["q_dna"], b["g_dna"], ds)}
            g["population_equal_current_exact"] = bool(all(np.array_equal(b[k_], z[k_]) for k_ in ("q_rows", "g_rows", "q_paths", "g_paths", "q_labels", "g_labels")))
            if key == "CPDRO_L":
                g["sha_equals_fig3ro_record"] = s == F3RO["inputs"][f"{ds}/CPDXBRO_s42_e059"]["sha256"]
            G[key] = g
            codes[key] = (b["q_dna"].astype(np.int8), b["g_dna"].astype(np.int8))
            meta[key] = {"path": p, "sha256": s, "endpoint": endpoint(key, ds), "result_dir": side["result_dir"], "epoch": side["epoch"],
                         "checkpoint_sha256": side.get("checkpoint_sha256")}
        # positive control (reported, not a gate): CURB at the P endpoint == CURRENT_{ds}_s42.npz
        cb = os.path.join(RO, f"codes/{ds}/{EP_P[ds]}/CURB_{ds}_s42.npz"); s_cb = reg(f"{ds}/CURB_{EP_P[ds]}_control", cb)
        zb = np.load(cb)
        info.setdefault("curb_P_equals_current", {})[ds] = {
            "path": cb, "sha256": s_cb, "sha_equal": s_cb == s_cur, "same_keys": sorted(zb.files) == sorted(z.files),
            "all_arrays_equal": bool(sorted(zb.files) == sorted(z.files) and all(np.array_equal(zb[k_], z[k_]) for k_ in z.files))}

        # ---------------- per-query measures
        nq = NPOP[ds][0]
        Dm = {k: CS.hamming(*codes[k]) for k in MODELS}
        S = None
        if ds == "coco":
            reg("coco/caption_emb", EMB, EMB_SHA, "ro_primary EMB_SHA")
            E = np.load(EMB, allow_pickle=False)
            G["emb_order_equals_paths"] = [str(x) for x in E["paths"]] == ["images/" + M.rel(x) for x in z["q_paths"]] + ["images/" + M.rel(x) for x in z["g_paths"]]
            Me = E["mean_emb"].astype(np.float64); G["emb_shape"] = Me.shape[0] == sum(NPOP[ds])
            S = Me[:nq] @ Me[nq:].T
        PQ = {k: {m: np.full(len(elig), np.nan) for m in MEASURES[ds] + ["shown10_sim"] * (ds == "coco")} for k in MODELS}
        TOP = {k: {} for k in MODELS}
        s10_all = {}
        for k in MODELS:
            qc, gc = codes[k]
            if ds == "coco":
                s10_all[k] = CS.s_at_k(Dm[k], S, 10)
            for i, qi in enumerate(elig):
                top, dist = M.ranked(qc[qi], gc, perm_rank, 10)
                assert np.array_equal(dist, Dm[k][qi, top]) and dist[0] == Dm[k][qi].min()
                rv = M.relevant(lab, qi, top)
                p = p10_of(rv); j = jac_of(lab[0][qi], lab[1], top)
                PQ[k]["p10"][i] = np.nan if p is None else p
                PQ[k]["jac10"][i] = np.nan if j is None else j
                PQ[k]["d1"][i] = int(dist[0]); PQ[k]["nd0"][i] = int((dist == 0).sum())
                if ds == "coco":
                    PQ[k]["s10"][i] = s10_all[k][qi]; PQ[k]["shown10_sim"][i] = float(S[qi, top].mean())
                TOP[k][int(qi)] = {"top": [int(x) for x in top], "dist": [int(x) for x in dist], "relevant": rv}
        # ---------------- controls
        ctl = {}
        for k, rowname in (("CURRENT_P", "CURRENT"), ("CPDRO_L", "CPD+RO")):
            ents = [e for fam in F3RO["shown_top10"][ds].values() for e in fam if e["row"] == rowname and e["q_index"] == FIG3Q[ds]]
            mine = M.ranked(codes[k][0][FIG3Q[ds]], codes[k][1], perm_rank, 10)
            ctl[f"a_top10_q{FIG3Q[ds]}_{k}_equals_fig3ro"] = bool(len(ents) == 2 and all(e["top"] == [int(x) for x in mine[0]] and
                                                                                       e["dist"] == [int(x) for x in mine[1]] for e in ents))
        for k, rowname in (("CURRENT_P", "CURRENT"), ("CPDRO_L", "CPD+RO")):
            ref = F3RO["P10"][ds][rowname]["eligible"]; v = PQ[k]["p10"]; fin = v[np.isfinite(v)]
            mean_mine = float(np.mean([x for x in v if np.isfinite(x)]))
            ctl[f"c_P10_eligible_{k}_equals_fig3ro"] = bool(mean_mine == ref["mean"] and len(fin) == ref["n"])
            info.setdefault("P10_control_values", {})[f"{ds}/{k}"] = {"mine": mean_mine, "n": int(len(fin)), "fig3ro": ref}
        if ds == "coco":
            for k, (tab, rel_p, side_) in S10_TABLE.items():
                pj = os.path.join(RO, rel_p); reg(f"coco/ro_primary_json/{k}", pj); J = json.load(open(pj))
                stored = J["guards_from_codes"]["s10"][side_]; mine = float(s10_all[k].mean())
                ctl[f"b_s10_all1000_{k}_rounds_to_{tab}"] = bool(round(mine, 4) == tab)
                in_sha = [v for v in J["inputs"].values() if v[1] == meta[k]["sha256"]]
                info.setdefault("s10_control_values", {})[k] = {"mine": mine, "table_4dp": tab, "stored_json": stored, "abs_diff_vs_stored": abs(mine - stored),
                                                                 "primary_json": pj, "primary_json_input_with_same_sha": in_sha[0][0] if in_sha else None}
        G["controls"] = ctl
        R[ds] = {"z": z, "lab": lab, "vocab": vocab, "elig": elig, "perm_rank": perm_rank, "PQ": PQ, "TOP": TOP, "S": S,
                 "s10_all": s10_all, "meta": meta, "Q": [int(x) for x in Q]}

    def flat(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, f"{pre}{k}/")
            else:
                yield f"{pre}{k}", v
    failed = [k for k, v in flat(gates) if v is not True] + problems

    # ---------------- aggregates
    AGG = {}
    for ds in ("coco", "nus"):
        PQ = R[ds]["PQ"]; A = AGG[ds] = {"means": {}, "paired": {}}
        for m in MEASURES[ds] + SECONDARY[ds]:
            for k in MODELS:
                v = R[ds]["s10_all"][k] if m == "s10_all1000" else PQ[k][m]
                fin = np.isfinite(v); A["means"].setdefault(m, {})[k] = {"mean": float(v[fin].mean()), "n": int(fin.sum())}
            for x, ref, kind in COMPS:
                a = R[ds]["s10_all"][x] if m == "s10_all1000" else PQ[x][m]; b = R[ds]["s10_all"][ref] if m == "s10_all1000" else PQ[ref][m]
                A["paired"].setdefault(m, {})[f"{x} - {ref}"] = {"kind": kind, **paired(a, b, boot_diff=CS.boot_diff)}
    # ---------------- visual sample (prenote section 7)
    rng2 = np.random.default_rng(SEED_CMP)
    DRAW = {ds: [int(x) for x in rng2.choice(R[ds]["elig"], N_DRAW, replace=False)] for ds in ("coco", "nus")}

    def perq(ds, qi):
        i = int(np.flatnonzero(R[ds]["elig"] == qi)[0]); d = {}
        for k in MODELS:
            d[k] = {m: (None if not np.isfinite(R[ds]["PQ"][k][m][i]) else float(R[ds]["PQ"][k][m][i])) for m in R[ds]["PQ"][k]}
        return d

    rec = {"tool": "stageVIZ/fig3cmp.py", "script_path": me, "script_sha256": me_sha, "started": t0, "split": "validation",
           "prenote": {"path": PRENOTE, "sha256": pre_sha},
           "population": "SR attempt-2 validation queries vs opt_train gallery (COCO 1000/9000, NUS 1050/9450); final GF 15-nt DNA; nucleotide Hamming",
           "reading": "descriptive; conditional on these validation queries and training seed 42; the query bootstrap is not training-seed "
                      "uncertainty; not an adoption test; no threshold decides anything; figures illustrative",
           "models": {ds: {k: {**R[ds]["meta"][k], "label": LABEL[k]} for k in MODELS} for ds in R},
           "eligibility": {"coco": "O (>= 1 of 80 labels), A (>= 1 action word, consensus >= 2 captions) and L (>= 1 place word, consensus >= 2) all observed",
                           "nus": ">= 1 object-group label and >= 1 scene-group label",
                           "n": {ds: int(len(R[ds]["elig"])) for ds in R}},
           "tie_permutation": f"make_figs RNG (seed {M.SEED}) replayed as fig3ro; fig3 queries {dict((ds, R[ds]['Q']) for ds in R)}",
           "bootstrap": {"B": B_BOOT, "seed": SEED_CMP, "fn": "cs_score.boot_diff", "fresh_generator_per": "(dataset, measure, comparison)"},
           "guard_probe": probe, "gates": gates, "input_problems": problems, "failed_gates": failed, "info": info, "inputs": inputs,
           "draw": {"rule": f"numpy default_rng({SEED_CMP}); rng.choice(eligible_coco, 20, replace=False) then rng.choice(eligible_nus, 20, replace=False)",
                    "q_index": DRAW},
           "aggregates": AGG}
    if failed:
        json.dump(rec, open(os.path.join(OUTD, "CMP20_RECORD.FAILED.json"), "x"), indent=1, default=str)
        print("GATES FAILED:", failed, flush=True); return 3

    # ---------------- first human caption of the drawn COCO queries (sr_data.coco_captions order)
    zc = R["coco"]["z"]; qp = ["images/" + M.rel(zc["q_paths"][qi]) for qi in DRAW["coco"]]
    cc = D.coco_captions(qp); caps = {qi: cc[p][0] for qi, p in zip(DRAW["coco"], qp)}

    # ---------------- render
    pngs = {}
    for ds in ("coco", "nus"):
        RR = R[ds]; z = RR["z"]; lab = RR["lab"]; vocab = RR["vocab"]; S = RR["S"]
        for pg in range(4):
            qs = DRAW[ds][PER_PAGE * pg: PER_PAGE * (pg + 1)]; blocks = []
            for j, qi in enumerate(qs):
                qn = [vocab[t] for t in np.flatnonzero(lab[0][qi])]
                pv = perq(ds, qi)
                if ds == "coco":
                    title = f"#{PER_PAGE * pg + j + 1}  query q{qi}   first human caption: \"{caps[qi].strip()}\""
                    qx = "labels: " + ", ".join(qn)
                else:
                    title = f"#{PER_PAGE * pg + j + 1}  query q{qi}   labels: " + ", ".join(qn)
                    qx = "labels: " + ", ".join(qn)
                rows = []
                for k in DRAWN:
                    t = RR["TOP"][k][qi]; items = []
                    for g, dd, rr in zip(t["top"], t["dist"], t["relevant"]):
                        gn = [vocab[u] for u in np.flatnonzero(lab[1][g])]
                        txt = f"d={dd}" + (f"   s={S[qi, g]:.2f}" if ds == "coco" else "") + "\n" + wrap_label(label_text(qn, gn), 26)
                        items.append({"img": (ds, z["g_paths"][g]), "text": txt, "rel": rr})
                    p10 = pv[k]["p10"]
                    lbl = f"{LABEL[k]}\n({endpoint(k, ds)})\nP@10 {'n/a' if p10 is None else f'{p10:.2f}'}"
                    if ds == "coco":
                        lbl += f"\ns@10 {pv[k]['s10']:.3f}"
                    rows.append({"label": lbl, "items": items})
                blocks.append({"title": title, "q_img": (ds, z["q_paths"][qi]), "q_xlabel": qx, "rows": rows})
            header = [f"CMP20 {ds.upper()} ({DSN[ds]}) page {pg + 1}/4 (draw positions {PER_PAGE * pg + 1}-{PER_PAGE * (pg + 1)} of 20). VALIDATION split: "
                      f"validation queries vs the opt_train gallery ({NPOP[ds][0]}/{NPOP[ds][1]}). Training seed 42. Row 1 = CURRENT P (endpoint "
                      f"{EP_P[ds]}), row 2 = CPD+RO L (endpoint e059). Illustrative, not a confirmatory result.",
                      f"Queries: 20 drawn uniformly at random without replacement from the {len(RR['elig'])} eligible validation queries "
                      f"(numpy default_rng({SEED_CMP}), COCO draw first, then NUS; fixed before rendering). Top-10 by nucleotide Hamming d on the whole "
                      f"15-nt global-first DNA code; ties broken by one fixed gallery permutation (seed {M.SEED}, as fig3ro). Border: green = shares >= 1 "
                      f"dataset label with the query, red = none, grey = item unlabelled. Labels under an image: up to 3, shared ones first."
                      + (" s = human-caption similarity to the query (all-mpnet-base-v2, mean pairwise cosine, Stage CS); row s@10 is tie-aware "
                         "(cs_score.s_at_k) and can differ from the mean of the 10 shown s when a tie group crosses rank 10." if ds == "coco" else "")]
            pth = os.path.join(OUTD, f"CMP20_{ds}_{pg + 1}.png")
            render_page(pth, header, blocks, M.img)
            pngs[f"{ds}_{pg + 1}"] = {"path": pth, "sha256": sha(pth), "q_index": qs}
            print("png", pth, flush=True)

    rec["drawn_per_query"] = {ds: {str(qi): {"values": perq(ds, qi), "top10": {k: R[ds]["TOP"][k][qi] for k in DRAWN},
                                             **({"first_caption": caps[qi]} if ds == "coco" else {}),
                                             "labels": [R[ds]["vocab"][t] for t in np.flatnonzero(R[ds]["lab"][0][qi])]}
                                   for qi in DRAW[ds]} for ds in R}
    rec["per_query_all_eligible"] = {ds: {"q_index": [int(x) for x in R[ds]["elig"]],
                                          "values": {k: {m: [None if not np.isfinite(x) else float(x) for x in R[ds]["PQ"][k][m]] for m in R[ds]["PQ"][k]}
                                                     for k in MODELS}} for ds in R}
    rec["s10_all1000_per_query"] = {k: [float(x) for x in R["coco"]["s10_all"][k]] for k in MODELS}
    rec["pngs"] = pngs
    rec["missing_images"] = sorted(set(M.MISSING))
    imgs = sorted({p for p in OPENED if p.startswith("/home/yschoi/remote_data_ailab/")})
    data = sorted({p for p in OPENED if not p.startswith("/home/yschoi/remote_data_ailab/") and not p.endswith((".py", ".pyc", ".so"))
                   and not p.startswith(sys.prefix) and "site-packages" not in p and not p.startswith(os.path.join(OUTD, "CMP20")) and os.path.isfile(p)})
    rec["opened_files"] = {"images_from_remote_copy": imgs, "n_images": len(imgs), "non_image_data_files": {p: sha(p) for p in data},
                           "forbidden_patterns_guarded": list(FORBIDDEN) + ["*" + e for e in FORBIDDEN_EXT]}

    # ---------------- table
    L = ["# CMP20 — CURRENT P vs CPD+RO L (validation, seed 42): aggregate and per-query table", "",
         f"prenote PRENOTE_CMP20.md sha256 {pre_sha}; script fig3cmp.py sha256 {me_sha}; generated {now()}.",
         "Descriptive only; conditional on these validation queries and training seed 42; the query bootstrap (B 2000, default_rng(20261203), "
         "cs_score.boot_diff) is not training-seed uncertainty; not an adoption test; no threshold decides anything.", "",
         "Models: CURRENT P = CURRENT_{ds}_s42 (COCO e044 / NUS e009, fig3ro's CURRENT); CPD+RO L = CPDXBRO e059; context CURRENT L = CURB e059, "
         "CPD L = CPDXB e059, CPD+RO P = CPDXBRO (COCO e044 / NUS e009).", ""]
    for ds in ("coco", "nus"):
        A = AGG[ds]
        L += [f"## {ds.upper()} — eligible validation queries n = {len(R[ds]['elig'])}", "",
              "| measure | " + " | ".join(LABEL[k] for k in MODELS) + " |", "|---" * (1 + len(MODELS)) + "|"]
        for m in MEASURES[ds] + SECONDARY[ds]:
            L.append(f"| {MNAME[m]} | " + " | ".join(f"{A['means'][m][k]['mean']:.4f} (n {A['means'][m][k]['n']})" for k in MODELS) + " |")
        L += ["", "| comparison | kind | measure | n paired | mean X | mean ref | diff X - ref | 95 % interval | lower / equal / higher |",
              "|---|---|---|---|---|---|---|---|---|"]
        for x, ref, kind in COMPS:
            for m in MEASURES[ds] + SECONDARY[ds]:
                p = A["paired"][m][f"{x} - {ref}"]
                L.append(f"| {LABEL[x]} - {LABEL[ref]} | {kind} | {MNAME[m]} | {p['n']} | {p['mean_X']:.4f} | {p['mean_ref']:.4f} | {p['diff']:+.4f} | "
                         f"[{p['lo']:+.4f}, {p['hi']:+.4f}] | {p['frac_lower']:.3f} / {p['frac_equal']:.3f} / {p['frac_higher']:.3f} |")
        L += ["", f"### {ds.upper()} — the 20 drawn queries (draw order; CURRENT P | CPD+RO L)", ""]
        if ds == "coco":
            L += ["| # | q | first caption | P@10 CUR | P@10 RO | s@10 CUR | s@10 RO | Jac CUR | Jac RO | d1 CUR | d1 RO | nd0 CUR | nd0 RO |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        else:
            L += ["| # | q | labels | P@10 CUR | P@10 RO | Jac CUR | Jac RO | d1 CUR | d1 RO | nd0 CUR | nd0 RO |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        f = lambda v, n=3: "n/a" if v is None else f"{v:.{n}f}"     # noqa: E731
        for j, qi in enumerate(DRAW[ds]):
            v = perq(ds, qi); c, r = v["CURRENT_P"], v["CPDRO_L"]
            desc = caps[qi].strip().replace("|", "/") if ds == "coco" else ", ".join(R[ds]["vocab"][t] for t in np.flatnonzero(R[ds]["lab"][0][qi]))
            row = f"| {j + 1} | {qi} | {desc} | {f(c['p10'], 2)} | {f(r['p10'], 2)} | "
            if ds == "coco":
                row += f"{f(c['s10'])} | {f(r['s10'])} | "
            row += f"{f(c['jac10'])} | {f(r['jac10'])} | {int(c['d1'])} | {int(r['d1'])} | {int(c['nd0'])} | {int(r['nd0'])} |"
            L.append(row)
        L.append("")
    L += ["## Controls", "", "| control | result |", "|---|---|"]
    for ds in ("coco", "nus"):
        for k, v in gates[ds]["controls"].items():
            L.append(f"| {ds}/{k} | {v} |")
    for ds, v in info["curb_P_equals_current"].items():
        L.append(f"| {ds}/CURB {EP_P[ds]} equals CURRENT_{ds}_s42 (sha / all arrays) | {v['sha_equal']} / {v['all_arrays_equal']} |")
    L += ["", "s@10 control values (all 1000 COCO queries): " + "; ".join(f"{LABEL[k]} {v['mine']:.6f} (table {v['table_4dp']}, |diff vs stored json| {v['abs_diff_vs_stored']:.2e})"
                                                                          for k, v in info["s10_control_values"].items())]
    open(os.path.join(OUTD, "CMP20_TABLE.md"), "x").write("\n".join(L) + "\n")
    rec["table"] = {"path": os.path.join(OUTD, "CMP20_TABLE.md"), "sha256": sha(os.path.join(OUTD, "CMP20_TABLE.md"))}
    rec["script_sha256_end"] = sha(me); rec["script_unchanged_during_run"] = rec["script_sha256_end"] == me_sha
    rec["finished"] = now()
    json.dump(rec, open(os.path.join(OUTD, "CMP20_RECORD.json"), "x"), indent=1, default=str)
    print(json.dumps({ds: {m: {k: round(v["mean"], 4) for k, v in AGG[ds]["means"][m].items()} for m in AGG[ds]["means"]} for ds in AGG}, indent=0))
    return 0 if rec["script_unchanged_during_run"] else 4


def layout_test(outdir):
    """Synthetic data only (no real file is read): checks render_page's layout."""
    os.makedirs(outdir, exist_ok=True); rng = np.random.default_rng(0)
    img = lambda ds, p: (rng.random((150, 150, 3)) * 255).astype(np.uint8)  # noqa: E731
    for ds in ("coco", "nus"):
        blocks = []
        for j in range(PER_PAGE):
            rows = [{"label": f"{LABEL[k]}\n(e0xx)\nP@10 0.90" + ("\ns@10 0.412" if ds == "coco" else ""),
                     "items": [{"img": (ds, "x"), "text": "d=2" + ("   s=0.45" if ds == "coco" else "") + "\n" +
                                wrap_label(label_text(["person", "dog"], ["person", "dog", "frisbee", "car"]), 26), "rel": [True, False, None][c % 3]}
                               for c in range(10)]} for k in DRAWN]
            blocks.append({"title": f"#{j + 1}  query q123   first human caption: \"A man in a red shirt throws a frisbee to a dog on a grassy field near trees.\"",
                           "q_img": (ds, "x"), "q_xlabel": "labels: person, dog, frisbee, car, truck, bench", "rows": rows})
        hdr = ["CMP20 LAYOUT TEST (synthetic). " + "lorem ipsum " * 30, "second paragraph " * 25]
        render_page(os.path.join(outdir, f"layout_{ds}.png"), hdr, blocks, img)
    # fixtures for the pure measure functions
    assert p10_of([True, False, None, True]) == 2 / 3 and p10_of([None] * 3) is None
    LG = np.array([[1, 1, 0], [0, 0, 0], [0, 1, 1]], bool)
    assert abs(jac_of(np.array([1, 1, 0], bool), LG, [0, 1, 2]) - (1.0 + 1 / 3) / 2) < 1e-12
    assert jac_of(np.array([1, 0, 0], bool), LG, [1]) is None
    assert label_text(["dog"], ["cat", "dog", "car", "bus"]) == "dog, cat, car +1"
    print("layout test written to", outdir)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--layout-test":
        layout_test(sys.argv[2]); sys.exit(0)
    sys.exit(main())
