"""fig3ro (2026-12-03): two fig3-style VALIDATION retrieval figures from STORED codes only (no training, no extraction, no model
forward, no checkpoint load, no official-test file).
  png 1 (binary): CPD+RO (e059) | CURRENT (P: COCO e044 / NUS e009) | the 9 NDB binary-rerun (B2) baselines of fig3d, in the
                  fixed alphabetical fig3d order (B2 = trained as 30-bit binary -> the identical global-first projection).
  png 2 (DNA):    CPD+RO (e059) | CURRENT | DNA24-15 (bee2018) | PRIMO-15 (bee2021) -- the unsupervised native-DNA predecessors
                  of fig3n. The supervised Koike rows are EXCLUDED (user decision) and are not drawn.
Each png has a COCO block and a NUS block; rows = models, columns = query + top-10, nucleotide Hamming d under each image.
Population: SR attempt-2 validation queries vs the opt_train gallery (COCO 1000/9000, NUS 1050/9450); all codes are final
global-first (GF) 15-nt DNA. Queries, gallery tie permutation, relevance (>= 1 shared label), image source (remote copy,
centre-cropped for display) and the P@10 function are those of make_figs.py / fig3b / fig3c / fig3d / fig3n (make_figs is
imported read-only; its RNG (seed 20261130) is replayed step by step exactly as fig3b does).
Query rule, fixed in code BEFORE rendering: if (4 fig3 queries x rows per block) > 12, only the FIRST query of the replayed
fig3 sequence is drawn per dataset (same rule for both pngs).
Gates (any failure -> FIG3RO_RECORD.FAILED.json, exit 3, nothing rendered): replayed queries / codon picks / CURRENT top-10
equal the stored fig3 record; every input file's sha256 equals its scored / provenance record; population (rows or paths,
labels) equals CURRENT's, codes integer [N, 15] in 0..3 and 100 % valid; baseline top-10 lists equal the stored fig3d / fig3n
lists for all 4 fig3 queries; positive control: CURRENT, all 9 B2 and both native rows reproduce the stored fig3d / fig3n
mean P@10 exactly. A runtime audit hook refuses any open() of an official-test file or a checkpoint.
Usage: fig3ro.py OUTDIR   (OUTDIR must not exist)"""
import hashlib, json, os, subprocess, sys, textwrap

FORBIDDEN = ("/setting1/test.txt", "/setting1/database.txt", "test_coco_refit_pds_q10.json", "quarantine_unread")
FORBIDDEN_EXT = (".pth", ".pt", ".ckpt", ".safetensors", ".bin")
OPENED = []


def _guard(event, args):
    if event != "open" or not args or not isinstance(args[0], (str, bytes)):
        return
    p = os.fsdecode(args[0])
    if any(f in p for f in FORBIDDEN) or p.endswith(FORBIDDEN_EXT):
        raise PermissionError(f"fig3ro guard: refused open of {p}")
    OPENED.append(p)


sys.addaudithook(_guard)

import numpy as np  # noqa: E402

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageVIZ"))
import make_figs as M  # noqa: E402  (read-only import: ranked / relevant / axes_for / img / border / COL / SEED / CODES)
from dna_utils.bio_constraints import is_valid_batch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DSN = {"coco": "MSCOCO", "nus": "NUSWIDE"}
NDBN = {"coco": "mscoco", "nus": "nuswide"}
NPOP = {"coco": (1000, 9000), "nus": (1050, 9450)}
MAX_ROWS_PER_BLOCK = 12
ORDER = ["bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc_paper"]   # fig3d order
NATIVE = [("bee2018", "DNA24-15 (bee2018)", "DNA24-15 (bee2018)\n[U0-FD]"),
          ("bee2021", "PRIMO-15 (bee2021)", "PRIMO-15 (bee2021)\n[U0-FD, diag.]")]
RO_LABEL, CUR_LABEL = "CPD+RO (e059)", "CURRENT (P: COCO e044 / NUS e009)"
RO_NPZ = TD + "/stageRO/score/out/codes/{ds}/e059/CPDXBRO_{ds}_s42.npz"
RO_VERIFY = TD + "/stageRO/score/out/verify/{ds}/e059/CPDXBRO_{ds}_s42_e059_verify.json"
RO_SCORE = TD + "/stageRO/score/out/score/CPDXB/{ds}/e059/{ds}_CPDXBRO_vs_CPDXB_s42.json"
REC0_PATH = os.path.join(TD, "stageVIZ/out_20261201_gf/figs_record.json")
PROV2_PATH = os.path.join(TD, "stageVIZ/out_20261203_fig3d/FIG3D_PROVENANCE_v2.json")
F3D_INDEX = os.path.join(TD, "stageVIZ/out_20261203_fig3d/fig3d_index.json")
F3D_REC = os.path.join(TD, "stageVIZ/out_20261203_fig3d/{m}/fig3c_record.json")
F3N_REC = os.path.join(TD, "stageNDB/out/fig3n_20261203/fig3n_record.json")
NATIVE_RES = os.path.join(TD, "stageNDB/out/NATIVE_RESULTS_20261203.json")
CODE_REFS = [os.path.join(TD, "stageVIZ/make_figs.py"), os.path.join(TD, "stageVIZ/fig3b.py"), os.path.join(TD, "stageVIZ/fig3c.py"),
             os.path.join(TD, "stageVIZ/fig3d.py"), os.path.join(TD, "stageNDB/fig3n.py"), os.path.join(TD, "stageSR/sr_axes.py"),
             os.path.join(TD, "stageSR/sr_data.py"), "/home/yschoi/gdna_textdiag/dna_utils/bio_constraints.py"]
EXPECT_CURRENT_SHA = {"coco": "f44f7eb0", "nus": "7e3c9d1e"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M:%S %Z"], capture_output=True, text=True, timeout=10).stdout.strip()


def rl(x):
    s = str(x); return s[s.index("images/"):]


def code_ok(qc, gc, ds):
    nq, ng = NPOP[ds]
    return bool(qc.shape == (nq, 15) and gc.shape == (ng, 15) and np.issubdtype(qc.dtype, np.integer) and np.issubdtype(gc.dtype, np.integer)
                and min(qc.min(), gc.min()) >= 0 and max(qc.max(), gc.max()) <= 3
                and is_valid_batch(qc).all() and is_valid_batch(gc).all())


def mean_p10(qc, gc, lab, perm_rank, qs):
    ps = []
    for qi in qs:                                                      # identical loop to fig3b / fig3c / fig3n
        top, _ = M.ranked(qc[qi], gc, perm_rank, 10); r = [x for x in M.relevant(lab, qi, top) if x is not None]
        if r:
            ps.append(np.mean(r))
    return {"mean": float(np.mean(ps)), "n": len(ps)}


def main(out):
    t0 = now(); me = os.path.abspath(__file__); me_sha = sha(me)
    try:                                                                # the guard must be able to fail (no real file touched)
        open("/nonexistent_fig3ro_guard_probe/setting1/test.txt"); probe = "NOT RAISED"
    except PermissionError:
        probe = "raised PermissionError"
    assert probe == "raised PermissionError", probe
    os.makedirs(out, exist_ok=False)
    inputs, gates, problems = {}, {}, []

    def reg(key, p, expect=None, what=""):
        s = sha(p); inputs[key] = {"path": p, "sha256": s}
        if expect is not None and s != expect:
            problems.append(f"{key}: sha256 {s} != recorded {expect} ({what})")
        return s

    REC0 = json.load(open(REC0_PATH)); reg("ref/fig3_record", REC0_PATH)
    PROV = json.load(open(PROV2_PATH)); reg("ref/fig3d_provenance_v2", PROV2_PATH)
    IDX = json.load(open(F3D_INDEX)); reg("ref/fig3d_index", F3D_INDEX, PROV["fig3d_index_sha256"], "FIG3D_PROVENANCE_v2")
    F3N = json.load(open(F3N_REC)); reg("ref/fig3n_record", F3N_REC)
    NRES = json.load(open(NATIVE_RES)); reg("ref/native_results", NATIVE_RES)
    F3D = {m: json.load(open(F3D_REC.format(m=m))) for m in ORDER}
    for m in ORDER:
        reg(f"ref/fig3d_record/{m}", F3D_REC.format(m=m))
    for p in CODE_REFS:
        reg("code/" + os.path.relpath(p, "/home/yschoi/gdna_textdiag"), p)
    g_static = {"fig3d_order_equal": IDX["order"] == ORDER, "fig3d_provenance_figures_ok": PROV["figures_ok"] is True and PROV["withheld"] == [],
                "fig3n_not_dry_run": F3N["dry_run"] is False and F3N["cell_problems"] == {} and F3N["missing_cells"] == [],
                "native_results_status_ok": NRES["status"] == "OK" and NRES["refused_cells"] == {}}
    gates["static"] = g_static
    problems += [f"static gate {k} failed" for k, v in g_static.items() if not v]

    rng = np.random.default_rng(M.SEED); R = {}
    for ds in ("coco", "nus"):
        G = gates[ds] = {}
        cur_p = os.path.join(M.CODES, f"CURRENT_{ds}_s42.npz")
        s = reg(f"{ds}/CURRENT_s42", cur_p, PROV["current"][ds]["sha256_now"], "FIG3D_PROVENANCE_v2 current")
        G["current_sha_prefix_as_ordered"] = s.startswith(EXPECT_CURRENT_SHA[ds])
        z = np.load(cur_p); AXS = M.axes_for(ds, z); NG = len(z["g_paths"])
        perm_rank = np.empty(NG, int); perm_rank[rng.permutation(NG)] = np.arange(NG)
        if ds == "coco":
            elig = np.flatnonzero(AXS["O"][0].any(1) & AXS["A"][0].any(1) & AXS["L"][0].any(1))
        else:
            elig = np.flatnonzero(AXS["object"][0].any(1) & AXS["scene"][0].any(1))
        Q = rng.choice(elig, 4, replace=False)
        picks = {}
        for s_, nm, _ in M.SLOTS[ds]:                                  # replay fig2's RNG use (as fig3b.py, no plotting)
            gcs = z["g_slot"][:, s_]; key = gcs[:, 0] * 16 + gcs[:, 1] * 4 + gcs[:, 2]
            vals, cnt = np.unique(key, return_counts=True); cand = vals[cnt >= 15]
            pick = rng.choice(cand, min(3, len(cand)), replace=False); picks[nm] = []
            for cv in pick:
                mem = np.flatnonzero(key == cv); rng.choice(mem, min(8, len(mem)), replace=False)
                picks[nm].append("".join("ACGT"[x] for x in (cv // 16, (cv // 4) % 4, cv % 4)))
        R0 = REC0["datasets"][ds]
        G["queries_equal_stored"] = [int(x) for x in Q] == [e["q_index"] for e in R0["top10"]]
        G["codon_picks_equal_stored"] = picks == {k: [c["codon"] for c in v] for k, v in R0["codon_dict"].items()}
        G["current_top10_equal_stored"] = all([int(x) for x in M.ranked(z["q_dna"][e["q_index"]], z["g_dna"], perm_rank, 10)[0]] == e["CURRENT"]["top"]
                                             for e in R0["top10"])
        G["current_codes_ok"] = code_ok(z["q_dna"], z["g_dna"], ds)
        lab = AXS["labels"]

        def same_pop(b, exact_rows):
            ok = [rl(x) for x in b["q_paths"]] == [rl(x) for x in z["q_paths"]] and [rl(x) for x in b["g_paths"]] == [rl(x) for x in z["g_paths"]]
            ok &= bool((np.asarray(b["q_labels"]) == z["q_labels"]).all() and (np.asarray(b["g_labels"]) == z["g_labels"]).all())
            if exact_rows:
                ok &= bool((b["q_rows"] == z["q_rows"]).all() and (b["g_rows"] == z["g_rows"]).all())
                ok &= bool((b["q_paths"] == z["q_paths"]).all() and (b["g_paths"] == z["g_paths"]).all())
            return bool(ok)

        rows = []                                                         # (key, label, family, qc, gc, meta)
        # -- CPD+RO e059 (scored roscore codes)
        rp = RO_NPZ.format(ds=ds); side = json.load(open(rp[:-4] + ".json")); comp = json.load(open(rp[:-4] + "_compat.json"))
        ver = json.load(open(RO_VERIFY.format(ds=ds))); scr = json.load(open(RO_SCORE.format(ds=ds)))
        for k_, p_ in (("sidecar", rp[:-4] + ".json"), ("compat", rp[:-4] + "_compat.json"), ("verify", RO_VERIFY.format(ds=ds)),
                       ("score", RO_SCORE.format(ds=ds))):
            reg(f"{ds}/CPDXBRO_s42_e059/{k_}", p_)
        s = reg(f"{ds}/CPDXBRO_s42_e059", rp, side["npz_sha256"], "sidecar npz_sha256")
        b = np.load(rp)
        G["ro"] = {"sidecar_npz_sha": side["npz_sha256"] == s, "compat_sha": comp["inputs"]["CPDXBRO_s42"]["sha256"] == s,
                   "score_record_sha": scr["inputs"]["CPDXBRO_s42"]["sha256"] == s and scr["inputs"]["CPDXBRO_s42"]["path"] == rp,
                   "sidecar_epoch_59": side["epoch"] == 59 and side["result_dir"].endswith("/epoch_ckpt/e059"),
                   "sidecar_run_is_CPDXBRO_s42": "CPDXBRO_N59_s42" in side["result_dir"],
                   "sidecar_dataset_and_n": side["dataset"] == DSN[ds] and (side["n_query"], side["n_gallery"]) == NPOP[ds],
                   "sidecar_wrapper_BIOG": side["wrapper"]["mode"] == "BIOG",
                   "verify_pass": ver["pass"] is True and ver["name"] == f"CPDXBRO_{ds}_s42_e059" and ver["epoch"] == 59 and all(ver["gate"].values()),
                   "population_equal_current_exact": same_pop(b, True),
                   "slot_equals_dna_split": bool((b["q_slot"].reshape(len(b["q_slot"]), 15) == b["q_dna"]).all() and
                                                 (b["g_slot"].reshape(len(b["g_slot"]), 15) == b["g_dna"]).all()),
                   "codes_ok": code_ok(b["q_dna"], b["g_dna"], ds)}
        ro_meta = {"checkpoint_sha256": side["checkpoint_sha256"], "result_dir": side["result_dir"], "epoch": side["epoch"],
                   "legacy_mAP_at_R": side["legacy_mAP_at_R"]}
        rows.append(("CPD+RO", RO_LABEL, "both", b["q_dna"].astype(np.int8), b["g_dna"].astype(np.int8), ro_meta))
        rows.append(("CURRENT", CUR_LABEL, "both", z["q_dna"].astype(np.int8), z["g_dna"].astype(np.int8), {"endpoint": {"coco": "e044", "nus": "e009"}[ds]}))
        # -- 9 B2 (fig3d)
        prov = {(r["method"], r["dataset"], r["row"]): r for r in PROV["rows"]}
        G["b2"] = {}
        for m in ORDER:
            pr = prov[(m, ds, f"{m}-B2")]; gp = pr["file"]; sr = pr["scored_record"]
            assert gp == IDX["gates"][m][ds]["ndb_files"][f"{m}-B2"], (m, ds)
            s = reg(f"{ds}/{m}-B2/gf", gp, sr["gf_sha256"], "NDB scored gf_sha256")
            rs = reg(f"{ds}/{m}-B2/raw", sr["raw"]["path"], sr["raw"]["sha256"], "NDB scored raw sha256")
            gm = gp[:-4] + ".json"; reg(f"{ds}/{m}-B2/gf_meta", gm)
            bz = np.load(gp)
            G["b2"][m] = {"provenance_match": pr["match"] is True and pr["sha256_now"] == s, "gf_source_is_raw": json.load(open(gm))["source_sha256"] == rs == sr["gf_source_sha256"],
                          "population_equal_current": same_pop(bz, False), "codes_ok": code_ok(bz["q_dna"], bz["g_dna"], ds)}
            rows.append((f"{m}-B2", f"{m}-B2", "binary", bz["q_dna"].astype(np.int8), bz["g_dna"].astype(np.int8),
                         {"estar_epoch_file": sr["checkpoint"]["epoch_file"], "checkpoint_sha256": sr["checkpoint"]["checkpoint_sha256"], "cell": sr["cell"]}))
        # -- native unsupervised (fig3n), Koike excluded
        G["native"] = {}
        for m, lab_rec, lab_fig in NATIVE:
            c = NRES["cells"][f"{m}:{DSN[ds]}"]["files"]
            s = reg(f"{ds}/{m}/gf", c["gf"]["path"], c["gf"]["sha256"], "NATIVE_RESULTS gf sha256")
            rs = reg(f"{ds}/{m}/raw", c["raw"]["path"], c["raw"]["sha256"], "NATIVE_RESULTS raw sha256")
            reg(f"{ds}/{m}/gf_meta", c["gf_meta"]["path"], c["gf_meta"]["sha256"], "NATIVE_RESULTS gf_meta sha256")
            reg(f"{ds}/{m}/raw_meta", c["raw_meta"]["path"], c["raw_meta"]["sha256"], "NATIVE_RESULTS raw_meta sha256")
            gmeta, rmeta = json.load(open(c["gf_meta"]["path"])), json.load(open(c["raw_meta"]["path"]))
            nz = np.load(c["gf"]["path"])
            G["native"][m] = {"gf_source_is_raw": gmeta["source_sha256"] == rs, "raw_meta_binds_raw": rmeta["npz_sha256"] == rs,
                              "raw_meta_method_dataset": rmeta["method"] == m and rmeta["dataset"] == DSN[ds],
                              "population_equal_current": same_pop(nz, False), "codes_ok": code_ok(nz["q_dna"], nz["g_dna"], ds)}
            rows.append((m, lab_fig, "dna", nz["q_dna"].astype(np.int8), nz["g_dna"].astype(np.int8),
                         {"label": lab_rec, "estar_epoch_file": rmeta["epoch_file"], "best_epoch": rmeta["best_epoch"],
                          "checkpoint_sha256": rmeta["checkpoint_sha256"], "lane": NRES["cells"][f"{m}:{DSN[ds]}"]["lane"]}))
        # -- stored top-10 lists of the baselines for all 4 fig3 queries (same codes + same tie permutation)
        bymk = {r[0]: r for r in rows}
        G["b2_top10_equal_fig3d"] = {m: all([int(x) for x in M.ranked(bymk[f"{m}-B2"][3][e["q_index"]], bymk[f"{m}-B2"][4], perm_rank, 10)[0]]
                                            == e[f"{m}-B2"]["top"] for e in F3D[m]["datasets"][ds]["top10"]) for m in ORDER}
        G["native_top10_equal_fig3n"] = {m: all([int(x) for x in M.ranked(bymk[m][3][e["q_index"]], bymk[m][4], perm_rank, 10)[0]] == e[m]["top"]
                                                for e in F3N["datasets"][ds]["top10"]) for m, *_ in NATIVE}
        # -- mean P@10 (eligible / all labelled) + positive control vs fig3d / fig3n
        anyq = np.flatnonzero(lab[0].any(1)); P = {}; pd10 = {}
        for key, _, _, qc, gc, _ in rows:
            P[key] = {"eligible": mean_p10(qc, gc, lab, perm_rank, elig), "all_labelled": mean_p10(qc, gc, lab, perm_rank, anyq)}
            D = (qc[:, None, :] != gc[None, :, :]).sum(-1); pd10[key] = float((np.sort(D, 1)[:, 9] == 0).mean())
        pc = {}
        for pop in ("eligible", "all_labelled"):
            for m in ORDER:
                ref = F3D[m]["datasets"][ds]["mean_P10"]
                pc[f"CURRENT_vs_fig3d_{m}/{pop}"] = P["CURRENT"][pop] == ref["CURRENT"][pop]
                pc[f"{m}-B2_vs_fig3d/{pop}"] = P[f"{m}-B2"][pop] == ref[f"{m}-B2"][pop]
            ref = F3N["datasets"][ds]["mean_P10_single_permutation"]
            pc[f"CURRENT_vs_fig3n/{pop}"] = P["CURRENT"][pop] == ref["CURRENT"][pop]
            for m, *_ in NATIVE:
                pc[f"{m}_vs_fig3n/{pop}"] = P[m][pop] == ref[m][pop]
        G["positive_control_P10"] = pc
        R[ds] = {"Q": [int(x) for x in Q], "elig_n": int(len(elig)), "rows": rows, "P": P, "pd10": pd10, "perm_rank": perm_rank,
                 "z": z, "lab": lab}

    def flat(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, f"{pre}{k}/")
            else:
                yield f"{pre}{k}", v
    failed = [k for k, v in flat(gates) if v is not True] + problems
    # -- query rule (decided from row counts only, before rendering)
    fams = {"binary": ["CPD+RO", "CURRENT"] + [f"{m}-B2" for m in ORDER], "dna": ["CPD+RO", "CURRENT"] + [m for m, *_ in NATIVE]}
    qrule = {}
    for fam, keys in fams.items():
        n_all = 4 * len(keys)
        qrule[fam] = {"rows_per_query": len(keys), "rows_per_block_if_all_4_queries": n_all, "max_rows_per_block": MAX_ROWS_PER_BLOCK,
                      "rule": "first query of the replayed fig3 sequence" if n_all > MAX_ROWS_PER_BLOCK else "all 4 fig3 queries",
                      "query_indices": {ds: (R[ds]["Q"][:1] if n_all > MAX_ROWS_PER_BLOCK else R[ds]["Q"]) for ds in R}}
    rec = {"tool": "stageVIZ/fig3ro.py", "script_path": me, "script_sha256": me_sha, "started": t0, "split": "validation",
           "population": "SR attempt-2 validation queries vs opt_train gallery (COCO 1000/9000, NUS 1050/9450); final GF 15-nt DNA; nucleotide Hamming",
           "reading": "illustrative, not a confirmatory result",
           "query_selection": {"source": "make_figs.py RNG (seed %d) replayed step by step as fig3b.py: 4 random eligible validation queries per dataset "
                                         "(COCO: O, A and L all observed; NUS: >= 1 object and >= 1 scene label); one fixed gallery tie permutation" % M.SEED,
                               "fig3_queries": {ds: R[ds]["Q"] for ds in R}, "rule_fixed_before_rendering": qrule},
           "excluded_rows": {"koike2024": "supervised (train labels) - excluded by user decision", "koike2026": "supervised (train labels) - excluded by user decision"},
           "process_note": "layout-only draft renders of this script were written to the session scratchpad before this run (margins / caption "
                           "wrap only); the query rule, rows, codes and P@10 code were fixed in code before any render and were not changed",
           "guard_probe": probe, "gates": gates, "input_problems": problems, "failed_gates": failed, "inputs": inputs}
    if failed:
        json.dump(rec, open(os.path.join(out, "FIG3RO_RECORD.FAILED.json"), "x"), indent=1, default=str)
        print("GATES FAILED:", failed, flush=True); return 3

    # -- render
    def endpoints_text(fam):
        if fam == "binary":
            ep = ", ".join(f"{m} {next(r[5]['estar_epoch_file'] for r in R['coco']['rows'] if r[0] == m + '-B2')[6:9]}/"
                           f"{next(r[5]['estar_epoch_file'] for r in R['nus']['rows'] if r[0] == m + '-B2')[6:9]}" for m in ORDER)
            return ("B2 baselines = NDB binary rerun, seed 42, trained as 30-bit binary, stage-1 E* by raw validation mAP "
                    f"(E* checkpoint epoch_NNN, COCO/NUS: {ep}), 30 bits -> 15 bases -> the identical global-first projection; trained without captions.")
        ep = "; ".join(f"{lab_rec} {next(r[5]['estar_epoch_file'] for r in R['coco']['rows'] if r[0] == m)[6:9]}/"
                       f"{next(r[5]['estar_epoch_file'] for r in R['nus']['rows'] if r[0] == m)[6:9]}" for m, lab_rec, _ in NATIVE)
        return ("Native-DNA predecessors: unsupervised (U0-FD: no labels in the objective), seed 42, stage-1 E* validation codes "
                f"(E* checkpoint epoch_NNN, COCO/NUS: {ep}) -> the same global-first projection; PRIMO-15 = frozen 80-nt predictor at 15 nt, "
                "diagnostic only; trained without captions. Supervised Koike rows are excluded (user decision).")

    pngs = {}
    for fam, fname, head in (("binary", "fig3ro_binary_B2_coco_nus.png", "CPD+RO vs CURRENT vs the 9 binary-rerun (B2) baselines"),
                             ("dna", "fig3ro_dna_native_coco_nus.png", "CPD+RO vs CURRENT vs the unsupervised native-DNA predecessors")):
        keys = fams[fam]; qi_by_ds = qrule[fam]["query_indices"]; nq_show = len(qi_by_ds["coco"])
        nrow = len(keys) * nq_show; rh = 1.95
        mp = " | ".join(f"{ds.upper()} (n = {R[ds]['elig_n']}): " + "; ".join(f"{(dict((r[0], r[1]) for r in R[ds]['rows'])[k]).replace(chr(10), ' ')} "
                                                                             f"{R[ds]['P'][k]['eligible']['mean']:.3f}" for k in keys) for ds in ("coco", "nus"))
        qtxt = ("Query rule (fixed before rendering): 4 fig3 queries x %d rows = %d rows per block > %d, so only the FIRST query of the replayed fig3 "
                "sequence is drawn per dataset (COCO q%d, NUS q%d)." % (len(keys), 4 * len(keys), MAX_ROWS_PER_BLOCK, qi_by_ds["coco"][0], qi_by_ds["nus"][0])
                if nq_show == 1 else "All 4 fig3 queries drawn.")
        cap = (f"{head}. VALIDATION split (queries = validation rows, gallery = opt_train rows; COCO 1000/9000, NUS 1050/9450). "
               f"Illustrative, not a confirmatory result. Whole 15-nt global-first DNA codes, top-10 by nucleotide Hamming d (under each image); ties broken by "
               f"ONE fixed gallery permutation (seed {M.SEED}), same queries and permutation as fig3 / fig3d / fig3n. {qtxt} "
               f"Endpoints: CPD+RO = seed 42, epoch e059 (COCO and NUS); CURRENT = seed 42, P endpoint COCO e044 / NUS e009 (a different endpoint from "
               f"CPD+RO); both label-free but trained with caption text. {endpoints_text(fam)} Border: green = shares >= 1 label with the query, red = none, "
               f"grey = not judged. Images: remote copy, centre-cropped to a square for display. Row label: P@10 of the shown query, then the mean P@10 "
               f"(single permutation, >= 1 shared label) over all eligible queries. Mean P@10 over all eligible queries: {mp}.")
        cap_lines = textwrap.wrap(cap, 245); cap_h = 0.16 * len(cap_lines) + 0.3
        blk_h = nrow * rh + 0.45 + 0.5
        fig = plt.figure(figsize=(11 * 1.45 + 0.9, cap_h + 2 * blk_h))
        sfs = fig.subfigures(3, 1, height_ratios=[cap_h, blk_h, blk_h])
        sfs[0].text(0.01, 0.95, "\n".join(cap_lines), fontsize=8.2, va="top", ha="left", family="DejaVu Sans")
        for b_i, ds in enumerate(("coco", "nus")):
            sf = sfs[b_i + 1]; RR = R[ds]; z = RR["z"]; lab = RR["lab"]; by = {r[0]: r for r in RR["rows"]}
            axs = sf.subplots(nrow, 11, squeeze=False)
            sf.subplots_adjust(left=0.075, right=0.995, top=1 - 0.45 / blk_h, bottom=0.5 / blk_h, wspace=0.05, hspace=0.62)
            sf.suptitle(f"{ds.upper()} ({DSN[ds]}) validation, fig3 query #1 (q_index {qi_by_ds[ds][0]})" if nq_show == 1 else f"{ds.upper()} validation",
                        fontsize=10, fontweight="bold", y=1 - 0.12 / blk_h, va="top")
            for k, qi in enumerate(qi_by_ds[ds]):
                for j, key in enumerate(keys):
                    _, label, _, qc, gc, _ = by[key]
                    top, dist = M.ranked(qc[qi], gc, RR["perm_rank"], 10); rv = M.relevant(lab, qi, top)
                    p10 = np.mean([x for x in rv if x is not None]) if any(x is not None for x in rv) else float("nan")
                    a_ = axs[len(keys) * k + j, 0]; a_.imshow(M.img(ds, z["q_paths"][qi])); a_.set_xticks([]); a_.set_yticks([])
                    M.border(a_, "#2166ac")
                    lab_lines = label.replace("CURRENT (P:", "CURRENT\n(P:") if key == "CURRENT" else label
                    a_.set_ylabel(f"{lab_lines}\nP@10 (this q) {p10:.1f}\nmean {RR['P'][key]['eligible']['mean']:.3f} (n={RR['elig_n']})",
                                  fontsize=6.8, labelpad=3)
                    a_.set_xlabel("query\n" + ", ".join(M.words(lab[0][qi], lab[2])), fontsize=5.5, labelpad=1)
                    for c, (g, dd, rr) in enumerate(zip(top, dist, rv)):
                        a2 = axs[len(keys) * k + j, c + 1]; a2.imshow(M.img(ds, z["g_paths"][g])); a2.set_xticks([]); a2.set_yticks([])
                        M.border(a2, M.COL[rr], 4)
                        a2.set_xlabel(f"d={dd}\n" + ", ".join(M.words(lab[1][g], lab[2], 2)), fontsize=6, labelpad=1)
                    RR.setdefault("shown", {}).setdefault(fam, []).append({"q_index": int(qi), "row": key, "top": [int(x) for x in top],
                                                                         "dist": [int(x) for x in dist], "relevant": rv, "P10": float(p10)})
        pth = os.path.join(out, fname); fig.savefig(pth, dpi=110); plt.close(fig)
        pngs[fam] = {"path": pth, "sha256": sha(pth), "rows_per_block": [by_k for by_k in keys],
                     "row_labels": {k: dict((r[0], r[1].replace(chr(10), " ")) for r in R["coco"]["rows"])[k] for k in keys}, "caption": cap}
        print(fam, pth, pngs[fam]["sha256"], flush=True)

    rec["pngs"] = pngs
    rec["P10"] = {ds: {k: R[ds]["P"][k] for k in R[ds]["P"]} for ds in R}
    rec["P_d10_eq_0_all_queries"] = {ds: R[ds]["pd10"] for ds in R}
    rec["row_meta"] = {ds: {r[0]: r[5] for r in R[ds]["rows"]} for ds in R}
    rec["shown_top10"] = {ds: R[ds].get("shown", {}) for ds in R}
    rec["missing_images"] = sorted(set(M.MISSING))
    imgs = [p for p in OPENED if p.startswith("/home/yschoi/remote_data_ailab/")]
    data = sorted({p for p in OPENED if not p.startswith("/home/yschoi/remote_data_ailab/") and not p.endswith((".py", ".pyc", ".so"))
                   and not p.startswith(sys.prefix) and "site-packages" not in p and not p.startswith(out) and os.path.isfile(p)})
    rec["opened_files"] = {"images_from_remote_copy": len(set(imgs)), "image_roots": sorted({p.split("/images/")[0] for p in imgs}),
                           "non_image_data_files": {p: sha(p) for p in data},
                           "forbidden_patterns_guarded": list(FORBIDDEN) + ["*" + e for e in FORBIDDEN_EXT]}
    rec["script_sha256_end"] = sha(me); rec["script_unchanged_during_run"] = rec["script_sha256_end"] == me_sha
    rec["finished"] = now()
    json.dump(rec, open(os.path.join(out, "FIG3RO_RECORD.json"), "x"), indent=1, default=str)
    print(json.dumps({ds: {k: round(v["eligible"]["mean"], 4) for k, v in rec["P10"][ds].items()} for ds in R}, indent=0))
    return 0 if rec["script_unchanged_during_run"] else 4


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
