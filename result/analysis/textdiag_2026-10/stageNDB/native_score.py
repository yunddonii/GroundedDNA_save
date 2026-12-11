"""Native-DNA scorer (2026-12-03). Written and fixed BEFORE any native result exists. Plan: stageNDB/NATIVE_DNA_PLAN.md
(sections 2.5-2.6) with the supervision corrections of 2026-12-03. CPU only, stored arrays only (no model, no forward).

Reuses stageNDB/ndb_score.py by READ-ONLY import (that scorer and its SCORING_MANIFEST.json are not modified):
Ctx / score_codes (GF tie-aware AP@R R 5000, tie statistics, COCO caption-similarity s@10 and the whole-code SR A layer),
read_lanes, int_array, gf, boot, sha, and the scoring-manifest helpers. This file has its own manifest,
stageNDB/NATIVE_SCORING_MANIFEST.json (native_score.py, fig3n.py and every module they import from the textdiag tree).

Cells: the four native methods are a FIXED panel (bee2018 DNA24, bee2021 PRIMO, koike2024, koike2026) x MSCOCO / NUSWIDE /
Flickr25k, seed 42, read from run_native_lane.sh lane roots. A cell is accepted only if: its lane is clean (exec manifest
OK at start and end, never INELIGIBLE / MISMATCH, 'lane done'); exactly one record with rc 0; an 'imports=OK' status line;
selection JSON and audit inside the lane root; the audit is a sealed-path E* (is_estar true, no smoke horizon -- smoke
cells only with --allow-smoke-cells, which labels the whole output a DRY RUN); and every input link holds:
  audit bytes == the extractor sidecar's recorded audit sha256; raw npz bytes == sidecar npz_sha256; GF sidecar
  source_sha256 == raw npz bytes; raw sidecar checkpoint sha256 == the audit's selected E* checkpoint; the trainer's
  selection.json E* == the audit's E*; recorded recomputed raw value == the stage-1 value == the audit's value;
  integer [N, 15] codes in 0..3; paths / labels == the SR roster (CURRENT s42 template, same order; COCO also the CS G1
  check); stored GF codes == a fresh global-first projection of the raw codes, 100 % valid; edits == the GF sidecar.
koike2026: PRIMARY = author homopolymer heuristic output -> GF; SENSITIVITY = neural_raw -> GF (fixed, never swapped).
Columns per cell: RAW selection value (the trainer's stable-sort AP@R on raw codes = the E* criterion, reported as such),
GF tie-aware mAP@R (a different statistic), tie statistics incl. P(d10 = 0) (= share_q_ge10_at_d0), projection edits;
COCO only: caption-similarity s@10 and the SR A-layer AP (O / O-p / A / L) -- two different metrics, never averaged,
never pooled over datasets; whole 15-nt retrieval only (no slot reading of flat codes).
Comparisons: each cell vs CURRENT s42 and CPD s42 (paired query bootstrap B 2000 as ndb_score, descriptive only, no ranking
claim); reproduction anchor: E* / raw value vs the 2026-09-11 seed-42 stage-1 records (other cache files; descriptive).
Panels are reported separately: U0-FD (DNA24-15, PRIMO-15 diagnostic) and S (Koike, ground-truth train labels).
v3 (2026-12-03, Amendment 2 = NATIVE_AMEND2.md b00688ab): ONE fixed, exact recovery mapping (RECOVERY_MAP below), not a
latest-wins / success-wins rule. For bee2018:MSCOCO the original attempt in full/lane5 must be exactly the preserved
timeout record (jsonl rc 124 with null selection / audit / best epoch, lane-status rc ["124"], its lane passing the normal
lane checks incl. exec_manifest_end=OK); it is reported as superseded_attempts and never scored. The cell is then judged on
exactly one record in the pinned recovery root, through every unchanged check. Any other record of the cell, a changed
original, or a missing original / replacement -> refused. All other cells: unchanged (exactly one record).
Positive controls (any failure -> exit 3, only OUT.FAILED.json): CURRENT / CPD stored codes through the same functions
reproduce the SRB-DNA / NF-DNA tie mAP@R, COL_TIES statistics, CS s@10 and SRB A-layer records.

usage: native_score.py --lane-roots ROOT [ROOT ...] [--out-prefix PREFIX] [--allow-smoke-cells]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ND = os.path.dirname(os.path.abspath(__file__))
if ND not in sys.path:
    sys.path.insert(0, ND)
import ndb_score as NS  # noqa: E402  (read-only reuse)

TD = NS.TD
NATIVE_MANIFEST = os.path.join(ND, "NATIVE_SCORING_MANIFEST.json")
METHODS = [("bee2018", "DNA24-15 analytic-transfer", "U0-FD"),
           ("bee2021", "PRIMO-15 frozen-predictor length-transfer (diagnostic only)", "U0-FD"),
           ("koike2024", "Koike DATE/DAC 2024", "S"),
           ("koike2026", "Koike TCBB 2026", "S")]
LABEL = {m: (name, panel) for m, name, panel in METHODS}
PANELS = {"U0-FD": "unsupervised w.r.t. target labels; pseudo-pairs from opt_train CLIP feature distances",
          "S": "supervised: ground-truth train labels define the triplets (any shared label = positive)"}
DATASETS = NS.DATASETS                      # {"MSCOCO": "coco", "NUSWIDE": "nus", "Flickr25k": "flickr"}
EXPECTED = [f"{m}:{d}" for m, _, _ in METHODS for d in DATASETS]
ANCHOR_ROOT = ("/home/yschoi/GroundedDNA/result/final_result_for_paper__previous_20260915T204135/"
               "03_main_baselines_native_dna_15base")
RECOVERY_MAP = {   # Amendment 2 (supervision groundeddna-31): the only exception; pinned here and in NATIVE_SCORING_MANIFEST
    "bee2018:MSCOCO": {
        "old_root": "/home/yschoi/gdna_native_runs/full/lane5",
        "new_root": "/home/yschoi/gdna_native_runs/recovery/bee2018_mscoco_once_20261203",
        "old_record": {"cell": "bee2018:MSCOCO", "rc": 124, "selection_json": None, "selection_audit": None, "best_epoch": None},
        "old_status_rc": ["124"],
        "amendment": "stageNDB/NATIVE_AMEND2.md sha256 b00688ab596b5dd60405052f840c052181e27f2dee5bb6f34033f2babe37bef1",
    },
}
CURRENT_NOTE = ("CURRENT s42 = our final BIOG 15-nt codes; label-free (unsupervised w.r.t. target labels) but TRAINED WITH "
                "Qwen caption text through the text path; the native baselines saw no captions")
PRIMO_NOTE = ("PRIMO-15 = the official 80-nt NUPACK-calibrated yield predictor used frozen at 15 nt (length-transfer "
              "adaptation); not a physically validated 15-mer PRIMO")


def tag_of(method, dataset):
    return f"{method}_{dataset.lower()}"


def cell_files(lane, method, dataset):
    t = f"{lane}/codes/{tag_of(method, dataset)}_s42"
    f = {"raw": f"{t}.npz", "raw_meta": f"{t}.json", "gf": f"{t}_gf.npz", "gf_meta": f"{t}_gf.json",
         "audit": f"{t}_selection_audit.json"}
    if method == "koike2026":
        f.update({"nraw": f"{t}_nraw.npz", "nraw_meta": f"{t}_nraw.json", "nraw_gf": f"{t}_nraw_gf.npz",
                  "nraw_gf_meta": f"{t}_nraw_gf.json"})
    return f


def resolve_recovery(cell, recs, spec, lane_status_sha):
    """Amendment 2: (replacement record, superseded entry) or (None, refusal reason). Exact, no preference rule."""
    old_root, new_root = os.path.realpath(spec["old_root"]), os.path.realpath(spec["new_root"])
    old = [r for r in recs if r["lane"] == old_root]
    new = [r for r in recs if r["lane"] == new_root]
    other = sorted({r["lane"] for r in recs} - {old_root, new_root})
    if other:
        return None, f"recovery mapping: record(s) outside the pinned old / new roots: {other}"
    if len(old) != 1:
        return None, f"recovery mapping: {len(old)} records in the old root (exactly 1 preserved original required)"
    if len(new) != 1:
        return None, f"recovery mapping: {len(new)} records in the new root (exactly 1 replacement required)"
    o = old[0]
    if o["rec"] != spec["old_record"]:
        return None, f"recovery mapping: original record {o['rec']!r} != pinned {spec['old_record']!r}"
    if o["status_rc"] != spec["old_status_rc"]:
        return None, f"recovery mapping: original lane-status rc {o['status_rc']} != pinned {spec['old_status_rc']}"
    if not o["lane_eligible"]:
        return None, f"recovery mapping: original lane fails the normal lane checks: {o['lane_reason']}"
    return new[0], {"cell": cell, "lane": old_root, "record": o["rec"], "status_rc": o["status_rc"],
                    "lane_status_sha256": lane_status_sha.get(old_root), "replacement_root": new_root,
                    "amendment": spec["amendment"], "scored": False,
                    "note": "preserved original attempt (timeout rc 124, no selection); superseded by the pinned recovery"}


def classify(records, lanes, recovery_map=None):
    """recovery_map: None = the pinned RECOVERY_MAP (always, in main / fig3n); a dict only in the synthetic checks."""
    recovery_map = RECOVERY_MAP if recovery_map is None else recovery_map
    status_lines = {}
    for ln in lanes:
        if os.path.isfile(ln["status"]):
            status_lines[ln["root"]] = open(ln["status"]).read().splitlines()
    lane_status_sha = {ln["root"]: ln.get("status_sha256") for ln in lanes}
    accepted, refused = {}, {}
    for cell, recs in records.items():
        if cell not in EXPECTED:
            refused[cell] = "not an expected native cell id"; continue
        superseded = []
        if cell in recovery_map:
            replacement, info = resolve_recovery(cell, recs, recovery_map[cell], lane_status_sha)
            if replacement is None:
                refused[cell] = info; continue
            recs, superseded = [replacement], [info]
        if len(recs) != 1:
            refused[cell] = f"{len(recs)} records across lanes (ambiguous)"; continue
        r = recs[0]; rec = r["rec"]
        if not r["lane_eligible"]:
            refused[cell] = f"lane ineligible: {r['lane_reason']}"; continue
        if rec.get("rc") != 0 or r["status_rc"] != ["0"]:
            refused[cell] = f"rc != 0 (jsonl rc {rec.get('rc')!r}, status rc {r['status_rc']})"; continue
        if not any(f" {cell} imports=OK " in f"{x} " for x in status_lines.get(r["lane"], [])):
            refused[cell] = "no 'imports=OK' status line for this cell"; continue
        sel, aud = rec.get("selection_json"), rec.get("selection_audit")
        if not (sel and aud and os.path.isfile(sel) and os.path.isfile(aud)
                and os.path.realpath(sel).startswith(r["lane"] + "/") and os.path.realpath(aud).startswith(r["lane"] + "/")):
            refused[cell] = "selection JSON / audit missing or outside its lane root"; continue
        method, dataset = cell.split(":")
        files = cell_files(r["lane"], method, dataset)
        if os.path.realpath(aud) != os.path.realpath(files["audit"]):
            refused[cell] = "audit path in the record is not the cell's audit file"; continue
        miss = [k for k, p in files.items() if not os.path.isfile(p)]
        if miss:
            refused[cell] = f"code files missing: {miss}"; continue
        accepted[cell] = {"lane": r["lane"], "selection_json": sel, "files": files, "method": method, "dataset": dataset,
                          "superseded_attempts": superseded}
    missing = [c for c in EXPECTED if c not in records]
    return accepted, refused, missing


def check_pair(c, ctx, raw_key, gf_key, audit, audit_sha, errs):
    """One raw -> GF pair: sha links, arrays, roster, fresh GF equality, validity, edits."""
    f = c["files"]; ds = ctx.ds; nq, ng = NS.N_POP[ds]; name = f"{c['method']}:{c['dataset']}/{raw_key}"
    rmeta, gmeta = json.load(open(f[raw_key + "_meta"])), json.load(open(f[gf_key + "_meta"]))
    raw_sha = NS.sha(f[raw_key])
    if rmeta.get("npz_sha256") != raw_sha:
        errs.append(f"{name}: raw npz bytes != sidecar npz_sha256")
    if gmeta.get("source_sha256") != raw_sha:
        errs.append(f"{name}: GF file was not built from this raw code file")
    if (rmeta.get("selection_audit") or {}).get("sha256") != audit_sha:
        errs.append(f"{name}: extractor sidecar does not bind this audit file (sha256)")
    sel_ck = audit["audit"]["selected_stage1_checkpoint"]
    if rmeta.get("checkpoint_sha256") != sel_ck["sha256"] or \
            os.path.realpath(str(rmeta.get("checkpoint"))) != os.path.realpath(sel_ck["path"]):
        errs.append(f"{name}: codes were not extracted from the audited E* checkpoint")
    if not os.path.realpath(sel_ck["path"]).startswith(c["lane"] + "/"):
        errs.append(f"{name}: E* checkpoint lies outside the lane root")
    if rmeta.get("method") != c["method"] or rmeta.get("dataset") != c["dataset"]:
        errs.append(f"{name}: method / dataset mismatch in the sidecar")
    best = int(audit["audit"]["best_epoch_zero_based"])
    if rmeta.get("best_epoch") != best or rmeta.get("epoch_file") != f"epoch_{best:03d}.pth":
        errs.append(f"{name}: sidecar epoch != audited E*")
    if not (rmeta.get("recomputed_raw_mAP_at_R") == rmeta.get("stage1_val_raw_mAP_at_R")
            == audit["audit"]["best_val_raw_mAP_at_R"]):
        errs.append(f"{name}: recorded raw value != stage-1 value != audited value")
    raw, gfz = np.load(f[raw_key]), np.load(f[gf_key])
    qb, gb = NS.int_array(raw, "q_bases", nq, errs, name), NS.int_array(raw, "g_bases", ng, errs, name)
    qg, gg = NS.int_array(gfz, "q_dna", nq, errs, name), NS.int_array(gfz, "g_dna", ng, errs, name)
    if any(x is None for x in (qb, gb, qg, gg)):
        return None
    errs += ctx.check_population(raw["q_paths"], raw["g_paths"], raw["q_labels"], raw["g_labels"], name)
    if not (np.array_equal(qg, NS.gf(qb)) and np.array_equal(gg, NS.gf(gb))):
        errs.append(f"{name}: stored GF codes != global-first projection of the raw codes")
    if not (NS.is_valid_batch(qg).all() and NS.is_valid_batch(gg).all()):
        errs.append(f"{name}: GF codes not 100 % valid")
    eq, eg = (qb != qg).sum(1), (gb != gg).sum(1)
    if abs(eq.mean() - gmeta["mean_edit_query"]) > 1e-9 or abs(eg.mean() - gmeta["mean_edit_gallery"]) > 1e-9:
        errs.append(f"{name}: edit counts disagree with the GF sidecar")
    return {"raw": raw, "qg": qg, "gg": gg, "eq": eq, "eg": eg, "rmeta": rmeta}


def check_cell(c, ctx, allow_smoke):
    errs = []
    audit_sha = NS.sha(c["files"]["audit"])
    audit = json.load(open(c["files"]["audit"]))
    if audit.get("method") != c["method"] or audit.get("dataset") != c["dataset"]:
        errs.append("audit method / dataset mismatch")
    smoke = audit.get("smoke_horizon") is not None or audit.get("is_estar") is not True
    if smoke and not allow_smoke:
        errs.append("audit is a smoke selection (not E*); refused outside a dry run")
    if not os.path.realpath(audit.get("stage1_dir", "")).startswith(c["lane"] + "/"):
        errs.append("audited stage-1 directory lies outside the lane root")
    sel = json.load(open(c["selection_json"]))
    if sel.get("best_epoch_zero_based") != audit["audit"]["best_epoch_zero_based"] or \
            os.path.dirname(os.path.realpath(c["selection_json"])) != os.path.realpath(audit.get("stage1_dir", "")):
        errs.append("trainer selection.json does not match the audit (E* or directory)")
    pairs = {"primary": check_pair(c, ctx, "raw", "gf", audit, audit_sha, errs)}
    if c["method"] == "koike2026":
        pairs["sensitivity_neural_raw"] = check_pair(c, ctx, "nraw", "nraw_gf", audit, audit_sha, errs)
    if errs:
        return None, errs
    return {"audit": audit, "audit_sha": audit_sha, "pairs": pairs, "smoke": smoke}, []


def anchor_0911(method, dataset):
    hits = glob.glob(f"{ANCHOR_ROOT}/{method}_{dataset}_15base_seed42_*/native_p0_run_manifest.json")
    if len(hits) != 1:
        return None
    m = json.load(open(hits[0]))
    return {"best_epoch": m["selection"]["best_epoch_zero_based"], "val_raw": m["selection"]["best_val_raw_mAP_at_R"],
            "record": hits[0], "cache": m["protocol_identity"]["cache"]["cache_dir"]}


def controls(ctx, ds, ctrl, problems, inputs, per, ours_rows):
    """CURRENT / CPD s42 stored codes through the same functions == the recorded values (as ndb_score main)."""
    ctrl_srb, ctrl_col, ctrl_cs = ctrl["srb_dna"], ctrl["col_ties"], ctrl["cs"]
    ctrl_nf = None if ds == "coco" else json.load(open(NS.CTRL["nf_dna"].format(ds=ds)))
    for nm in ("CURRENT", "CPD"):
        p = f"{NS.A2}/{nm}_{ds}_s42.npz"; z = np.load(p); inputs[f"{ds}/{nm}_s42"] = {"path": p, "sha256": NS.sha(p)}
        problems += ctx.check_population(z["q_paths"], z["g_paths"], z["q_labels"], z["g_labels"], f"{ds}/{nm}_s42")
        row, pq = NS.score_codes(ctx, z["q_dna"].astype(np.int8), z["g_dna"].astype(np.int8), z["q_paths"], z["g_paths"],
                                 f"{ds}/{nm}_s42")
        ours_rows[f"{ds}/{nm}_s42"] = row; per[f"{ds}/{nm}_s42"] = pq
        rec_tie = (ctrl_srb["models"][f"{nm}_s42"]["label"]["tie_mAP_at_R"] if ds == "coco"
                   else ctrl_nf["models"][f"{nm}_{ds}_s42"]["label"]["tie_mAP_at_R"])
        if abs(row["gf_tie_mAP_at_R"] - rec_tie) > 1e-12:
            problems.append(f"{ds}/{nm}_s42: tie mAP@R {row['gf_tie_mAP_at_R']!r} != control record {rec_tie!r}")
        if row["ties"] != ctrl_col["datasets"][ds]["rows"][f"{nm}_s42"]:
            problems.append(f"{ds}/{nm}_s42: tie statistics != COL_TIES record")
        if ds == "coco":
            if abs(row["s@10"] - ctrl_cs["rows"][f"{nm}_s42"]["s@10"]) > 1e-12:
                problems.append(f"coco/{nm}_s42: s@10 != CS_RESULTS record")
            for k in NS.A_AXES:
                if row["A"][k]["ap"] != ctrl_srb["models"][f"{nm}_s42"]["A"][k]["ap"]:
                    problems.append(f"coco/{nm}_s42: A/{k} AP != SRB_DNA record")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane-roots", nargs="+", required=True)
    ap.add_argument("--out-prefix", default=os.path.join(ND, "out", "NATIVE_RESULTS_" + time.strftime("%Y%m%d")))
    ap.add_argument("--expect-scoring-manifest-sha256", default=None)
    ap.add_argument("--allow-smoke-cells", action="store_true", help="DRY RUN only: accept smoke / fixture selections")
    a = ap.parse_args(argv)
    for ext in (".json", ".md", ".FAILED.json"):
        if os.path.exists(a.out_prefix + ext):
            raise SystemExit(f"{a.out_prefix + ext} exists; nothing is overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)), exist_ok=True)
    t0 = time.time()
    man_files, man_sha = NS.load_scoring_manifest(NATIVE_MANIFEST)
    man_start = NS.verify_scoring_manifest("start", man_files)
    if a.expect_scoring_manifest_sha256 and man_sha != a.expect_scoring_manifest_sha256:
        man_start["ok"] = False; man_start["detail"] = f"manifest sha256 {man_sha} != expected"
    if not man_start["ok"]:
        json.dump({"status": "SCORING_MANIFEST_FAIL_AT_START", "manifest": NATIVE_MANIFEST, "sha256": man_sha,
                   "start": man_start}, open(a.out_prefix + ".FAILED.json", "x"), indent=1)
        print(f"[native-score] scoring manifest check failed at start: {man_start}", flush=True)
        return 3
    lanes, records = NS.read_lanes(a.lane_roots)
    accepted, refused, missing = classify(records, lanes)
    problems, inputs, per, rows, sens, ours_rows, cells_out = [], {}, {}, {}, {}, {}, {}
    emb_sha = NS.sha(NS.EMB)
    if not emb_sha.startswith(NS.EMB_SHA_PREFIX):
        problems.append(f"embeddings sha {emb_sha[:8]} != {NS.EMB_SHA_PREFIX}")
    axes = NS.AX.build_axes("coco")
    ctrl = {k: json.load(open(NS.CTRL[k])) for k in ("srb_dna", "col_ties", "cs")}
    for k in ("srb_dna", "col_ties", "cs"):
        inputs[f"control/{k}"] = {"path": NS.CTRL[k], "sha256": NS.sha(NS.CTRL[k])}
    any_smoke = False
    for dataset, ds in DATASETS.items():
        ctx = NS.Ctx(ds, axes=axes if ds == "coco" else None, emb=NS.EMB if ds == "coco" else None)
        if ds == "coco" and not ctx.g1_base:
            problems.append("coco: CS G1 base check failed")
        controls(ctx, ds, ctrl, problems, inputs, per, ours_rows)
        for cell, c in accepted.items():
            if c["dataset"] != dataset:
                continue
            try:
                data, errs = check_cell(c, ctx, a.allow_smoke_cells)
                if errs:
                    refused[cell] = "; ".join(errs); continue
                any_smoke |= data["smoke"]
                aud = data["audit"]
                for kind, d in data["pairs"].items():
                    row, pq = NS.score_codes(ctx, d["qg"], d["gg"], d["raw"]["q_paths"], d["raw"]["g_paths"], f"{cell}/{kind}")
                    row.update({"raw_selection_stable_sort_mAP_at_R": float(aud["audit"]["best_val_raw_mAP_at_R"]),
                                "best_epoch": int(aud["audit"]["best_epoch_zero_based"]),
                                "smoke_selection": data["smoke"], "code_rule": d["rmeta"]["code_rule"],
                                "edits": {"mean_per_code_query": float(d["eq"].mean()),
                                          "mean_per_code_gallery": float(d["eg"].mean()),
                                          "share_codes_edited": float(np.r_[d["eq"], d["eg"]].astype(bool).mean())}})
                    (rows if kind == "primary" else sens)[cell] = row
                    per[f"{cell}/{kind}"] = pq
                anc = anchor_0911(c["method"], c["dataset"])
                rows[cell]["anchor_20260911"] = None if anc is None else dict(
                    anc, same_best_epoch=anc["best_epoch"] == rows[cell]["best_epoch"],
                    val_raw_diff=rows[cell]["raw_selection_stable_sort_mAP_at_R"] - anc["val_raw"])
                cells_out[cell] = {"lane": c["lane"], "superseded_attempts": c["superseded_attempts"],
                                   "selection_json": {"path": c["selection_json"],
                                                                         "sha256": NS.sha(c["selection_json"])},
                                   "files": {k: {"path": p, "sha256": NS.sha(p)} for k, p in c["files"].items()}}
            except Exception as e:  # an unreadable cell is refused and listed, never silently skipped
                refused[cell] = f"unreadable: {type(e).__name__}: {e}"
        print(f"[native-score] {ds} done ({time.time() - t0:.0f} s)", flush=True)
    comp = {}
    for cell in rows:
        ds = DATASETS[cell.split(":")[1]]
        o = {}
        for nm in ("CURRENT", "CPD"):
            ref = ours_rows[f"{ds}/{nm}_s42"]
            o[f"minus_{nm}_s42"] = {"gf_tie_mAP_at_R": rows[cell]["gf_tie_mAP_at_R"] - ref["gf_tie_mAP_at_R"],
                                    "gf_ap_bootstrap": NS.boot(per[f"{cell}/primary"]["ap"], per[f"{ds}/{nm}_s42"]["ap"])}
            if ds == "coco":
                o[f"minus_{nm}_s42"]["caption_similarity_s@10"] = rows[cell]["s@10"] - ref["s@10"]
                o[f"minus_{nm}_s42"]["s@10_bootstrap"] = NS.boot(per[f"{cell}/primary"]["s10"], per[f"{ds}/{nm}_s42"]["s10"])
                o[f"minus_{nm}_s42"]["SR_A_layer_ap"] = {k: rows[cell]["A"][k]["ap"] - ref["A"][k]["ap"] for k in NS.A_AXES}
        comp[cell] = o
    man_end = NS.end_manifest_check(man_files, man_sha, a.expect_scoring_manifest_sha256, path=NATIVE_MANIFEST)
    listed = {e["path"] for e in man_files}
    unlisted = [p for p in NS.loaded_repo_modules() if p not in listed]
    if not man_end["ok"]:
        problems.append(f"scoring manifest mismatch at end: {man_end}")
    if unlisted:
        problems.append(f"modules loaded from {NS.REPO} but not in NATIVE_SCORING_MANIFEST.json: {unlisted}")
    label = ("native-DNA predecessors at 15 bases, seed 42, validation queries vs opt_train gallery; stage-1 E* only (no refit, "
             "no official test), substitute train-only caches, main_protocol_eligible false; exploratory, no ranking claim")
    if any_smoke or a.allow_smoke_cells:
        label = "DRY RUN on smoke / fixture selections -- NOT A RESULT. " + label
    out = {"label": label, "status": "OK" if not problems else "CONTROL_FAIL", "controls_problems": problems,
           "notes": {"CURRENT": CURRENT_NOTE, "PRIMO": PRIMO_NOTE, "panels": PANELS,
                     "koike2026": "primary = author HP output -> GF; sensitivity = neural_raw -> GF (fixed in advance)",
                     "metrics": ("GF mAP@R = tie-aware AP@R (R 5000) on the final GF codes; RAW = the trainer's stable-sort "
                                 "AP@R on raw codes (the E* criterion); COCO caption-similarity s@10 and SR A-layer AP are two "
                                 "different metrics, COCO only, never averaged over datasets; whole 15-nt codes, no slot "
                                 "reading; P(d10 = 0) = share_q_ge10_at_d0")},
           "scorer_sha256": NS.sha(os.path.abspath(__file__)), "ndb_score_sha256": NS.sha(NS.__file__),
           "scoring_manifest": {"path": NATIVE_MANIFEST, "sha256": man_sha, "start": man_start, "end": man_end,
                                "loaded_not_in_manifest": unlisted},
           "embeddings": {"path": NS.EMB, "sha256": emb_sha}, "projection": NS.GLOBAL_FIRST_POLICY,
           "bootstrap": {"B": NS.B, "rng": f"numpy default_rng({NS.BOOT_SEED}) per comparison", "interval": "percentile 95 %, unadjusted"},
           "lanes": lanes, "expected_cells": EXPECTED, "accepted_cells": sorted(rows), "refused_cells": refused,
           "missing_cells": missing, "cells": cells_out, "rows": rows, "koike2026_sensitivity_rows": sens,
           "superseded_attempts": [s for c in accepted.values() for s in c["superseded_attempts"]],
           "attempt_summary": {"expected_cells": len(EXPECTED), "unique_cells_accepted": len(rows),
                               "attempts_recorded": sum(len(v) for k, v in records.items() if k in EXPECTED),
                               "preserved_timeouts": sum(len(c["superseded_attempts"]) for c in accepted.values())},
           "recovery_map": RECOVERY_MAP,
           "ours_rows": ours_rows, "inputs": inputs, "comparisons_vs_ours": comp, "seconds": round(time.time() - t0, 1)}
    if problems:
        json.dump(out, open(a.out_prefix + ".FAILED.json", "x"), indent=1, default=float)
        print("[native-score] CONTROL FAILURES:\n  " + "\n  ".join(problems), flush=True)
        return 3
    json.dump(out, open(a.out_prefix + ".json", "x"), indent=1, default=float)
    open(a.out_prefix + ".md", "x").write(markdown(out))
    print(f"[native-score] wrote {a.out_prefix}.json / .md ({out['seconds']} s); controls pass", flush=True)
    return 0


def f4(x):
    return "NA" if x is None else f"{x:.4f}"


def markdown(o):
    L = ["# Native-DNA predecessors at 15 bases vs CURRENT (seed 42, validation population)", "", o["label"] + ".", "",
         f"- {o['notes']['CURRENT']}.", f"- {o['notes']['PRIMO']}.", f"- koike2026: {o['notes']['koike2026']}.",
         f"- {o['notes']['metrics']}.", "",
         f"Accepted {len(o['accepted_cells'])}/{len(o['expected_cells'])}; refused {len(o['refused_cells'])}; "
         f"missing {len(o['missing_cells'])}.", "",
         f"Attempts: {o['attempt_summary']['unique_cells_accepted']} unique cells accepted from "
         f"{o['attempt_summary']['attempts_recorded']} recorded attempts; {o['attempt_summary']['preserved_timeouts']} preserved "
         f"timeout(s), superseded and not scored (Amendment 2): " +
         ("; ".join(f"{s['cell']} in {s['lane']} (rc {s['record']['rc']}) -> replacement from {s['replacement_root']}"
                    for s in o["superseded_attempts"]) or "none") + ".", ""]
    for panel, desc in PANELS.items():
        L += [f"## Panel {panel} ({desc})", "",
              "| dataset | method | E* | RAW sel. AP@R | GF tie mAP@R | n_q | P(d10=0) | distinct gallery | edits/code q,g | GF - CURRENT [95 % CI] |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
        for dataset, ds in DATASETS.items():
            r0 = o["ours_rows"][f"{ds}/CURRENT_s42"]
            L.append(f"| {dataset} | CURRENT s42 (captions in training) | - | - | {f4(r0['gf_tie_mAP_at_R'])} | {r0['gf_tie_n_query']} | "
                     f"{f4(r0['ties']['share_q_ge10_at_d0'])} | {f4(r0['ties']['distinct_gallery_codes_rate'])} | - | - |")
            for m, name, pnl in METHODS:
                if pnl != panel:
                    continue
                cell = f"{m}:{dataset}"
                if cell not in o["rows"]:
                    why = o["refused_cells"].get(cell, "missing")
                    L.append(f"| {dataset} | {name} | - | - | not available ({why[:80]}) | | | | | |"); continue
                r = o["rows"][cell]; b = o["comparisons_vs_ours"][cell]["minus_CURRENT_s42"]["gf_ap_bootstrap"]
                L.append(f"| {dataset} | {name} | {r['best_epoch']} | {f4(r['raw_selection_stable_sort_mAP_at_R'])} | "
                         f"{f4(r['gf_tie_mAP_at_R'])} | {r['gf_tie_n_query']} | {f4(r['ties']['share_q_ge10_at_d0'])} | "
                         f"{f4(r['ties']['distinct_gallery_codes_rate'])} | {r['edits']['mean_per_code_query']:.2f}, "
                         f"{r['edits']['mean_per_code_gallery']:.2f} | {b['mean']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
                if cell in o["koike2026_sensitivity_rows"]:
                    s = o["koike2026_sensitivity_rows"][cell]
                    L.append(f"| {dataset} | {name}, sensitivity: neural_raw -> GF | {s['best_epoch']} | - | "
                             f"{f4(s['gf_tie_mAP_at_R'])} | {s['gf_tie_n_query']} | {f4(s['ties']['share_q_ge10_at_d0'])} | "
                             f"{f4(s['ties']['distinct_gallery_codes_rate'])} | | |")
        L.append("")
    L += ["## COCO only: two different metrics (never averaged, never pooled with other datasets)", ""]
    for panel_tag, panel_title in (("U0-FD", "unsupervised feature-distance predecessors (U0-FD)"), ("S", "supervised predecessors (S, train labels)")):
        L += [f"### {panel_title}", "", "| method | caption-similarity s@10 | SR A-layer AP O | O-p | A | L |", "|---|---:|---:|---:|---:|---:|"]
        for nm, label in (("CURRENT", "CURRENT s42 (captions in training)"), ("CPD", "CPD s42")):
            r = o["ours_rows"][f"coco/{nm}_s42"]
            L.append(f"| {label} | {f4(r['s@10'])} | " + " | ".join(f4(r["A"][k]["ap"]) for k in NS.A_AXES) + " |")
        for m, name, pnl in METHODS:
            if pnl != panel_tag:
                continue
            r = o["rows"].get(f"{m}:MSCOCO")
            L.append(f"| {name} [{pnl}] | " + ("not available | | | | |" if r is None else
                     f"{f4(r['s@10'])} | " + " | ".join(f4(r["A"][k]["ap"]) for k in NS.A_AXES) + " |"))
        L.append("")
    L += ["", "## Reproduction anchor (2026-09-11 seed-42 stage 1 on the /data v6prov cache; descriptive)", "",
          "| cell | E* now | E* 09-11 | RAW now | RAW 09-11 | diff |", "|---|---:|---:|---:|---:|---:|"]
    for cell, r in sorted(o["rows"].items()):
        a = r.get("anchor_20260911")
        if a:
            L.append(f"| {cell} | {r['best_epoch']} | {a['best_epoch']} | {f4(r['raw_selection_stable_sort_mAP_at_R'])} | "
                     f"{f4(a['val_raw'])} | {a['val_raw_diff']:+.6f} |")
    if o["refused_cells"]:
        L += ["", "## Refused cells", ""] + [f"- {c}: {why}" for c, why in sorted(o["refused_cells"].items())]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
