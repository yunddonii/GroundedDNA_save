"""NDB scorer (2026-12-02; written and fixed BEFORE any full-run value was read). Spec: stageNDB/SCORING_SPEC.md.

Validation population only (validation queries vs opt_train gallery; no official test split). Re-scoring of stored arrays:
no model, no checkpoint forward. Reads the lanes' own records, refuses what is not clean, and scores per cell:
  * RAW E* value  = best_val_base_mAP_at_R of the cell's selection JSON: the baseline evaluator's STABLE-SORT AP@R on the raw
                    15-base codes (no projection) -- the selection value, reported as such;
  * GF mAP@R      = tie-aware AP@R (sr_metrics.tie_ap_at_r, R 5000, label relevance = >= 1 shared label) on the final
                    global-first-projected codes (separate column; queries without a relevant gallery item excluded);
  * tie statistics on the final GF code (stageCOL/col_ties.stats, unchanged): P(d10 = 0) (= share of queries with >= 10
    gallery items at distance 0), distinct gallery code rate, P(>= 1 shared label | d = 0) and the other col_ties fields;
  * projection edits (mean edited bases per code, recomputed from raw vs GF codes and checked against the GF sidecar);
  * COCO only: Stage CS s@10 (stageCS/cs_score.s_at_k, embeddings caption_emb_mpnet.npz 4a0f1353, the CS G1 population
    check) and SR A-layer AP per axis O / O-p / A / L with the whole 15-nt code ranking (srb_score.a_layer, axis truths of
    sr_axes.build_axes; adapter: the stageSR rows of the CURRENT s42 template are attached after an in-order path check).
Comparisons: quaternary - binary-rerun per method and dataset (paired query bootstrap, B 2000, numpy default_rng(20261202)
drawn afresh per comparison, percentile 95 % interval, unadjusted) on per-query GF AP@R and COCO per-query s@10;
binary-rerun vs the stored seed-42 E* codes (bits -> pack -> the same GF; descriptive drift); each arm vs CURRENT s42 and
CPD s42 stored final codes (descriptive only).
Positive controls (any failure -> exit 3, only OUT.FAILED.json written): stored CURRENT / CPD tie mAP@R == SRB-DNA / NF-DNA
records; tie statistics of CURRENT / CPD / the 27 stored E* GF codes == COL_TIES_20261202.json; COCO s@10 of CURRENT / CPD /
stored E* == CS_RESULTS_20261202.json; CURRENT / CPD A-layer AP (through the same adapter) == SRB_DNA_s42.json.
Usage: ndb_score.py --lane-roots ROOT [ROOT ...] [--out-prefix PREFIX]   (refuses to overwrite; CPU only)
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
REPO = "/home/yschoi/gdna_textdiag"
for _p in (f"{TD}/stageCOL", f"{TD}/stageCS", f"{TD}/stageSR", f"{TD}/stageSR/baseline", f"{TD}/stageRA", REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import sr_metrics as SM  # noqa: E402
import sr_axes as AX  # noqa: E402
import sr_data as SD  # noqa: E402
import srb_score as SB  # noqa: E402
import cs_score as CS  # noqa: E402
import col_ties as CT  # noqa: E402
from slot_aware_projection import gf_batch_project_to_valid, GLOBAL_FIRST_POLICY  # noqa: E402
from dna_utils.bio_constraints import is_valid_batch  # noqa: E402

METHODS = [("bihalf", "bihalf"), ("cibhash", "cibhash"), ("cimon", "cimon"), ("crovca", "crovca"),
           ("greedyhash", "greedyhash"), ("hhch", "hhch"), ("mls3rduh", "mls3rduh"), ("oh", "oh"),
           ("sdc-paper", "sdc_paper")]
LABEL = {"bihalf": "adaptation (balanced 4-way Hungarian, rotated quotas)", "cibhash": "analogue",
         "cimon": "adaptation (T(S) + kappa 3/2; neutral -1/2)", "crovca": "adaptation (MCR b = 45)",
         "greedyhash": "analogue (per-position cubic)", "hhch": "analogue", "mls3rduh": "adaptation (T(S) + kappa 3/2; neutral -1/2)",
         "oh": "analogue", "sdc_paper": "adaptation (calibration in 45 dims)"}
DATASETS = {"MSCOCO": "coco", "NUSWIDE": "nus", "Flickr25k": "flickr"}
ARMS = {"binary": "B2", "quaternary": "Q4"}
N_POP = {"coco": (1000, 9000), "nus": (1050, 9450), "flickr": (500, 4500)}
R_CUT, B, BOOT_SEED = 5000, 2000, 20261202
A2 = f"{TD}/stageSR/out/codes_attempt2_20261125"
STORED = {"coco": f"{TD}/stageSR/baseline/out_s42/extract14", "nus": f"{TD}/stageSR/baseline/dna_nf/out_20261129/extract/nus",
          "flickr": f"{TD}/stageSR/baseline/dna_nf/out_20261129/extract/flickr"}
EMB = f"{TD}/stageCS/out/caption_emb_mpnet.npz"
EMB_SHA_PREFIX = "4a0f1353"
COCO_CACHE = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"
CTRL = {"srb_dna": f"{TD}/stageSR/baseline/dna/out_20261129/SRB_DNA_s42.json",
        "nf_dna": f"{TD}/stageSR/baseline/dna_nf/out_20261129/score/NF_DNA_{{ds}}_s42.json",
        "col_ties": f"{TD}/stageCOL/out/COL_TIES_20261202.json",
        "cs": f"{TD}/stageCS/out/CS_RESULTS_20261202.json"}
SPEC = f"{TD}/stageNDB/SCORING_SPEC.md"
SCORING_MANIFEST = f"{TD}/stageNDB/SCORING_MANIFEST.json"
METHOD_OF = {"sdc-paper": "sdc"}          # driver variant -> trainer / selector method name (identity otherwise)
A_AXES = ("O", "O-p", "A", "L")
STATUS_RC = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \S+ (\S+) rc=(\S+)$")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tag_of(variant, dataset, arm):
    return f"{variant.replace('-', '_')}{'_q4' if arm == 'quaternary' else ''}_{dataset.lower()}"


def canon(paths, ds):
    return SB.SC.canonical_paths(paths, SD.DS_ROOT[ds])


# ---------------------------------------------------------------- lanes
def read_lanes(roots):
    lanes, records = [], {}
    for root in roots:
        root = os.path.realpath(root)
        st_p, js_p = os.path.join(root, "logs", "lane.status"), os.path.join(root, "logs", "lane_selection.jsonl")
        info = {"root": root, "status": st_p, "jsonl": js_p}
        if not (os.path.isfile(st_p) and os.path.isfile(js_p)):
            info.update({"eligible": False, "reason": "lane.status or lane_selection.jsonl missing"}); lanes.append(info); continue
        lines = open(st_p).read().splitlines()
        info["status_sha256"], info["jsonl_sha256"] = sha(st_p), sha(js_p)
        problems = []
        if not any("exec_manifest_start=OK" in ln for ln in lines):
            problems.append("no exec_manifest_start=OK")
        if not any("exec_manifest_end=OK" in ln for ln in lines):
            problems.append("no exec_manifest_end=OK")
        if any("INELIGIBLE" in ln or "MISMATCH" in ln for ln in lines):
            problems.append("status says INELIGIBLE / MISMATCH")
        if not any(" lane done rc=" in ln for ln in lines):
            problems.append("no 'lane done' line")
        info["eligible"] = not problems
        info["reason"] = "; ".join(problems) if problems else None
        info["status_tail"] = lines[-4:]
        status_rc = {}
        for ln in lines:
            m = STATUS_RC.match(ln)
            if m:
                status_rc.setdefault(m.group(1), []).append(m.group(2))
        for ln in open(js_p).read().splitlines():
            if ln.strip():
                rec = json.loads(ln)
                records.setdefault(rec["cell"], []).append({"lane": root, "rec": rec, "lane_eligible": info["eligible"],
                                                             "lane_reason": info["reason"], "status_rc": status_rc.get(rec["cell"], [])})
        lanes.append(info)
    return lanes, records


def classify(records):
    expected = [f"{v}:{d}:{a}" for v, _ in METHODS for d in DATASETS for a in ARMS]
    accepted, refused = {}, {}
    for cell, recs in records.items():
        parts = cell.split(":")
        if len(parts) != 3 or cell not in expected:
            refused[cell] = "not an expected NDB cell id"; continue
        if len(recs) != 1:
            refused[cell] = f"{len(recs)} records across lanes (ambiguous)"; continue
        r = recs[0]; rec = r["rec"]
        if not r["lane_eligible"]:
            refused[cell] = f"lane ineligible: {r['lane_reason']}"; continue
        if rec.get("rc") != 0 or r["status_rc"] != ["0"]:
            refused[cell] = f"rc != 0 (jsonl rc {rec.get('rc')!r}, status rc {r['status_rc']})"; continue
        sel = rec.get("selection_json")
        if not sel or not os.path.isfile(sel) or not os.path.realpath(sel).startswith(r["lane"] + "/"):
            refused[cell] = "selection JSON missing or outside its lane root"; continue
        variant, dataset, arm = parts
        tag = tag_of(variant, dataset, arm)
        files = {k: os.path.join(r["lane"], "codes", f"{tag}_s42{suf}") for k, suf in
                 (("raw", ".npz"), ("raw_meta", ".json"), ("gf", "_gf.npz"), ("gf_meta", "_gf.json"))}
        miss = [k for k, p in files.items() if not os.path.isfile(p)]
        if miss:
            refused[cell] = f"code files missing: {miss}"; continue
        accepted[cell] = {"lane": r["lane"], "selection_json": sel, "files": files, "variant": variant, "dataset": dataset,
                          "arm": arm, "tag": tag}
    missing = [c for c in expected if c not in records]
    return expected, accepted, refused, missing


# ---------------------------------------------------------------- per-dataset context
class Ctx:
    def __init__(self, ds, axes=None, emb=None):
        self.ds = ds
        self.t = np.load(f"{A2}/CURRENT_{ds}_s42.npz")
        self.qp, self.gp = canon(self.t["q_paths"], ds), canon(self.t["g_paths"], ds)
        self.ql, self.gl = self.t["q_labels"].astype(np.int8), self.t["g_labels"].astype(np.int8)
        assert (len(self.qp), len(self.gp)) == N_POP[ds]
        self.rel = SM.legacy_label_relevance(self.ql, self.gl)
        self.axes, self.S = axes, None
        if ds == "coco":
            E = np.load(emb)
            M = E["mean_emb"].astype(np.float64)
            self.S = M[:N_POP[ds][0]] @ M[N_POP[ds][0]:].T
            ids = json.load(open(os.path.join(COCO_CACHE, "image_ids.json")))
            qp_cs, gp_cs = [CS.rel(p) for p in self.t["q_paths"]], [CS.rel(p) for p in self.t["g_paths"]]
            self.g1_base = (len(qp_cs) == 1000 and len(gp_cs) == 9000 and not (set(qp_cs) & set(gp_cs))
                            and list(E["paths"]) == qp_cs + gp_cs
                            and [ids[r] for r in self.t["q_rows"]] == qp_cs and [ids[r] for r in self.t["g_rows"]] == gp_cs)
            self.qp_cs, self.gp_cs = qp_cs, gp_cs

    def check_population(self, q_paths, g_paths, q_labels, g_labels, name):
        problems = []
        if canon(q_paths, self.ds) != self.qp or canon(g_paths, self.ds) != self.gp:
            problems.append(f"{name}: paths differ from the SR roster (order or membership)")
        if not (np.array_equal(np.asarray(q_labels).astype(np.int8), self.ql) and np.array_equal(np.asarray(g_labels).astype(np.int8), self.gl)):
            problems.append(f"{name}: labels differ from the SR roster")
        if self.ds == "coco":   # the CS G1 check, with cs_score.rel (absolute or train.txt-form paths)
            if not (self.g1_base and [CS.rel(str(p)) for p in q_paths] == self.qp_cs
                    and [CS.rel(str(p)) for p in g_paths] == self.gp_cs):
                problems.append(f"{name}: CS G1 population check failed")
        return problems


def a_layer_flat(ctx, qc, gc, q_paths, g_paths, name):
    """SR A layer with the whole 15-nt code (no slot reading). Adapter: our npz has no stageSR rows, so the CURRENT s42
    template rows are attached after check_population proved the same paths in the same order; check_internal re-checks."""
    z = {"q_paths": np.asarray(q_paths), "g_paths": np.asarray(g_paths), "q_rows": ctx.t["q_rows"], "g_rows": ctx.t["g_rows"]}
    q, g = SB.SC.check_internal(z, ctx.axes["_paths"], SD.DS_ROOT["coco"], name)
    if not np.array_equal(ctx.ql, ctx.axes["_labels"][q].astype(np.int8)):
        raise SystemExit(f"{name}: query labels misaligned with the SR axes")
    a, _ = SB.a_layer("coco", ctx.axes, q, g, SM.hamming(qc, gc))
    return {k: {kk: a["A"][k][kk] for kk in ("ap", "ap_n", "p10", "p100") if kk in a["A"][k]} for k in A_AXES}


def score_codes(ctx, qc, gc, q_paths, g_paths, name):
    D = SM.hamming(qc, gc)
    ap = np.full(len(qc), np.nan)
    for i in range(len(qc)):
        v = SM.tie_ap_at_r(D[i], ctx.rel[i], None, R=R_CUT)[0]
        if v is not None:
            ap[i] = v
    row = {"gf_tie_mAP_at_R": float(np.nanmean(ap)), "gf_tie_n_query": int(np.isfinite(ap).sum()),
           "ties": CT.stats(qc, gc, ctx.ql, ctx.gl)}
    per = {"ap": ap, "s10": None}
    if ctx.ds == "coco":
        s10 = CS.s_at_k(D, ctx.S, 10)
        row["s@10"] = float(s10.mean()); per["s10"] = s10
        row["A"] = a_layer_flat(ctx, qc, gc, q_paths, g_paths, name)
    return row, per


def int_array(z, key, n_rows, problems, name):
    """The array as stored: integer dtype, shape [n_rows, 15], every value in 0..3 -- checked BEFORE any cast
    (a float 0.9 or an integer 256 must not become a valid base through astype)."""
    a = np.asarray(z[key])
    if not np.issubdtype(a.dtype, np.integer):
        problems.append(f"{name}: {key} dtype {a.dtype} is not integer"); return None
    if a.shape != (n_rows, 15):
        problems.append(f"{name}: {key} shape {a.shape} != ({n_rows}, 15)"); return None
    if a.size and (int(a.min()) < 0 or int(a.max()) > 3):
        problems.append(f"{name}: {key} values outside 0..3 (min {int(a.min())}, max {int(a.max())})"); return None
    return a.astype(np.int8)


def check_cell(c, ctx):
    """Input-link and array checks of one accepted cell. Returns (data or None, problems). Metadata only: no
    checkpoint is opened."""
    errs, ds, cell = [], ctx.ds, f"{c['variant']}:{c['dataset']}:{c['arm']}"
    sel = json.load(open(c["selection_json"]))
    rmeta, gmeta = json.load(open(c["files"]["raw_meta"])), json.load(open(c["files"]["gf_meta"]))
    raw_sha = sha(c["files"]["raw"])
    if rmeta.get("npz_sha256") != raw_sha:
        errs.append("RAW npz bytes != the extractor sidecar's npz_sha256")
    if gmeta.get("source_sha256") != raw_sha:
        errs.append("GF file was not built from this raw code file")
    method = METHOD_OF.get(c["variant"], c["variant"])
    if sel.get("method") != method or rmeta.get("method") != method:
        errs.append(f"method mismatch (cell {method}, selection {sel.get('method')}, raw {rmeta.get('method')})")
    if sel.get("dataset") != c["dataset"] or rmeta.get("dataset") != c["dataset"]:
        errs.append(f"dataset mismatch (cell {c['dataset']}, selection {sel.get('dataset')}, raw {rmeta.get('dataset')})")
    if rmeta.get("code_alphabet") != c["arm"]:
        errs.append(f"code_alphabet {rmeta.get('code_alphabet')} != arm {c['arm']}")
    tags = {e.get("code_alphabet") for e in sel.get("per_epoch_val", {}).values()}
    if tags != ({"quaternary"} if c["arm"] == "quaternary" else {None}):
        errs.append(f"selection per-epoch alphabet tags {sorted(map(str, tags))} do not match arm {c['arm']}")
    if not os.path.basename(os.path.dirname(c["selection_json"])).startswith(f"{c['tag']}_30b_P0s1_seed42_p"):
        errs.append("selection JSON trial directory does not carry this cell's tag")
    ck = sel.get("selected_stage1_checkpoint", {})
    best = sel.get("best_epoch")
    epoch_file = f"epoch_{int(best):03d}.pth" if isinstance(best, int) else None
    if rmeta.get("epoch_file") != epoch_file or os.path.basename(str(ck.get("path"))) != epoch_file:
        errs.append(f"selected epoch mismatch (selection best_epoch {best}, raw {rmeta.get('epoch_file')}, checkpoint {ck.get('path')})")
    if rmeta.get("checkpoint_sha256") != ck.get("sha256"):
        errs.append("codes were not extracted from the selected E* checkpoint (sha256)")
    ck_real = os.path.realpath(str(ck.get("path")))
    if os.path.realpath(str(rmeta.get("checkpoint"))) != ck_real or not ck_real.startswith(c["lane"] + "/"):
        errs.append("checkpoint realpath differs between selection and raw metadata, or lies outside the lane root")
    raw, gfz = np.load(c["files"]["raw"]), np.load(c["files"]["gf"])
    nq, ng = N_POP[ds]
    qb, gb = int_array(raw, "q_bases", nq, errs, cell), int_array(raw, "g_bases", ng, errs, cell)
    qg, gg = int_array(gfz, "q_dna", nq, errs, cell), int_array(gfz, "g_dna", ng, errs, cell)
    if any(x is None for x in (qb, gb, qg, gg)):
        return None, errs
    errs += ctx.check_population(raw["q_paths"], raw["g_paths"], raw["q_labels"], raw["g_labels"], cell)
    if not (np.array_equal(qg, gf(qb)) and np.array_equal(gg, gf(gb))):
        errs.append("stored GF codes != global-first projection of the raw bases")
    if not (is_valid_batch(qg).all() and is_valid_batch(gg).all()):
        errs.append("GF codes not 100 % valid")
    eq, eg = (qb != qg).sum(1), (gb != gg).sum(1)
    if abs(eq.mean() - gmeta["mean_edit_query"]) > 1e-9 or abs(eg.mean() - gmeta["mean_edit_gallery"]) > 1e-9:
        errs.append("edit counts disagree with the GF sidecar")
    if errs:
        return None, errs
    return {"sel": sel, "raw": raw, "qg": qg, "gg": gg, "eq": eq, "eg": eg}, []


def load_scoring_manifest(path=None):
    """Read the manifest ONCE (at start): returns (file list kept in memory, sha256 of the manifest bytes)."""
    path = path or SCORING_MANIFEST
    if not os.path.isfile(path):
        return None, None
    return json.load(open(path))["files"], sha(path)


def verify_scoring_manifest(label, files):
    """Every file of the IN-MEMORY start list still has its recorded sha256 (the manifest file is not re-read)."""
    if not files:
        return {"check": label, "ok": False, "detail": "SCORING_MANIFEST.json missing or empty"}
    bad = [e["path"] for e in files if not os.path.isfile(e["path"]) or sha(e["path"]) != e["sha256"]]
    return {"check": label, "ok": not bad, "n_files": len(files), "mismatched_or_missing": bad}


def end_manifest_check(files, start_sha, expect_sha=None, path=None):
    """End check against the start list, plus the manifest file's own sha256 vs the start sha and --expect sha."""
    path = path or SCORING_MANIFEST
    res = verify_scoring_manifest("end", files)
    end_sha = sha(path) if os.path.isfile(path) else None
    res["manifest_sha256_end"] = end_sha
    if end_sha != start_sha or (expect_sha and end_sha != expect_sha):
        res["ok"] = False
        res["detail"] = f"manifest file sha256 at end {end_sha} != start {start_sha}" + (f" / expected {expect_sha}" if expect_sha else "")
    return res


def loaded_repo_modules():
    return sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values())
                   if isinstance(getattr(m, "__file__", None), str) and os.path.isabs(m.__file__)
                   and os.path.realpath(m.__file__).startswith(REPO + "/")})


def pack(bits):
    p = np.asarray(bits).astype(np.int8).reshape(len(bits), 15, 2)
    return (2 * p[..., 0] + p[..., 1]).astype(np.int8)


def gf(codes):
    r = gf_batch_project_to_valid(np.asarray(codes).astype(np.int8), progress=False)
    if r["n_failed"] != 0 or r["compliance_rate"] != 1.0:
        raise SystemExit("GF projection failed")
    return r["projected_codes"].astype(np.int8)


def boot(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[m]; n = int(d.size)
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, n, (B, n))].mean(1)
    lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    return {"mean": float(d.mean()), "ci95": [lo, hi], "n_query": n,
            "reading": "above 0" if lo > 0 else ("below 0" if hi < 0 else "includes 0")}


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane-roots", nargs="+", required=True)
    ap.add_argument("--out-prefix", default=os.path.join(TD, "stageNDB", "out", "NDB_RESULTS_" + time.strftime("%Y%m%d")))
    ap.add_argument("--expect-scoring-manifest-sha256", default=None,
                    help="if given, SCORING_MANIFEST.json must hash to this value")
    a = ap.parse_args(argv)
    for ext in (".json", ".md", ".FAILED.json"):
        if os.path.exists(a.out_prefix + ext):
            raise SystemExit(f"{a.out_prefix + ext} exists; nothing is overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)), exist_ok=True)
    t0 = time.time()
    man_files, man_sha = load_scoring_manifest()
    man_start = verify_scoring_manifest("start", man_files)
    if a.expect_scoring_manifest_sha256 and man_sha != a.expect_scoring_manifest_sha256:
        man_start["ok"] = False; man_start["detail"] = f"manifest sha256 {man_sha} != expected {a.expect_scoring_manifest_sha256}"
    if not man_start["ok"]:
        json.dump({"status": "SCORING_MANIFEST_FAIL_AT_START", "scoring_manifest": {"path": SCORING_MANIFEST, "sha256": man_sha,
                   "start": man_start}}, open(a.out_prefix + ".FAILED.json", "x"), indent=1)
        print(f"[ndb-score] scoring manifest check failed at start: {man_start}", flush=True)
        return 3
    lanes, records = read_lanes(a.lane_roots)
    expected, accepted, refused, missing = classify(records)
    problems, inputs = [], {}
    emb_sha = sha(EMB)
    if not emb_sha.startswith(EMB_SHA_PREFIX):
        problems.append(f"embeddings sha {emb_sha[:8]} != {EMB_SHA_PREFIX}")
    axes = AX.build_axes("coco")
    ctrl_srb, ctrl_col, ctrl_cs = json.load(open(CTRL["srb_dna"])), json.load(open(CTRL["col_ties"])), json.load(open(CTRL["cs"]))
    for k in ("srb_dna", "col_ties", "cs"):
        inputs[f"control/{k}"] = {"path": CTRL[k], "sha256": sha(CTRL[k])}
    rows, per, cells_out, stored_rows, ours_rows = {}, {}, {}, {}, {}
    for dataset, ds in DATASETS.items():
        ctx = Ctx(ds, axes=axes if ds == "coco" else None, emb=EMB if ds == "coco" else None)
        if ds == "coco" and not ctx.g1_base:
            problems.append("coco: CS G1 base check (embedding / cache row order) failed")
        ctrl_nf = None if ds == "coco" else json.load(open(CTRL["nf_dna"].format(ds=ds)))
        if ctrl_nf is not None:
            inputs[f"control/nf_dna_{ds}"] = {"path": CTRL["nf_dna"].format(ds=ds), "sha256": sha(CTRL["nf_dna"].format(ds=ds))}
        # ours: CURRENT / CPD s42 stored final codes (no re-projection)
        for nm in ("CURRENT", "CPD"):
            p = f"{A2}/{nm}_{ds}_s42.npz"; z = np.load(p); inputs[f"{ds}/{nm}_s42"] = {"path": p, "sha256": sha(p)}
            problems += ctx.check_population(z["q_paths"], z["g_paths"], z["q_labels"], z["g_labels"], f"{ds}/{nm}_s42")
            row, pq = score_codes(ctx, z["q_dna"].astype(np.int8), z["g_dna"].astype(np.int8), z["q_paths"], z["g_paths"], f"{ds}/{nm}_s42")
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
                for k in A_AXES:
                    if row["A"][k]["ap"] != ctrl_srb["models"][f"{nm}_s42"]["A"][k]["ap"]:
                        problems.append(f"coco/{nm}_s42: A/{k} AP != SRB_DNA record")
        # stored seed-42 E* codes: bits -> pack -> GF
        for variant, slug in METHODS:
            p = f"{STORED[ds]}/{slug}_estar.npz"; z = np.load(p); meta = json.load(open(p[:-4] + ".json"))
            inputs[f"{ds}/stored_{slug}"] = {"path": p, "sha256": sha(p), "epoch": meta.get("epoch")}
            problems += ctx.check_population(z["q_paths"], z["g_paths"], z["q_labels"], z["g_labels"], f"{ds}/stored_{slug}")
            qc, gc = gf(pack(z["q_bits"])), gf(pack(z["g_bits"]))
            row, pq = score_codes(ctx, qc, gc, z["q_paths"], z["g_paths"], f"{ds}/stored_{slug}")
            row["estar_epoch"] = meta.get("epoch")
            stored_rows[f"{ds}/{slug}"] = row; per[f"{ds}/stored_{slug}"] = pq
            if row["ties"] != ctrl_col["datasets"][ds]["rows"][f"{slug}_s42"]:
                problems.append(f"{ds}/stored_{slug}: tie statistics != COL_TIES record")
            if ds == "coco" and abs(row["s@10"] - ctrl_cs["rows"][f"{slug}_s42"]["s@10"]) > 1e-12:
                problems.append(f"coco/stored_{slug}: s@10 != CS_RESULTS record")
        # NDB cells of this dataset
        for cell, c in accepted.items():
            if c["dataset"] != dataset:
                continue
            try:
                data, errs = check_cell(c, ctx)
                if errs:
                    refused[cell] = "; ".join(errs); continue
                sel, raw, qg, gg, eq, eg = (data[k] for k in ("sel", "raw", "qg", "gg", "eq", "eg"))
                row, pq = score_codes(ctx, qg, gg, raw["q_paths"], raw["g_paths"], cell)
                row.update({"raw_selection_stable_sort_mAP_at_R": float(sel["best_val_base_mAP_at_R"]),
                            "best_epoch": int(sel["best_epoch"]),
                            "edits": {"mean_per_code_query": float(eq.mean()), "mean_per_code_gallery": float(eg.mean()),
                                      "share_codes_edited": float(np.r_[eq, eg].astype(bool).mean())}})
                rows[cell] = row; per[cell] = pq
                cells_out[cell] = {"lane": c["lane"], "selection_json": c["selection_json"],
                                   "selection_sha256": sha(c["selection_json"]),
                                   "files": {k: {"path": p, "sha256": sha(p)} for k, p in c["files"].items()}}
            except Exception as e:  # an unreadable cell is refused and listed, never silently skipped
                refused[cell] = f"unreadable: {type(e).__name__}: {e}"
        print(f"[ndb-score] {ds} done ({time.time() - t0:.0f} s)", flush=True)
    # comparisons
    comp_q_b, comp_b_stored, comp_ours, pairs_missing = {}, {}, {}, []
    for variant, slug in METHODS:
        for dataset, ds in DATASETS.items():
            cb, cq = f"{variant}:{dataset}:binary", f"{variant}:{dataset}:quaternary"
            key = f"{slug}|{ds}"
            if cb in rows and cq in rows:
                r = {"gf_ap": boot(per[cq]["ap"], per[cb]["ap"])}
                if ds == "coco":
                    r["s@10"] = boot(per[cq]["s10"], per[cb]["s10"])
                comp_q_b[key] = r
            else:
                pairs_missing.append({"pair": key, "binary": "ok" if cb in rows else (refused.get(cb) or "missing"),
                                      "quaternary": "ok" if cq in rows else (refused.get(cq) or "missing")})
            if cb in rows:
                st = stored_rows[f"{ds}/{slug}"]; d = per[cb]["ap"] - per[f"{ds}/stored_{slug}"]["ap"]
                comp_b_stored[key] = {"stored_estar_epoch": st["estar_epoch"], "rerun_best_epoch": rows[cb]["best_epoch"],
                                      "stored_gf_tie_mAP_at_R": st["gf_tie_mAP_at_R"], "rerun_gf_tie_mAP_at_R": rows[cb]["gf_tie_mAP_at_R"],
                                      "mean_paired_query_diff": float(np.nanmean(d))}
                if ds == "coco":
                    comp_b_stored[key].update({"stored_s@10": st["s@10"], "rerun_s@10": rows[cb]["s@10"]})
            for cell in (cb, cq):
                if cell in rows:
                    o = {}
                    for nm in ("CURRENT", "CPD"):
                        ref = ours_rows[f"{ds}/{nm}_s42"]
                        o[f"minus_{nm}_s42"] = {"gf_tie_mAP_at_R": rows[cell]["gf_tie_mAP_at_R"] - ref["gf_tie_mAP_at_R"]}
                        if ds == "coco":
                            o[f"minus_{nm}_s42"]["s@10"] = rows[cell]["s@10"] - ref["s@10"]
                            o[f"minus_{nm}_s42"]["A_ap"] = {k: rows[cell]["A"][k]["ap"] - ref["A"][k]["ap"] for k in A_AXES}
                    comp_ours[cell] = o
    per_method = {}
    for variant, slug in METHODS:
        reads = [comp_q_b[f"{slug}|{ds}"]["gf_ap"]["reading"] for ds in DATASETS.values() if f"{slug}|{ds}" in comp_q_b]
        verdict = ("none" if not reads else "quaternary higher" if all(r == "above 0" for r in reads) else
                   "quaternary lower" if all(r == "below 0" for r in reads) else "mixed")
        if len(reads) < len(DATASETS):
            verdict += f" (available {len(reads)}/{len(DATASETS)}, incomplete)"
        per_method[slug] = {"n_datasets": len(reads), "reading_gf_ap": verdict, "label": LABEL[slug]}
    man_end = end_manifest_check(man_files, man_sha, a.expect_scoring_manifest_sha256)
    listed = {e["path"] for e in man_files}
    unlisted = [p for p in loaded_repo_modules() if p not in listed]
    if not man_end["ok"]:
        problems.append(f"scoring manifest mismatch at end: {man_end}")
    if unlisted:
        problems.append(f"modules loaded from {REPO} but not in SCORING_MANIFEST.json: {unlisted}")
    out = {"label": ("NDB matched comparison (seed 42; validation queries vs opt_train gallery; exploratory, today's code on the "
                     "substitute caches, main-ineligible; not a D6 reproduction)"),
           "status": "OK" if not problems else "CONTROL_FAIL", "controls_problems": problems,
           "scorer_sha256": sha(os.path.abspath(__file__)), "scoring_spec": {"path": SPEC, "sha256": sha(SPEC) if os.path.isfile(SPEC) else None},
           "scoring_manifest": {"path": SCORING_MANIFEST, "sha256": man_sha, "start": man_start, "end": man_end,
                                "loaded_not_in_manifest": unlisted},
           "embeddings": {"path": EMB, "sha256": emb_sha}, "projection": GLOBAL_FIRST_POLICY,
           "bootstrap": {"B": B, "rng": f"numpy default_rng({BOOT_SEED}) per comparison", "interval": "percentile 95 %, unadjusted"},
           "lanes": lanes, "expected_cells": expected, "accepted_cells": sorted(rows), "refused_cells": refused,
           "missing_cells": missing, "pairs_missing": pairs_missing, "cells": cells_out, "rows": rows,
           "stored_estar_rows": stored_rows, "ours_rows": ours_rows, "inputs": inputs,
           "comparisons": {"quaternary_minus_binary": comp_q_b, "binary_rerun_vs_stored_estar": comp_b_stored,
                           "arm_vs_CURRENT_CPD": comp_ours}, "per_method": per_method,
           "seconds": round(time.time() - t0, 1)}
    if problems:
        json.dump(out, open(a.out_prefix + ".FAILED.json", "x"), indent=1, default=float)
        print("[ndb-score] CONTROL FAILURES:\n  " + "\n  ".join(problems), flush=True)
        return 3
    json.dump(out, open(a.out_prefix + ".json", "x"), indent=1, default=float)
    open(a.out_prefix + ".md", "x").write(markdown(out))
    print(f"[ndb-score] wrote {a.out_prefix}.json / .md ({out['seconds']} s); controls pass", flush=True)
    return 0


def f4(x):
    return "NA" if x is None else f"{x:.4f}"


def markdown(o):
    L = ["# NDB results — baselines retrained as 15-base codes vs binary rerun (seed 42, validation population)", "",
         o["label"] + ".", "",
         f"Scorer sha {o['scorer_sha256'][:12]}; scoring manifest sha {(o['scoring_manifest']['sha256'] or 'missing')[:12]} "
         f"(start {'OK' if o['scoring_manifest']['start']['ok'] else 'FAIL'}, end {'OK' if o['scoring_manifest']['end']['ok'] else 'FAIL'}); "
         f"scoring spec sha {(o['scoring_spec']['sha256'] or 'missing')[:12]}; embeddings "
         f"{o['embeddings']['sha256'][:8]}; bootstrap B {B}, rng {BOOT_SEED}, unadjusted; controls: {o['status']}.", "",
         f"Cells: {len(o['accepted_cells'])} accepted / {len(o['expected_cells'])} expected; refused {len(o['refused_cells'])}; "
         f"missing {len(o['missing_cells'])}.", "",
         "RAW E* = the selection value (baseline evaluator, stable-sort AP@R on raw 15-base codes, no projection). GF mAP@R = "
         "tie-aware AP@R (R 5000) on the final global-first codes; a different statistic, not the RAW value after projection.", ""]
    for dataset, ds in DATASETS.items():
        coco = ds == "coco"
        L += [f"## {dataset}", "",
              "| method | arm | E* | RAW E* (stable-sort) | GF mAP@R (tie) | P(d10=0) | distinct codes | P(shared lbl \\| d=0) | edits/code (q, g) |"
              + (" s@10 | A-layer AP O / O-p / A / L |" if coco else ""),
              "|---|---|---|---|---|---|---|---|---|" + ("---|---|" if coco else "")]
        for variant, slug in METHODS:
            for arm in ARMS:
                cell = f"{variant}:{dataset}:{arm}"
                r = o["rows"].get(cell)
                if r is None:
                    why = o["refused_cells"].get(cell, "missing")
                    L.append(f"| {slug} | {ARMS[arm]} | — | refused / missing: {why} |" + " |" * (5 + (2 if coco else 0)))
                    continue
                t = r["ties"]; e = r["edits"]
                L.append(f"| {slug} | {ARMS[arm]} | {r['best_epoch']} | {r['raw_selection_stable_sort_mAP_at_R']:.4f} | "
                         f"{r['gf_tie_mAP_at_R']:.4f} | {t['share_q_ge10_at_d0']:.3f} | {t['distinct_gallery_codes_rate']:.3f} | "
                         f"{f4(t['P_label_shared_given_d0'])} | {e['mean_per_code_query']:.2f}, {e['mean_per_code_gallery']:.2f} |"
                         + (f" {r['s@10']:.4f} | " + " / ".join(f"{r['A'][k]['ap']:.4f}" for k in A_AXES) + " |" if coco else ""))
        for nm in ("CURRENT", "CPD"):
            r = o["ours_rows"][f"{ds}/{nm}_s42"]; t = r["ties"]
            L.append(f"| {nm} s42 (stored final) | — | — | — | {r['gf_tie_mAP_at_R']:.4f} | {t['share_q_ge10_at_d0']:.3f} | "
                     f"{t['distinct_gallery_codes_rate']:.3f} | {f4(t['P_label_shared_given_d0'])} | — |"
                     + (f" {r['s@10']:.4f} | " + " / ".join(f"{r['A'][k]['ap']:.4f}" for k in A_AXES) + " |" if coco else ""))
        L.append("")
    L += ["## Quaternary − binary rerun (paired query bootstrap, 95 % interval, unadjusted)", "",
          "| method | dataset | GF AP@R diff | interval | reading | COCO s@10 diff | interval | reading |", "|---|---|---|---|---|---|---|---|"]
    for variant, slug in METHODS:
        for dataset, ds in DATASETS.items():
            c = o["comparisons"]["quaternary_minus_binary"].get(f"{slug}|{ds}")
            if c is None:
                L.append(f"| {slug} | {dataset} | pair missing | | | | | |"); continue
            g = c["gf_ap"]; s = c.get("s@10")
            L.append(f"| {slug} | {dataset} | {g['mean']:+.4f} | [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] | {g['reading']} | "
                     + (f"{s['mean']:+.4f} | [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | {s['reading']} |" if s else "— | | |"))
    L += ["", "Per method (GF AP@R; 'higher' / 'lower' only when every available dataset's interval is above / below 0):", ""]
    L += [f"- {slug}: {v['reading_gf_ap']} ({v['n_datasets']} datasets); {v['label']}" for slug, v in o["per_method"].items()]
    L += ["", "## Binary rerun vs stored seed-42 E* codes (bits -> pack -> GF; descriptive drift: cache + code version)", "",
          "| method | dataset | stored E* epoch | rerun E* | stored GF mAP@R | rerun GF mAP@R | mean paired diff |", "|---|---|---|---|---|---|---|"]
    for key, c in o["comparisons"]["binary_rerun_vs_stored_estar"].items():
        sl, ds = key.split("|")
        L.append(f"| {sl} | {ds} | {c['stored_estar_epoch']} | {c['rerun_best_epoch']} | {c['stored_gf_tie_mAP_at_R']:.4f} | "
                 f"{c['rerun_gf_tie_mAP_at_R']:.4f} | {c['mean_paired_query_diff']:+.4f} |")
    L += ["", "## Each arm vs CURRENT s42 / CPD s42 (stored final codes; descriptive only, no ranking claim)", "",
          "| cell | − CURRENT GF mAP@R | − CPD GF mAP@R | − CURRENT s@10 (COCO) | − CPD s@10 (COCO) |", "|---|---|---|---|---|"]
    for cell, c in o["comparisons"]["arm_vs_CURRENT_CPD"].items():
        L.append(f"| {cell} | {c['minus_CURRENT_s42']['gf_tie_mAP_at_R']:+.4f} | {c['minus_CPD_s42']['gf_tie_mAP_at_R']:+.4f} | "
                 f"{c['minus_CURRENT_s42']['s@10']:+.4f} | {c['minus_CPD_s42']['s@10']:+.4f} |" if "s@10" in c["minus_CURRENT_s42"]
                 else f"| {cell} | {c['minus_CURRENT_s42']['gf_tie_mAP_at_R']:+.4f} | {c['minus_CPD_s42']['gf_tie_mAP_at_R']:+.4f} | — | — |")
    L += ["", "## Refused, missing and incomplete pairs", ""]
    L += [f"- refused {c}: {why}" for c, why in sorted(o["refused_cells"].items())] or ["- refused: none"]
    L += [f"- missing (no lane record) {c}" for c in o["missing_cells"]] or ["- missing: none"]
    L += [f"- pair {p['pair']}: binary {p['binary']}; quaternary {p['quaternary']}" for p in o["pairs_missing"]] or ["- incomplete pairs: none"]
    L += ["", "Scope: one seed (42); intervals conditional on the fixed checkpoints and unadjusted for 27 + 9 comparisons; "
          "substitute caches and today's code (not a D6 reproduction); no official-test evaluation; A layer and s@10 are COCO "
          "only and read the whole 15-nt code (no slot interpretation for baselines); the CS evaluator is a proxy."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
