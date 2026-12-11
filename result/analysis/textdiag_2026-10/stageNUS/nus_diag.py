#!/usr/bin/env python
"""stageNUS diagnostic pass (2026-12-03). Spec: stageNUS/NUS_HYPOTHESES.md, v1 sections + "Amendment 1" (binding definitions).

Question: why CURRENT is not 1st-2nd on NUS-WIDE validation retrieval against the unsupervised binary / DNA baselines.
CPU only; STORED validation codes only (no model forward, no extraction, no training, no GPU, no official / sealed test file).
Supervised Koike rows are excluded. Nothing under /home/yschoi/gdna_textdiag is written except new files in stageNUS/.

Modes (each refuses to overwrite its output):
  --selftest        synthetic checks of the evaluator variants (reads no real data)
  --build-manifest  freeze stageNUS/NUS_INPUT_MANIFEST.json BEFORE any metric: inputs (path, sha256, role, method / variant, seed,
                    endpoint / selection rule, cache / protocol, projection), identity checks (array / metadata equality),
                    population checks, projection identity of the stored RAW of CURRENT / CPD, this script's sha256, reading rules
  --run             verify the frozen manifest (every input sha256, this script's sha256, dependency sha256), compute D1-D7 with
                    positive controls, write stageNUS/out/NUS_DIAG_20261203.json + .md (exit 3 + .FAILED.json on a control failure)

Evaluator (reused, not re-implemented): sr_metrics.tie_ap_at_r = the implementation stageNDB/ndb_score.py uses (R 5000, denominator
min(n_rel, R), truncation at R, queries without a relevant gallery item excluded), relevance = sr_metrics.legacy_label_relevance
(>= 1 shared label), distance = sr_metrics.hamming (nucleotide Hamming). Stable-sort variant: the SAME denominator and truncation,
ranking = numpy argsort(kind="stable") on the distance (the baseline evaluator's ordering, gallery order breaks ties). The legacy
CalcTopMap value (stable sort, denominator = hits found in the top R, all queries) is a separate, labelled orientation column.
"""
import sys

sys.dont_write_bytecode = True
import os  # noqa: E402

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
REPO = "/home/yschoi/gdna_textdiag"
HERE = os.path.join(TD, "stageNUS")
for _p in (f"{TD}/stageSR", f"{TD}/stageCOL", f"{TD}/stageRA", REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import sr_metrics as SM  # noqa: E402
import col_ties as CT  # noqa: E402
from slot_aware_projection import gf_batch_project_to_valid, GLOBAL_FIRST_POLICY  # noqa: E402

NQ, NG, R_CUT, L = 1050, 9450, 5000, 15
A2 = f"{TD}/stageSR/out/codes_attempt2_20261125"
TCX = f"{TD}/stageTCX/score/out/codes/nus/e009"
T2CT = f"{TD}/stageT2CT/score/out/codes/nus"
T2C = f"{TD}/stageT2C/out/run1"
NDB_RES = f"{TD}/stageNDB/out/NDB_RESULTS_20261203.json"
NAT_RES = f"{TD}/stageNDB/out/NATIVE_RESULTS_20261203.json"
STORED_E = f"{TD}/stageSR/baseline/dna_nf/out_20261129/extract/nus"
NDB_ROOT = "/home/yschoi/gdna_ndb_runs/full"
HYP = f"{HERE}/NUS_HYPOTHESES.md"
MANIFEST = f"{HERE}/NUS_INPUT_MANIFEST.json"
OUT_PREFIX = f"{HERE}/out/NUS_DIAG_20261203"
DEPS = {"sr_metrics": f"{TD}/stageSR/sr_metrics.py", "col_ties": f"{TD}/stageCOL/col_ties.py",
        "slot_aware_projection": f"{TD}/stageRA/slot_aware_projection.py", "bio_constraints": f"{REPO}/dna_utils/bio_constraints.py",
        "ndb_score_reference": f"{TD}/stageNDB/ndb_score.py", "hypotheses": HYP, "ndb_results": NDB_RES, "native_results": NAT_RES}
METHODS = [("bihalf", "bihalf", "BiHalf"), ("cibhash", "cibhash", "CIBHash"), ("cimon", "cimon", "CIMON"),
           ("crovca", "crovca", "CroVCA"), ("greedyhash", "greedyhash", "GreedyHash"), ("hhch", "hhch", "HHCH"),
           ("mls3rduh", "mls3rduh", "MLS3RDUH"), ("oh", "oh", "OH"), ("sdc-paper", "sdc_paper", "SDC")]
NATIVE = [("bee2018", "DNA24-15", "analytic-transfer"), ("bee2021", "PRIMO-15", "frozen-predictor length-transfer (diagnostic only)")]
PANELS = ("B2", "Q4", "U0-FD")
# NUS-WIDE 21 label columns: alphabetical (project dataset notes, "confirmed"); build-manifest re-checks that 'sky' is the most
# prevalent query concept (the known .56 query share), which an off-by-one or reversed order would fail.
CONCEPTS = ("animal", "beach", "building", "clouds", "flowers", "grass", "lake", "mountain", "ocean", "person", "plants",
            "reflection", "road", "rocks", "sky", "snow", "sunset", "tree", "vehicle", "water", "window")
SLOTS = ("0 global", "1 primary", "2 condition (sky / weather / time / light)", "3 state / motion (noun-free)",
         "4 scene (place + ground)")
BOOT_B, BOOT_SEED = 2000, 20261203
FIELDS = ("tie", "stable", "stable_rev", "legacy", "best", "worst", "gap_d0", "t0", "r0", "n_oth", "n_oth_mixed",
          "oth_pairs", "oth_rel", "n_rel")
FI = {k: i for i, k in enumerate(FIELDS)}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rel_path(p):
    p = str(p)
    return p[p.index("images/"):] if "images/" in p else p


def int_codes(a, n, name):
    """The stored array, checked BEFORE any cast: integer dtype, shape [n, 15], values 0..3."""
    a = np.asarray(a)
    if not np.issubdtype(a.dtype, np.integer):
        raise SystemExit(f"{name}: dtype {a.dtype} is not integer")
    if a.shape != (n, L):
        raise SystemExit(f"{name}: shape {a.shape} != ({n}, {L})")
    if int(a.min()) < 0 or int(a.max()) > 3:
        raise SystemExit(f"{name}: values outside 0..3")
    return a.astype(np.int8)


# ------------------------------------------------------------------ evaluator variants (per query)
def _stable(rs, R, den):
    """rs = relevance in ranked order. Returns (stable AP with the tie-aware denominator, legacy CalcTopMap AP)."""
    hits = np.flatnonzero(rs[:R]) + 1.0
    if hits.size == 0:
        return 0.0, 0.0
    prec = np.arange(1, hits.size + 1, dtype=np.float64) / hits
    return float(prec.sum() / den), float(prec.mean())


def query_eval(dist, relv, R=R_CUT):
    """One query: tie-aware AP (sr_metrics), stable-sort AP (same denominator), the same on reversed gallery order, legacy
    CalcTopMap AP, best- / worst-case-within-ties AP, exact-d0 oracle gap, and the tie-group counts. None if no relevant item."""
    dist = np.asarray(dist)
    ap_tie, n_rel, n = SM.tie_ap_at_r(dist, relv, None, R=R)
    if ap_tie is None:
        return None
    relv = np.asarray(relv).astype(np.int64)
    den = float(min(n_rel, R))
    order = np.argsort(dist, kind="stable")
    ap_st, ap_leg = _stable(relv[order], R, den)
    order_r = np.argsort(dist[::-1], kind="stable")
    ap_st_rev, _ = _stable(relv[::-1][order_r], R, den)
    t, r, s, c = SM._ties(dist, relv)
    dg = dist[order][s]
    H = SM.harmonic(n)
    exp_c, best_c, worst_c = np.zeros(t.size), np.zeros(t.size), np.zeros(t.size)
    for g in range(t.size):
        sg, tg, rg, cg = int(s[g]), int(t[g]), int(r[g]), int(c[g])
        a, b = sg + 1, min(sg + tg, R)
        if a > b or rg == 0:
            continue
        A = (cg * rg + rg) / tg
        B = rg * (rg - 1) / (tg * (tg - 1)) if tg > 1 else 0.0
        Hs = H[b] - H[a - 1]
        exp_c[g] = A * Hs + B * ((b - a + 1) - (sg + 1) * Hs)
        j = np.arange(1, rg + 1, dtype=np.float64)
        pb = sg + j
        best_c[g] = np.sum((cg + j[pb <= R]) / pb[pb <= R])
        pw = sg + tg - rg + j
        worst_c[g] = np.sum((cg + j[pw <= R]) / pw[pw <= R])
    if abs(exp_c.sum() / den - ap_tie) > 1e-12:
        raise SystemExit(f"tie-group decomposition {exp_c.sum() / den!r} != sr_metrics.tie_ap_at_r {ap_tie!r}")
    has0 = bool(dg[0] == 0)
    t0, r0 = (int(t[0]), int(r[0])) if has0 else (0, 0)
    gap0 = float((best_c[0] - exp_c[0]) / den) if has0 else 0.0
    m = (dg > 0) & (s < R) & (t > 1)
    mixed = m & (r > 0) & (r < t)
    return (ap_tie, ap_st, ap_st_rev, ap_leg, float(best_c.sum() / den), float(worst_c.sum() / den), gap0, t0, r0,
            int(m.sum()), int(mixed.sum()), int(t[m].sum()), int(r[m].sum()), int(n_rel))


def eval_row(qc, gc, relm):
    D = SM.hamming(qc, gc)
    out = np.full((len(qc), len(FIELDS)), np.nan)
    for i in range(len(qc)):
        v = query_eval(D[i], relm[i])
        if v is None:
            out[i, FI["legacy"]] = 0.0          # legacy evaluator: a query with no hit in the top R contributes 0
            continue
        out[i] = v
    return out


def tie_only(qc, gc, relm):
    """Exactly ndb_score.score_codes' AP loop."""
    D = SM.hamming(qc, gc)
    ap = np.full(len(qc), np.nan)
    for i in range(len(qc)):
        v = SM.tie_ap_at_r(D[i], relm[i], None, R=R_CUT)[0]
        if v is not None:
            ap[i] = v
    return ap


def boot(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[m]
    n = int(d.size)
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, n, (BOOT_B, n))].mean(1)
    lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    return {"mean": float(d.mean()), "ci95": [lo, hi], "n_query": n,
            "reading": "above 0" if lo > 0 else ("below 0" if hi < 0 else "includes 0")}


def gf(codes):
    r = gf_batch_project_to_valid(np.asarray(codes).astype(np.int8), progress=False)
    if r["n_failed"] != 0 or r["compliance_rate"] != 1.0:
        raise SystemExit("GF projection failed")
    return r["projected_codes"].astype(np.int8)


def control(name, got, expect, tol):
    ok = (got == expect) if tol is None else (got is not None and expect is not None and abs(got - expect) <= tol)
    return {"check": name, "ok": bool(ok), "got": got, "expected": expect, "tol": tol}


# ------------------------------------------------------------------ selftest (synthetic only)
def selftest():
    rng = np.random.default_rng(7)
    checks = []
    for trial in range(300):
        n = int(rng.integers(2, 8))
        d = rng.integers(0, 3, n)
        rel = rng.integers(0, 2, n)
        if rel.sum() == 0:
            rel[0] = 1
        R = int(rng.integers(1, n + 1))
        den = min(int(rel.sum()), R)
        aps = []
        for perm in itertools.permutations(range(n)):      # every ranking consistent with the distances
            p = np.array(perm)
            if np.all(np.diff(d[p]) >= 0):
                top = rel[p][:R]
                hits = np.flatnonzero(top) + 1.0
                aps.append(float((np.arange(1, hits.size + 1) / hits).sum() / den) if hits.size else 0.0)
        v = query_eval(d, rel, R=R)
        checks.append(abs(v[FI["tie"]] - np.mean(aps)) < 1e-12)
        checks.append(abs(v[FI["best"]] - max(aps)) < 1e-12)
        checks.append(abs(v[FI["worst"]] - min(aps)) < 1e-12)
        checks.append(min(aps) - 1e-12 <= v[FI["stable"]] <= max(aps) + 1e-12)
        checks.append(min(aps) - 1e-12 <= v[FI["stable_rev"]] <= max(aps) + 1e-12)
        o = np.argsort(d, kind="stable")
        checks.append(abs(v[FI["legacy"]] - SM.legacy_ap_at_r(d, rel, R)) < 1e-12)
        hits = np.flatnonzero(rel[o][:R]) + 1.0
        checks.append(abs(v[FI["stable"]] - ((np.arange(1, hits.size + 1) / hits).sum() / den if hits.size else 0.0)) < 1e-12)
    # distinct distances: every variant equals the tie-aware value
    d = np.arange(9)
    rel = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1])
    v = query_eval(d, rel, R=5)
    checks.append(abs(v[FI["tie"]] - v[FI["stable"]]) < 1e-15 and abs(v[FI["best"]] - v[FI["tie"]]) < 1e-15)
    # one tie, relevant item last in gallery order: stable is pessimistic, reversed order optimistic, d0 gap > 0
    v = query_eval(np.zeros(4, int), np.array([0, 0, 0, 1]), R=4)
    checks.append(v[FI["stable"]] < v[FI["tie"]] < v[FI["stable_rev"]] and v[FI["gap_d0"]] > 0 and v[FI["t0"]] == 4)
    # the control can fail: a single flipped gallery code changes the row value
    q = np.random.default_rng(1).integers(0, 4, (20, L)).astype(np.int8)
    g = np.random.default_rng(2).integers(0, 4, (60, L)).astype(np.int8)
    lab_q = np.random.default_rng(3).integers(0, 2, (20, 3))
    lab_g = np.random.default_rng(4).integers(0, 2, (60, 3))
    relm = SM.legacy_label_relevance(lab_q, lab_g)
    a = np.nanmean(tie_only(q, g, relm))
    g2 = g.copy()
    g2[:, :3] = q[0, :3]
    b = np.nanmean(tie_only(q, g2, relm))
    checks.append(not control("mutant", b, a, 1e-12)["ok"])
    checks.append(control("same", a, float(np.nanmean(eval_row(q, g, relm)[:, FI["tie"]])), 1e-12)["ok"])
    ok = all(checks)
    print(f"[nus-diag selftest] {sum(checks)}/{len(checks)} checks pass", flush=True)
    return 0 if ok else 1


# ------------------------------------------------------------------ manifest
def args_txt(run_dir):
    p = os.path.join(run_dir, "args.txt")
    out = {"path": p, "sha256": sha(p) if os.path.isfile(p) else None}
    if out["sha256"]:
        txt = open(p).read().splitlines()
        for key in ("siglip2_feature_cache_dir", "qwen_text_cache_path", "val_split_ratio", "val_split_seed", "hash_target_mode"):
            for ln in txt:
                m = re.match(rf"^{key}-+([/0-9A-Za-z_].*)$", ln)
                if m:
                    out[key] = m.group(1).strip()
                    break
    return out


def ours_entry(eid, role, method, variant, seed, path, endpoint, extra=None):
    side = json.load(open(path[:-4] + ".json"))
    run_dir = os.path.dirname(os.path.dirname(side["result_dir"]))
    a = args_txt(run_dir)
    e = {"id": eid, "role": role, "panel": None, "method": method, "variant": variant, "seed": seed, "path": path,
         "sha256": sha(path), "q_key": "q_dna", "g_key": "g_dna",
         "sidecar": {"path": path[:-4] + ".json", "sha256": sha(path[:-4] + ".json")},
         "checkpoint_sha256": side["checkpoint_sha256"], "result_dir": side["result_dir"], "epoch": side.get("epoch"),
         "endpoint": endpoint, "selection_rule": "fixed endpoint (no validation selection)",
         "cache_protocol": (f"validation queries (carve_val_indices ratio {a.get('val_split_ratio')}, seed {a.get('val_split_seed')}) "
                            f"vs opt_train gallery; feature cache {a.get('siglip2_feature_cache_dir')}; caption cache "
                            f"{a.get('qwen_text_cache_path')}; hash_target_mode {a.get('hash_target_mode')}; SR-format extraction "
                            f"(sr_codes sha {side.get('sr_codes_sha256', '')[:12]}) under the {side['wrapper']['mode']} wrapper"),
         "projection": f"BIOG global-first, inside the wrapper (projection sha {side['wrapper']['projection_sha256'][:12]}) = final GF code",
         "args_txt": a, "sidecar_legacy_mAP_at_R": side.get("legacy_mAP_at_R"), "wrapper_mode": side["wrapper"]["mode"]}
    if extra:
        e.update(extra)
    return e


def build_manifest():
    if os.path.exists(MANIFEST):
        raise SystemExit(f"{MANIFEST} exists; nothing is overwritten")
    E, checks, problems = [], {}, []
    for s in (42, 43, 44):
        E.append(ours_entry(f"CURRENT_s{s}", "ours_final", "CURRENT", "V6fK64apG0PS N9 (stageSR attempt-2 final codes)", s,
                            f"{A2}/CURRENT_nus_s{s}.npz", "e009 = P (fixed protocol endpoint)"))
    E.append(ours_entry("CPD_s42", "ours_final", "CPD", "V6fK64apG0PSCPD N9 (stageSR attempt-2 final codes)", 42,
                        f"{A2}/CPD_nus_s42.npz", "e009 = P (fixed protocol endpoint)"))
    for s in (43, 44):
        E.append(ours_entry(f"CPD_s{s}", "ours_final", "CPD", "V6fK64apG0PSCPDXB N59 run, e009 checkpoint (stageTCX BASE)", s,
                            f"{TCX}/BASE_nus_s{s}.npz", "e009 = P (fixed protocol endpoint)"))
    for ep in ("e004", "e009", "e059"):
        for s in (42, 43, 44):
            E.append(ours_entry(f"CURB_{ep}_s{s}", "curb", "CUR-B", "V6fK64apG0PSCURB N59 (stageT2CT scoring codes)", s,
                                f"{T2CT}/{ep}/CURB_nus_s{s}.npz",
                                {"e004": "e004 (early, not P)", "e009": "e009 = P", "e059": "e059 (long horizon, not P)"}[ep],
                                {"curb_epoch_tag": ep}))
    # stored RAW of CURRENT / CPD s42: stageT2C raw codons of the deployed forward (K1 rule, slot 0 raw unchanged)
    for nm in ("CURRENT", "CPD"):
        p = f"{T2C}/t2c_{nm}_nus.npz"
        side = json.load(open(p[:-4] + ".json"))
        sc = json.load(open(f"{T2C}/score_{nm}_nus.json"))
        E.append({"id": f"{nm}_s42_RAW", "role": "ours_raw", "panel": None, "method": nm, "seed": 42,
                  "variant": "raw codon of the deployed forward before BIOG (stageT2C K1 = top-1 codeword's codon head; slot 0 raw)",
                  "path": p, "sha256": sha(p), "q_key": "q_raw_K1", "g_key": "g_raw_K1",
                  "sidecar": {"path": p[:-4] + ".json", "sha256": sha(p[:-4] + ".json")},
                  "score_json": {"path": f"{T2C}/score_{nm}_nus.json", "sha256": sha(f"{T2C}/score_{nm}_nus.json")},
                  "checkpoint_sha256": side["checkpoint_sha256"], "result_dir": side["result_dir"], "epoch": side.get("epoch"),
                  "endpoint": "e009 = P", "selection_rule": "fixed endpoint", "pair_of": f"{nm}_s42",
                  "cache_protocol": "same rows / paths / labels as the stageSR attempt-2 codes (T2C gates)",
                  "projection": "none (raw codon); its BIOG global-first projection = the final code (checked below)",
                  "t2c_extract_gates_all_true": all(side["gates"].values()),
                  "t2c_score_biog_gates": {k: v for k, v in sc["gates"].items() if "BIOG" in k}})
    ndb = json.load(open(NDB_RES))
    checks["ndb_results_status"] = ndb["status"]
    for variant, slug, disp in METHODS:
        for arm, panel in (("binary", "B2"), ("quaternary", "Q4")):
            cell = f"{variant}:NUSWIDE:{arm}"
            tag = f"{slug}{'_q4' if arm == 'quaternary' else ''}_nuswide_s42"
            hits = sorted(glob.glob(f"{NDB_ROOT}/lane*/codes/{tag}.npz"))
            c = ndb["cells"].get(cell)
            if c is None or cell not in ndb["accepted_cells"] or len(hits) != 1:
                problems.append(f"{cell}: not accepted in NDB_RESULTS or code file not unique ({hits})")
                continue
            raw_p, gf_p = hits[0], hits[0][:-4] + "_gf.npz"
            rmeta = json.load(open(raw_p[:-4] + ".json"))
            gmeta = json.load(open(gf_p[:-4] + ".json"))
            sel = json.load(open(c["selection_json"]))
            raw_sha, gf_sha = sha(raw_p), sha(gf_p)
            for k, p, h in (("raw", raw_p, raw_sha), ("gf", gf_p, gf_sha)):
                if c["files"][k]["path"] != p or c["files"][k]["sha256"] != h:
                    problems.append(f"{cell}: {k} file path / sha differs from NDB_RESULTS cell record")
            if gmeta.get("source_sha256") != raw_sha or rmeta.get("npz_sha256") != raw_sha:
                problems.append(f"{cell}: GF sidecar source / raw sidecar sha mismatch")
            row = ndb["rows"][cell]
            common = {"panel": panel, "method": disp, "variant": f"{variant} ({'30-bit binary rerun, pair-packed to 15 bases' if arm == 'binary' else '15 x 4 quaternary'})",
                      "seed": 42, "endpoint": f"E* epoch {sel['best_epoch']} (epoch file {rmeta.get('epoch_file')})",
                      "selection_rule": "E* = argmax over stage-1 epochs of val_base_mAP_at_R (baseline evaluator: raw 15-base Hamming, "
                                        "stable sort, CalcTopMap AP@R 5000) on the validation split",
                      "cache_protocol": f"stageNDB lane rerun; validation queries vs opt_train gallery; cache {rmeta.get('cache_dir')} "
                                        "(substitute caches, today's code; main-ineligible)",
                      "checkpoint_sha256": rmeta.get("checkpoint_sha256"), "ndb_cell": cell,
                      "selection_json": {"path": c["selection_json"], "sha256": sha(c["selection_json"])},
                      "ndb_record": {"gf_tie_mAP_at_R": row["gf_tie_mAP_at_R"], "raw_selection_stable_sort_mAP_at_R":
                                     row["raw_selection_stable_sort_mAP_at_R"], "best_epoch": row["best_epoch"]}}
            E.append(dict(id=f"{panel}_{slug}", role="panel_gf", path=gf_p, sha256=gf_sha, q_key="q_dna", g_key="g_dna",
                          sidecar={"path": gf_p[:-4] + ".json", "sha256": sha(gf_p[:-4] + ".json")},
                          projection=f"global-first ({gmeta.get('projection', '')[:40]}...) of the RAW file", **common))
            E.append(dict(id=f"{panel}_{slug}_RAW", role="panel_raw", path=raw_p, sha256=raw_sha, q_key="q_bases", g_key="g_bases",
                          sidecar={"path": raw_p[:-4] + ".json", "sha256": sha(raw_p[:-4] + ".json")},
                          projection=f"none (raw 15-base code; {rmeta.get('code_rule')})", pair_of=f"{panel}_{slug}", **common))
    nat = json.load(open(NAT_RES))
    checks["native_results_status"] = nat["status"]
    for meth, disp, kind in NATIVE:
        cell = f"{meth}:NUSWIDE"
        c = nat["cells"][cell]
        row = nat["rows"][cell]
        raw_p, gf_p = c["files"]["raw"]["path"], c["files"]["gf"]["path"]
        rmeta = json.load(open(raw_p[:-4] + ".json"))
        raw_sha, gf_sha = sha(raw_p), sha(gf_p)
        if raw_sha != c["files"]["raw"]["sha256"] or gf_sha != c["files"]["gf"]["sha256"] or cell not in nat["accepted_cells"]:
            problems.append(f"{cell}: file sha differs from NATIVE_RESULTS cell record or cell not accepted")
        common = {"panel": "U0-FD", "method": disp, "variant": f"{meth} {kind}; unsupervised w.r.t. target labels (pseudo-pairs "
                  "from opt_train CLIP feature distances); predictor length-transfer, main-ineligible", "seed": 42,
                  "endpoint": f"E* epoch {rmeta.get('best_epoch')} ({rmeta.get('epoch_file')})",
                  "selection_rule": f"{rmeta.get('selection_kind')}: E* = argmax of the trainer's stable-sort raw AP@R on validation",
                  "cache_protocol": f"native lane; validation queries vs opt_train gallery; cache {rmeta.get('cache_dir')}; blockers "
                                    f"{rmeta.get('blockers')}",
                  "checkpoint_sha256": rmeta.get("checkpoint_sha256"), "native_cell": cell,
                  "selection_json": c["selection_json"],
                  "native_record": {"gf_tie_mAP_at_R": row["gf_tie_mAP_at_R"], "raw_selection_stable_sort_mAP_at_R":
                                    row["raw_selection_stable_sort_mAP_at_R"], "best_epoch": row["best_epoch"]}}
        E.append(dict(id=f"U0FD_{meth}", role="panel_gf", path=gf_p, sha256=gf_sha, q_key="q_dna", g_key="g_dna",
                      sidecar={"path": gf_p[:-4] + ".json", "sha256": sha(gf_p[:-4] + ".json")},
                      projection="global-first of the RAW file", **common))
        E.append(dict(id=f"U0FD_{meth}_RAW", role="panel_raw", path=raw_p, sha256=raw_sha, q_key="q_bases", g_key="g_bases",
                      sidecar={"path": raw_p[:-4] + ".json", "sha256": sha(raw_p[:-4] + ".json")},
                      projection=f"none (raw; {rmeta.get('code_rule')})", pair_of=f"U0FD_{meth}", **common))
    # ---- population, array validity, identities (no metric)
    ref = np.load(f"{A2}/CURRENT_nus_s42.npz")
    qp, gp = [rel_path(x) for x in ref["q_paths"]], [rel_path(x) for x in ref["g_paths"]]
    ql, gl = ref["q_labels"].astype(np.int8), ref["g_labels"].astype(np.int8)
    pop = {}
    for e in E:
        z = np.load(e["path"])
        int_codes(z[e["q_key"]], NQ, e["id"] + " q")
        int_codes(z[e["g_key"]], NG, e["id"] + " g")
        ok = ([rel_path(x) for x in z["q_paths"]] == qp and [rel_path(x) for x in z["g_paths"]] == gp
              and np.array_equal(np.asarray(z["q_labels"]).astype(np.int8), ql) and np.array_equal(np.asarray(z["g_labels"]).astype(np.int8), gl))
        pop[e["id"]] = bool(ok)
        if not ok:
            problems.append(f"{e['id']}: population (paths / order / labels) differs from CURRENT_s42")
    checks["population_equal_to_CURRENT_s42"] = pop
    byid = {e["id"]: e for e in E}
    idc = {}
    for s in (42, 43, 44):
        a, b = np.load(byid[f"CURRENT_s{s}"]["path"]), np.load(byid[f"CURB_e009_s{s}"]["path"])
        idc[f"CURB_e009_s{s} == CURRENT_s{s}"] = {
            "q_dna_equal": bool(np.array_equal(a["q_dna"], b["q_dna"])), "g_dna_equal": bool(np.array_equal(a["g_dna"], b["g_dna"])),
            "checkpoint_sha_equal": byid[f"CURRENT_s{s}"]["checkpoint_sha256"] == byid[f"CURB_e009_s{s}"]["checkpoint_sha256"],
            "npz_bytes_equal": byid[f"CURRENT_s{s}"]["sha256"] == byid[f"CURB_e009_s{s}"]["sha256"]}
    a, b = np.load(byid["CPD_s42"]["path"]), np.load(f"{TCX}/BASE_nus_s42.npz")
    tb = json.load(open(f"{TCX}/BASE_nus_s42.json"))
    idc["CPD_s42 (attempt-2) == TCX BASE e009 s42"] = {
        "tcx_path": f"{TCX}/BASE_nus_s42.npz", "tcx_sha256": sha(f"{TCX}/BASE_nus_s42.npz"),
        "q_dna_equal": bool(np.array_equal(a["q_dna"], b["q_dna"])), "g_dna_equal": bool(np.array_equal(a["g_dna"], b["g_dna"])),
        "checkpoint_sha_equal": byid["CPD_s42"]["checkpoint_sha256"] == tb["checkpoint_sha256"]}
    for nm in ("CURRENT", "CPD"):
        raw, fin = np.load(byid[f"{nm}_s42_RAW"]["path"]), np.load(byid[f"{nm}_s42"]["path"])
        side = json.load(open(byid[f"{nm}_s42_RAW"]["sidecar"]["path"]))
        idc[f"{nm}_s42_RAW pairs with {nm}_s42"] = {
            "checkpoint_sha_equal": byid[f"{nm}_s42_RAW"]["checkpoint_sha256"] == byid[f"{nm}_s42"]["checkpoint_sha256"],
            "t2c_sr_codes_sha_equals_final_npz": side.get("sr_codes_sha256") == byid[f"{nm}_s42"]["sha256"],
            "wrapper_final_equals_final_q": bool(np.array_equal(raw["q_wrapper_final"], fin["q_dna"])),
            "wrapper_final_equals_final_g": bool(np.array_equal(raw["g_wrapper_final"], fin["g_dna"])),
            "GF(raw) equals final q (recomputed here, gf_batch_project_to_valid)": bool(np.array_equal(gf(raw["q_raw_K1"]), fin["q_dna"])),
            "GF(raw) equals final g (recomputed here)": bool(np.array_equal(gf(raw["g_raw_K1"]), fin["g_dna"])),
            "t2c_extract_gates_all_true": byid[f"{nm}_s42_RAW"]["t2c_extract_gates_all_true"],
            "t2c_score_biog_gates_all_true": all(byid[f"{nm}_s42_RAW"]["t2c_score_biog_gates"].values())}
    for k, v in idc.items():
        if not all(x for kk, x in v.items() if isinstance(x, bool)):
            problems.append(f"identity check failed: {k}: {v}")
    checks["identities"] = idc
    qprev = ql.mean(0)
    checks["concept_order_check"] = {"query_prevalence": dict(zip(CONCEPTS, map(float, qprev))),
                                     "most_prevalent_query_concept": CONCEPTS[int(qprev.argmax())],
                                     "ok": CONCEPTS[int(qprev.argmax())] == "sky" and abs(float(qprev[14]) - 0.5619) < 0.001}
    if not checks["concept_order_check"]["ok"]:
        problems.append("concept column order check failed")
    stored = sorted(glob.glob(f"{STORED_E}/*_estar.npz"))
    if problems:
        raise SystemExit("[nus-diag] manifest NOT written; problems:\n  " + "\n  ".join(problems))
    M = {"title": "stageNUS input manifest (frozen before any metric is computed)",
         "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
         "spec": {"path": HYP, "sha256": sha(HYP), "binding": "v1 sections + Amendment 1"},
         "script": {"path": os.path.abspath(__file__), "sha256": sha(os.path.abspath(__file__))},
         "dependencies": {k: {"path": p, "sha256": sha(p)} for k, p in DEPS.items()},
         "population": {"n_query": NQ, "n_gallery": NG, "reference": f"{A2}/CURRENT_nus_s42.npz",
                        "rule": "every input: canonical (images/...) q / g paths in the same order and identical int8 labels"},
         "evaluator": {"tie_aware": "sr_metrics.tie_ap_at_r (as stageNDB/ndb_score.py), R 5000, denominator min(n_rel, R), AP-valid "
                                    "queries; relevance = sr_metrics.legacy_label_relevance (>= 1 shared label); nucleotide Hamming",
                       "stable": "same denominator / truncation / queries; ranking = np.argsort(distance, kind='stable') (gallery order "
                                 "breaks ties); 'stable_rev' = the same on the reversed gallery order (sensitivity)",
                       "legacy": "orientation only: CalcTopMap (stable sort, denominator = hits in the top R, all queries; = "
                                 "sr_metrics.legacy_ap_at_r / baseline base_model._ap_at_r)",
                       "bootstrap": f"paired query bootstrap B {BOOT_B}, numpy default_rng({BOOT_SEED}) per comparison, percentile 95 %, "
                                    "unadjusted; query bootstrap is not training-seed uncertainty"},
         "panels": {"B2": "NDB binary rerun, 9 methods", "Q4": "NDB 15 x 4 quaternary, 9 methods",
                    "U0-FD": "native DNA, unsupervised (DNA24-15 = bee2018, PRIMO-15 = bee2021); predictor length-transfer, main-ineligible",
                    "rank_rule": "rank of a row of ours inside ONE panel = 1 + number of panel rows with a strictly higher value (n = panel "
                                 "size + 1); no pooled rank, no best-variant pick",
                    "top3_rule": "per panel, the 3 rows with the highest tie-aware GF mAP@R computed in this pass (ties by id); U0-FD has 2 "
                                 "rows, both used"},
         "concepts": list(CONCEPTS), "slots": list(SLOTS),
         "diagnostics": {
             "D1": "tie-aware vs stable (same denominator) per GF row; reversed-order stable and legacy as labelled extras; ranks per panel",
             "D2": "CUR-B e004 / e009 (= P) / e059, seeds 42-44, both variants; deltas vs e009 per seed",
             "D3": "21 concepts: any-shared-label tie-aware AP averaged over the AP-valid queries carrying the concept; query / gallery "
                   "support, prevalence, AP-valid count, multilabel overlap, chance AP; CURRENT / CPD and panel top-3 in the .md, every "
                   "GF row in the .json; no single-concept relevance task",
             "D4": "distance mask on the stored final GF code: omit one 3-nt group (slot j = bases 3j..3j+2) from the Hamming distance, "
                   "j = 0..4, tie-aware AP unchanged otherwise, no reprojection; CURRENT / CPD s42-44 and (contrast; arbitrary bit groups) "
                   "the panel top-3 rows",
             "D5": "label-oracle gap = best-case-within-ties AP minus tie-expected AP (distance groups fixed, reorder only inside a group); "
                   "exact d = 0 group separate from the other ties; purity / label-disjointness with coverage denominators; not "
                   "attainable, labels never used for deployed reranking",
             "D6": "GF minus RAW paired delta (same checkpoint, rows, nucleotide Hamming, tie-aware) where RAW is stored: NDB B2 / Q4, "
                   "native, CURRENT s42 and CPD s42 (stageT2C raw codon, K1 = deployed path; BIOG(raw) == final checked above)",
             "D7": "CURRENT / CPD seed spread (s42-44); baseline seed variability is not controlled"},
         "reading_rules": {
             "H1": "supports if CURRENT s42's within-panel rank is better under the stable variant than under tie-aware in >= 1 panel "
                   "AND its (stable - tie) exceeds that panel's median (stable - tie); against if the rank is the same in every panel; "
                   "else mixed. Reversed-order stable and legacy reported; excess ties alone are not read as the cause",
             "H2": "supports if CUR-B tie-aware e004 > e009 in all 3 seeds; against if e004 <= e009 in >= 2 seeds; else mixed. e059 vs "
                   "e009 reported with the same rule; no endpoint adoption",
             "H3": "D4 slot 3 (state / motion): supports (adverse contribution under this intervention) if omitting slot 3 raises "
                   "CURRENT tie-aware mAP in all 3 seeds; against if it lowers it in all 3 seeds; else mixed. CPD reported alongside. "
                   "D3 descriptive only",
             "H4": "consistent if CURRENT s42's total oracle gap AND exact-d0 gap each exceed every panel top-3 row's; not consistent if "
                   "its total gap is below the median of those rows; else mixed. A gap is an opportunity measure, not an attainable gain",
             "H5": "supports if CURRENT s42's GF - RAW delta is below every baseline row's delta (B2, Q4, U0-FD); against if it is >= the "
                   "median baseline delta; else mixed",
             "H6": "supports if CURRENT s42 < min(s43, s44) AND the 3-seed mean ranks better than s42 in >= 1 panel; against if s42 >= "
                   "the 3-seed mean; else mixed"},
         "entries": E,
         "excluded": {"koike2024:NUSWIDE / koike2026:NUSWIDE": "supervised (ground-truth train labels define the triplets); excluded "
                      "prospectively by the 2026-12-03 user order"},
         "available_not_used": {"stored binary E* NUS codes (bits -> pack -> GF would be needed)": [
             {"path": p, "sha256": sha(p)} for p in stored],
             "reason": "the Amendment-1 panels are B2 / Q4 / U0-FD; the stored E* codes are the pre-NDB binary checkpoints (COL_TIES "
                       "source of the H1 P(d10 = 0) quotes for CIMON / OH); the B2 reruns supersede them for the panel",
             "stageT2CT CPDB e004 / e009 / e059": "outside the Amendment-1 roster (CUR-B only for D2)"},
         "unavailable": {"CURRENT RAW s43 / s44, CPD RAW s43 / s44, CUR-B RAW": "not stored; never re-extracted",
                         "baseline seeds other than 42": "not stored"},
         "checks": checks}
    with open(MANIFEST, "x") as f:
        json.dump(M, f, indent=1)
    print(f"[nus-diag] manifest written: {MANIFEST} sha256 {sha(MANIFEST)}; {len(E)} entries", flush=True)
    return 0


# ------------------------------------------------------------------ run
def agg(P):
    v = np.isfinite(P[:, FI["tie"]])
    t0, r0 = P[v, FI["t0"]], P[v, FI["r0"]]
    has0 = t0 > 0
    mixed0 = has0 & (r0 > 0) & (r0 < t0)
    nq = int(v.sum())
    return {"n_ap_valid": nq, "tie": float(np.nanmean(P[:, FI["tie"]])), "stable": float(np.nanmean(P[:, FI["stable"]])),
            "stable_rev": float(np.nanmean(P[:, FI["stable_rev"]])), "legacy_all_queries": float(P[:, FI["legacy"]].mean()),
            "stable_minus_tie": float(np.nanmean(P[:, FI["stable"]] - P[:, FI["tie"]])),
            "best_within_ties": float(np.nanmean(P[:, FI["best"]])), "worst_within_ties": float(np.nanmean(P[:, FI["worst"]])),
            "gap_total": float(np.nanmean(P[:, FI["best"]] - P[:, FI["tie"]])), "gap_d0": float(np.nanmean(P[:, FI["gap_d0"]])),
            "gap_other_ties": float(np.nanmean(P[:, FI["best"]] - P[:, FI["tie"]] - P[:, FI["gap_d0"]])),
            "d0": {"queries_with_d0_group": int(has0.sum()), "coverage": float(has0.mean()), "denominator_queries": nq,
                   "queries_with_mixed_d0_group": int(mixed0.sum()), "d0_pairs": int(t0.sum()), "d0_relevant_pairs": int(r0.sum()),
                   "pooled_purity": float(r0.sum() / t0.sum()) if t0.sum() else None,
                   "mean_query_purity_eligible": float(np.mean(r0[has0] / t0[has0])) if has0.any() else None,
                   "label_disjoint_d0_pairs_per_query": float((t0 - r0).sum() / nq),
                   "share_eligible_queries_with_any_disjoint_d0": float(np.mean(r0[has0] < t0[has0])) if has0.any() else None},
            "other_ties_in_top_R": {"groups": int(P[v, FI["n_oth"]].sum()), "mixed_groups": int(P[v, FI["n_oth_mixed"]].sum()),
                                    "share_mixed": float(P[v, FI["n_oth_mixed"]].sum() / max(P[v, FI["n_oth"]].sum(), 1)),
                                    "pairs": int(P[v, FI["oth_pairs"]].sum()),
                                    "pooled_purity": float(P[v, FI["oth_rel"]].sum() / max(P[v, FI["oth_pairs"]].sum(), 1))}}


def rank_in(value, panel_vals):
    return 1 + sum(1 for x in panel_vals if x > value)


def run():
    for ext in (".json", ".md", ".FAILED.json"):
        if os.path.exists(OUT_PREFIX + ext):
            raise SystemExit(f"{OUT_PREFIX + ext} exists; nothing is overwritten")
    t_start = time.time()
    man_sha = sha(MANIFEST)
    M = json.load(open(MANIFEST))
    me = sha(os.path.abspath(__file__))
    if me != M["script"]["sha256"]:
        raise SystemExit(f"script sha256 {me} != the frozen manifest's {M['script']['sha256']}")
    bad = [k for k, d in M["dependencies"].items() if sha(d["path"]) != d["sha256"]]
    bad += [e["id"] for e in M["entries"] if sha(e["path"]) != e["sha256"]]
    if sha(M["spec"]["path"]) != M["spec"]["sha256"]:
        bad.append("spec")
    if bad:
        raise SystemExit(f"manifest verification failed (sha256 changed): {bad}")
    os.makedirs(os.path.dirname(OUT_PREFIX), exist_ok=True)
    E = {e["id"]: e for e in M["entries"]}
    ref = np.load(M["population"]["reference"])
    qp, gp = [rel_path(x) for x in ref["q_paths"]], [rel_path(x) for x in ref["g_paths"]]
    ql, gl = ref["q_labels"].astype(np.int8), ref["g_labels"].astype(np.int8)
    relm = SM.legacy_label_relevance(ql, gl)
    codes, P, ties = {}, {}, {}
    for eid, e in E.items():
        z = np.load(e["path"])
        if not ([rel_path(x) for x in z["q_paths"]] == qp and [rel_path(x) for x in z["g_paths"]] == gp
                and np.array_equal(np.asarray(z["q_labels"]).astype(np.int8), ql)
                and np.array_equal(np.asarray(z["g_labels"]).astype(np.int8), gl)):
            raise SystemExit(f"{eid}: population differs")
        qc, gc = int_codes(z[e["q_key"]], NQ, eid), int_codes(z[e["g_key"]], NG, eid)
        codes[eid] = (qc, gc)
        P[eid] = eval_row(qc, gc, relm)
        ties[eid] = CT.stats(qc, gc, ql, gl)
        print(f"[nus-diag] {eid}: tie {np.nanmean(P[eid][:, 0]):.4f} ({time.time() - t_start:.0f} s)", flush=True)
    A = {eid: agg(p) for eid, p in P.items()}
    for eid in A:
        A[eid]["ties"] = ties[eid]
    # ---------------- positive controls
    ndb, nat = json.load(open(NDB_RES)), json.load(open(NAT_RES))
    gate, reported = [], []
    for nm in ("CURRENT", "CPD"):
        rec = ndb["ours_rows"][f"nus/{nm}_s42"]
        gate.append(control(f"{nm}_s42 tie mAP == NDB ours_rows", A[f"{nm}_s42"]["tie"], rec["gf_tie_mAP_at_R"], 1e-12))
        gate.append(control(f"{nm}_s42 tie stats == NDB ours_rows", ties[f"{nm}_s42"], rec["ties"], None))
    for eid, e in E.items():
        if e["role"] == "panel_gf":
            rec = ndb["rows"][e["ndb_cell"]] if "ndb_cell" in e else nat["rows"][e["native_cell"]]
            gate.append(control(f"{eid} tie mAP == stored record", A[eid]["tie"], rec["gf_tie_mAP_at_R"], 1e-12))
            gate.append(control(f"{eid} tie stats == stored record", ties[eid], rec["ties"], None))
        if e["role"] == "panel_raw":
            rec = e.get("ndb_record") or e.get("native_record")
            reported.append(control(f"{eid} legacy CalcTopMap on RAW == selection value (baseline evaluator)",
                                    A[eid]["legacy_all_queries"], rec["raw_selection_stable_sort_mAP_at_R"], 1e-9))
        if e["role"] in ("ours_final", "curb"):
            reported.append(control(f"{eid} legacy CalcTopMap on final code == extraction sidecar legacy_mAP_at_R",
                                    A[eid]["legacy_all_queries"], e["sidecar_legacy_mAP_at_R"], 1e-9))
    for eid, p in P.items():
        v = np.isfinite(p[:, FI["tie"]])
        lo = (p[v, FI["worst"]] <= p[v, FI["tie"]] + 1e-12) & (p[v, FI["tie"]] <= p[v, FI["best"]] + 1e-12)
        st = (p[v, FI["worst"]] <= p[v, FI["stable"]] + 1e-12) & (p[v, FI["stable"]] <= p[v, FI["best"]] + 1e-12)
        gate.append(control(f"{eid} worst <= tie, stable <= best for every query", bool(lo.all() and st.all()), True, None))
    problems = [c["check"] for c in gate if not c["ok"]]
    # ---------------- panels, ranks (D1)
    gf_rows = [eid for eid, e in E.items() if e["role"] == "panel_gf"]
    panel_rows = {pn: sorted([eid for eid in gf_rows if E[eid]["panel"] == pn]) for pn in PANELS}
    top3 = {pn: sorted(rows, key=lambda x: (-A[x]["tie"], x))[:3] for pn, rows in panel_rows.items()}
    metrics = ("tie", "stable", "stable_rev", "legacy_all_queries")
    seedmean = {nm: {m: float(np.mean([A[f"{nm}_s{s}"][m] for s in (42, 43, 44)])) for m in metrics} for nm in ("CURRENT", "CPD")}
    ranks = {}
    for pn, rows in panel_rows.items():
        ranks[pn] = {"n": len(rows) + 1, "rows": {m: sorted([(eid, A[eid][m]) for eid in rows], key=lambda x: -x[1]) for m in metrics}}
        for who in ("CURRENT_s42", "CURRENT_s43", "CURRENT_s44", "CPD_s42", "CPD_s43", "CPD_s44"):
            ranks[pn][who] = {m: rank_in(A[who][m], [A[x][m] for x in rows]) for m in metrics}
        for nm in ("CURRENT", "CPD"):
            ranks[pn][f"{nm}_seed_mean"] = {m: rank_in(seedmean[nm][m], [A[x][m] for x in rows]) for m in metrics}
        ranks[pn]["median_stable_minus_tie"] = float(np.median([A[x]["stable_minus_tie"] for x in rows]))
    # ---------------- D2
    d2 = {}
    for s in (42, 43, 44):
        base = P[f"CURB_e009_s{s}"]
        d2[f"s{s}"] = {ep: {k: A[f"CURB_{ep}_s{s}"][k] for k in ("tie", "stable", "stable_rev", "legacy_all_queries", "gap_total", "gap_d0")}
                       | {"P_d10_eq_0": A[f"CURB_{ep}_s{s}"]["ties"]["share_q_ge10_at_d0"],
                          "distinct_gallery_codes_rate": A[f"CURB_{ep}_s{s}"]["ties"]["distinct_gallery_codes_rate"]}
                       for ep in ("e004", "e009", "e059")}
        for ep in ("e004", "e059"):
            d2[f"s{s}"][f"{ep}_minus_e009"] = {
                "tie": boot(P[f"CURB_{ep}_s{s}"][:, FI["tie"]], base[:, FI["tie"]]),
                "stable": boot(P[f"CURB_{ep}_s{s}"][:, FI["stable"]], base[:, FI["stable"]])}
    # ---------------- D3
    valid = np.isfinite(P["CURRENT_s42"][:, FI["tie"]])
    for eid in gf_rows + [k for k, e in E.items() if e["role"] in ("ours_final", "curb")]:
        if not np.array_equal(np.isfinite(P[eid][:, FI["tie"]]), valid):
            problems.append(f"{eid}: AP-valid query set differs from CURRENT_s42")
    n_rel_q = relm.sum(1)
    chance = np.array([SM.chance_ap_at_r(NG, int(n), R=R_CUT) if n > 0 else np.nan for n in n_rel_q], dtype=np.float64)
    nlab = ql.sum(1)
    support = {}
    for k, cn in enumerate(CONCEPTS):
        Qk = ql[:, k] == 1
        co = ql[Qk].astype(np.int64).sum(0) / max(int(Qk.sum()), 1)
        co[k] = -1
        j = int(co.argmax())
        support[cn] = {"query_support": int(Qk.sum()), "gallery_support": int(gl[:, k].sum()),
                       "query_prevalence": float(Qk.mean()), "gallery_prevalence": float(gl[:, k].mean()),
                       "ap_valid_queries": int((Qk & valid).sum()), "mean_labels_per_query": float(nlab[Qk].mean()),
                       "share_multilabel": float((nlab[Qk] >= 2).mean()), "top_co_concept": CONCEPTS[j],
                       "top_co_share": float(co[j]), "share_with_sky": float(ql[Qk, 14].mean()),
                       "mean_relevant_gallery_share": float((n_rel_q[Qk] / NG).mean()),
                       "chance_ap": float(np.nanmean(chance[Qk & valid])),
                       "co_occurrence_share": {CONCEPTS[i]: float(x) for i, x in enumerate(ql[Qk].astype(np.int64).sum(0) / max(int(Qk.sum()), 1))}}
    d3_rows = {}
    for eid in gf_rows + [k for k, e in E.items() if e["role"] in ("ours_final", "curb")]:
        ap = P[eid][:, FI["tie"]]
        d3_rows[eid] = {cn: float(np.nanmean(ap[(ql[:, k] == 1) & valid])) for k, cn in enumerate(CONCEPTS)}
    d3_rows["CURRENT_seed_mean"] = {cn: float(np.mean([d3_rows[f"CURRENT_s{s}"][cn] for s in (42, 43, 44)])) for cn in CONCEPTS}
    d3_rows["CPD_seed_mean"] = {cn: float(np.mean([d3_rows[f"CPD_s{s}"][cn] for s in (42, 43, 44)])) for cn in CONCEPTS}
    top3_mean = {pn: {cn: float(np.mean([d3_rows[x][cn] for x in top3[pn]])) for cn in CONCEPTS} for pn in PANELS}
    d3_diff = {pn: {cn: d3_rows["CURRENT_s42"][cn] - top3_mean[pn][cn] for cn in CONCEPTS} for pn in PANELS}
    d3_diff_seedmean = {pn: {cn: d3_rows["CURRENT_seed_mean"][cn] - top3_mean[pn][cn] for cn in CONCEPTS} for pn in PANELS}
    # ---------------- D4
    d4 = {}
    d4_rows = [f"{nm}_s{s}" for nm in ("CURRENT", "CPD") for s in (42, 43, 44)] + [x for pn in PANELS for x in top3[pn]]
    for eid in d4_rows:
        qc, gc = codes[eid]
        full = P[eid][:, FI["tie"]]
        d4[eid] = {"full": float(np.nanmean(full)), "group_note": ("slot groups of our 5 x 3 code" if E[eid]["role"] == "ours_final"
                                                                   else "arbitrary 3-nt (6-bit for B2) groups; no slot meaning")}
        for j in range(5):
            keep = [i for i in range(L) if not (3 * j <= i < 3 * j + 3)]
            ap = tie_only(qc[:, keep], gc[:, keep], relm)
            d4[eid][f"omit_{j}"] = {"tie": float(np.nanmean(ap)), "delta": boot(ap, full)}
        print(f"[nus-diag] D4 {eid} done ({time.time() - t_start:.0f} s)", flush=True)
    # ---------------- D6
    d6 = {}
    for eid, e in E.items():
        if e["role"] in ("panel_raw", "ours_raw"):
            gfid = e["pair_of"]
            rq, rg = codes[eid]
            fq, fg = codes[gfid]
            eq, eg = (rq != fq).sum(1), (rg != fg).sum(1)
            d6[gfid] = {"raw": eid, "panel": E[gfid]["panel"], "raw_tie": A[eid]["tie"], "gf_tie": A[gfid]["tie"],
                        "gf_minus_raw_tie": boot(P[gfid][:, FI["tie"]], P[eid][:, FI["tie"]]),
                        "gf_minus_raw_stable": boot(P[gfid][:, FI["stable"]], P[eid][:, FI["stable"]]),
                        "raw_P_d10_eq_0": A[eid]["ties"]["share_q_ge10_at_d0"], "gf_P_d10_eq_0": A[gfid]["ties"]["share_q_ge10_at_d0"],
                        "raw_distinct_gallery_codes_rate": A[eid]["ties"]["distinct_gallery_codes_rate"],
                        "gf_distinct_gallery_codes_rate": A[gfid]["ties"]["distinct_gallery_codes_rate"],
                        "edits": {"mean_per_code_query": float(eq.mean()), "mean_per_code_gallery": float(eg.mean()),
                                  "share_codes_edited": float(np.r_[eq, eg].astype(bool).mean())}}
    # ---------------- D7
    d7 = {}
    for nm in ("CURRENT", "CPD"):
        d7[nm] = {}
        for m in ("tie", "stable"):
            v = [A[f"{nm}_s{s}"][m] for s in (42, 43, 44)]
            d7[nm][m] = {"s42": v[0], "s43": v[1], "s44": v[2], "mean": float(np.mean(v)), "sd_ddof1": float(np.std(v, ddof=1)),
                         "min": float(min(v)), "max": float(max(v)), "range": float(max(v) - min(v))}
    # ---------------- readings (pre-specified rules in the manifest)
    rd = {}
    better = [pn for pn in PANELS if ranks[pn]["CURRENT_s42"]["stable"] < ranks[pn]["CURRENT_s42"]["tie"]
              and A["CURRENT_s42"]["stable_minus_tie"] > ranks[pn]["median_stable_minus_tie"]]
    same = all(ranks[pn]["CURRENT_s42"]["stable"] == ranks[pn]["CURRENT_s42"]["tie"] for pn in PANELS)
    rd["H1"] = "supports" if better else ("against" if same else "mixed")
    up = [d2[f"s{s}"]["e004"]["tie"] > d2[f"s{s}"]["e009"]["tie"] for s in (42, 43, 44)]
    rd["H2"] = "supports" if all(up) else ("against" if sum(not u for u in up) >= 2 else "mixed")
    up59 = [d2[f"s{s}"]["e059"]["tie"] > d2[f"s{s}"]["e009"]["tie"] for s in (42, 43, 44)]
    rd["H2_e059_vs_e009"] = "e059 higher in all 3" if all(up59) else ("e059 <= e009 in >= 2 seeds" if sum(not u for u in up59) >= 2 else "mixed")
    s3 = [d4[f"CURRENT_s{s}"]["omit_3"]["tie"] - d4[f"CURRENT_s{s}"]["full"] for s in (42, 43, 44)]
    rd["H3"] = "supports" if all(x > 0 for x in s3) else ("against" if all(x < 0 for x in s3) else "mixed")
    s3c = [d4[f"CPD_s{s}"]["omit_3"]["tie"] - d4[f"CPD_s{s}"]["full"] for s in (42, 43, 44)]
    rd["H3_CPD"] = "supports" if all(x > 0 for x in s3c) else ("against" if all(x < 0 for x in s3c) else "mixed")
    t3 = [x for pn in PANELS for x in top3[pn]]
    c = A["CURRENT_s42"]
    if all(c["gap_total"] > A[x]["gap_total"] and c["gap_d0"] > A[x]["gap_d0"] for x in t3):
        rd["H4"] = "consistent"
    elif c["gap_total"] < float(np.median([A[x]["gap_total"] for x in t3])):
        rd["H4"] = "not consistent"
    else:
        rd["H4"] = "mixed"
    bl = [d6[x]["gf_minus_raw_tie"]["mean"] for x in d6 if E[x]["role"] == "panel_gf"]
    cd = d6["CURRENT_s42"]["gf_minus_raw_tie"]["mean"]
    rd["H5"] = "supports" if cd < min(bl) else ("against" if cd >= float(np.median(bl)) else "mixed")
    v = [A[f"CURRENT_s{s}"]["tie"] for s in (42, 43, 44)]
    mean_better = any(ranks[pn]["CURRENT_seed_mean"]["tie"] < ranks[pn]["CURRENT_s42"]["tie"] for pn in PANELS)
    rd["H6"] = "supports" if (v[0] < min(v[1:]) and mean_better) else ("against" if v[0] >= np.mean(v) else "mixed")
    out = {"label": "stageNUS diagnostic (CPU, stored validation codes; seed 42 baselines; descriptive; no causal claim, no remedy decision)",
           "status": "OK" if not problems else "CONTROL_FAIL", "problems": problems,
           "manifest": {"path": MANIFEST, "sha256": man_sha}, "script_sha256": me, "projection_policy": GLOBAL_FIRST_POLICY,
           "controls_gating": gate, "controls_reported": reported,
           "rows": A, "panels": {"members": panel_rows, "top3": top3, "ranks": ranks, "seed_mean": seedmean},
           "D2": d2, "D3": {"support": support, "rows": d3_rows, "top3_mean": top3_mean, "CURRENT_s42_minus_top3_mean": d3_diff,
                            "CURRENT_seed_mean_minus_top3_mean": d3_diff_seedmean},
           "D4": d4, "D6": d6, "D7": d7, "readings": rd, "seconds": round(time.time() - t_start, 1)}
    if problems:
        with open(OUT_PREFIX + ".FAILED.json", "x") as f:
            json.dump(out, f, indent=1, default=float)
        print("[nus-diag] CONTROL FAILURES:\n  " + "\n  ".join(problems), flush=True)
        return 3
    md = markdown(out, M)                      # rendered before anything is written
    with open(OUT_PREFIX + ".json", "x") as f:
        json.dump(out, f, indent=1, default=float)
    with open(OUT_PREFIX + ".md", "x") as f:
        f.write(md)
    print(f"[nus-diag] wrote {OUT_PREFIX}.json / .md ({out['seconds']} s); gating controls pass", flush=True)
    return 0


# ------------------------------------------------------------------ markdown
def f4(x):
    return "NA" if x is None else f"{x:.4f}"


def nm_of(M, eid):
    e = {x["id"]: x for x in M["entries"]}.get(eid)
    if e is None:
        return eid
    return f"{e['method']} {e['panel']}" if e.get("panel") else eid


def markdown(o, M):
    A, R = o["rows"], o["panels"]["ranks"]
    nm = lambda eid: nm_of(M, eid)  # noqa: E731
    L_ = ["# NUS-WIDE diagnostic — why CURRENT is not 1st-2nd among unsupervised binary / DNA baselines (validation)", "",
          o["label"] + ".", "",
          f"Manifest {o['manifest']['path']} sha {o['manifest']['sha256'][:12]} (frozen before any metric); script sha "
          f"{o['script_sha256'][:12]}; spec NUS_HYPOTHESES.md (v1 + Amendment 1). Population 1050 validation queries vs 9450 "
          "opt_train gallery, identical paths / order / labels for every input; relevance = >= 1 shared label; R 5000; nucleotide "
          "Hamming on the final GF code unless marked RAW. Koike (supervised) excluded.", "",
          "Evaluators: **tie** = sr_metrics.tie_ap_at_r (stageNDB's implementation; denominator min(n_rel, R)); **stable** = the same "
          "denominator and truncation with np.argsort(kind='stable') (gallery order breaks ties; the baseline evaluator's ordering); "
          "**stable-rev** = stable on the reversed gallery order (sensitivity); **legacy** = CalcTopMap (hits-in-top-R denominator, "
          "all queries) for orientation only.", "",
          f"Gating controls: {sum(c['ok'] for c in o['controls_gating'])}/{len(o['controls_gating'])} pass (CURRENT / CPD s42 and every "
          "panel row reproduce the stored NDB / native tie mAP@R and tie statistics exactly; best >= tie, stable >= worst per query; "
          "the per-group decomposition reproduces sr_metrics per query to 1e-12).", ""]
    rep = o["controls_reported"]
    L_ += [f"Reported controls: {sum(c['ok'] for c in rep)}/{len(rep)} within 1e-9 (legacy CalcTopMap on RAW vs the baselines' "
           "selection value; legacy on our final codes vs the extraction sidecar). Max |diff| "
           f"{max(abs(c['got'] - c['expected']) for c in rep):.2e}.", ""]
    L_ += ["## Panels and ranks (D1; separate panels, no pooled rank)", "",
           "Rank = 1 + number of panel rows strictly higher; n = panel size + 1.", "",
           "| panel | n | CURRENT s42 tie / stable / stable-rev / legacy | CPD s42 | CURRENT seed-mean | CURRENT s43 / s44 (tie) |",
           "|---|---|---|---|---|---|"]
    for pn in PANELS:
        r = R[pn]
        fmt = lambda d: " / ".join(str(d[m]) for m in ("tie", "stable", "stable_rev", "legacy_all_queries"))  # noqa: E731
        L_.append(f"| {pn} | {r['n']} | {fmt(r['CURRENT_s42'])} | {fmt(r['CPD_s42'])} | {fmt(r['CURRENT_seed_mean'])} | "
                  f"{r['CURRENT_s43']['tie']} / {r['CURRENT_s44']['tie']} |")
    L_ += ["", "### D1 — per row (final GF code)", "",
           "| row | tie | stable | stable−tie | stable-rev | legacy | P(d10=0) | distinct codes | P(shared \\| d=0) |",
           "|---|---|---|---|---|---|---|---|---|"]
    order = ([f"{n}_s{s}" for n in ("CURRENT", "CPD") for s in (42, 43, 44)]
             + [x for pn in PANELS for x, _ in R[pn]["rows"]["tie"]])
    for eid in order:
        a = A[eid]
        t = a["ties"]
        L_.append(f"| {nm(eid)} | {a['tie']:.4f} | {a['stable']:.4f} | {a['stable_minus_tie']:+.4f} | {a['stable_rev']:.4f} | "
                  f"{a['legacy_all_queries']:.4f} | {t['share_q_ge10_at_d0']:.3f} | {t['distinct_gallery_codes_rate']:.3f} | "
                  f"{f4(t['P_label_shared_given_d0'])} |")
    L_ += ["", "## D2 — CUR-B endpoints (e009 = P; CUR-B e009 is byte-identical to CURRENT; e059 separate; no endpoint adoption)", "",
           "| seed | e004 tie / stable | e009 tie / stable | e059 tie / stable | e004−e009 tie [95 % query CI] | e059−e009 tie [CI] | "
           "P(d10=0) e004 / e009 / e059 |", "|---|---|---|---|---|---|---|"]
    for s in (42, 43, 44):
        d = o["D2"][f"s{s}"]
        ci = lambda b: f"{b['mean']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]"  # noqa: E731
        L_.append(f"| {s} | {d['e004']['tie']:.4f} / {d['e004']['stable']:.4f} | {d['e009']['tie']:.4f} / {d['e009']['stable']:.4f} | "
                  f"{d['e059']['tie']:.4f} / {d['e059']['stable']:.4f} | {ci(d['e004_minus_e009']['tie'])} | "
                  f"{ci(d['e059_minus_e009']['tie'])} | {d['e004']['P_d10_eq_0']:.3f} / {d['e009']['P_d10_eq_0']:.3f} / "
                  f"{d['e059']['P_d10_eq_0']:.3f} |")
    t3 = o["panels"]["top3"]
    L_ += ["", "## D3 — per concept (any-shared-label tie AP over the AP-valid queries carrying the concept; strata overlap)", "",
           "Top-3 rule: per panel, the 3 highest tie-aware GF rows of this pass (U0-FD has 2). "
           + "; ".join(f"{pn}: {', '.join(nm(x) for x in t3[pn])}" for pn in PANELS) + ". Full roster per concept in the JSON.", "",
           "Support (query population; groups overlap — multilabel):", "",
           "| concept | q n | g n | q prev | g prev | AP-valid | labels/q | share multi | top co-concept (share) | share with sky | "
           "chance AP |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    D3 = o["D3"]
    for cn in CONCEPTS:
        sp = D3["support"][cn]
        L_.append(f"| {cn} | {sp['query_support']} | {sp['gallery_support']} | {sp['query_prevalence']:.3f} | "
                  f"{sp['gallery_prevalence']:.3f} | {sp['ap_valid_queries']} | {sp['mean_labels_per_query']:.2f} | "
                  f"{sp['share_multilabel']:.2f} | {sp['top_co_concept']} ({sp['top_co_share']:.2f}) | {sp['share_with_sky']:.2f} | "
                  f"{sp['chance_ap']:.3f} |")
    cols = [x for pn in PANELS for x in t3[pn]]
    L_ += ["", "Per-concept AP (tie-aware):", "",
           "| concept | CUR s42 | CUR mean | CPD s42 | CPD mean | " + " | ".join(nm(x) for x in cols)
           + " | CUR s42 − B2 top3 | CUR s42 − Q4 top3 | CUR s42 − U0-FD |", "|---" * (8 + len(cols)) + "|"]
    for cn in CONCEPTS:
        L_.append(f"| {cn} | {D3['rows']['CURRENT_s42'][cn]:.4f} | {D3['rows']['CURRENT_seed_mean'][cn]:.4f} | "
                  f"{D3['rows']['CPD_s42'][cn]:.4f} | {D3['rows']['CPD_seed_mean'][cn]:.4f} | "
                  + " | ".join(f"{D3['rows'][x][cn]:.4f}" for x in cols)
                  + " | " + " | ".join(f"{D3['CURRENT_s42_minus_top3_mean'][pn][cn]:+.4f}" for pn in PANELS) + " |")
    L_ += ["", "## D4 — omit one 3-nt group from the distance (final GF code, no reprojection; a gain = adverse contribution under "
           "this intervention only)", "", "Slots of ours: " + "; ".join(SLOTS) + ". Baseline groups are arbitrary bit groups.", "",
           "| row | full | Δ omit 0 | Δ omit 1 | Δ omit 2 | Δ omit 3 | Δ omit 4 |", "|---|---|---|---|---|---|---|"]
    for eid, d in o["D4"].items():
        cells = []
        for j in range(5):
            b = d[f"omit_{j}"]["delta"]
            mark = "" if b["reading"] == "includes 0" else (" ↑" if b["reading"] == "above 0" else " ↓")
            cells.append(f"{b['mean']:+.4f}{mark}")
        L_.append(f"| {nm(eid)} | {d['full']:.4f} | " + " | ".join(cells) + " |")
    L_ += ["", "(↑ / ↓ = paired query-bootstrap 95 % interval above / below 0; unadjusted; query bootstrap is not seed uncertainty.)", "",
           "## D5 — label-oracle opportunity gap (best-case-within-ties AP − tie-expected AP; not attainable; labels never used for "
           "deployed reranking)", "",
           "| row | tie | best | worst | gap total | gap d=0 | gap other ties | d0 coverage (q) | d0 pooled purity (pairs) | "
           "disjoint d0 pairs/q | other ties: mixed share (groups) | other-tie purity |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for eid in order:
        a = A[eid]
        d0, ot = a["d0"], a["other_ties_in_top_R"]
        L_.append(f"| {nm(eid)} | {a['tie']:.4f} | {a['best_within_ties']:.4f} | {a['worst_within_ties']:.4f} | {a['gap_total']:.4f} | "
                  f"{a['gap_d0']:.4f} | {a['gap_other_ties']:.4f} | {d0['coverage']:.3f} ({d0['queries_with_d0_group']}/"
                  f"{d0['denominator_queries']}) | {f4(d0['pooled_purity'])} ({d0['d0_pairs']}) | {d0['label_disjoint_d0_pairs_per_query']:.3f} | "
                  f"{ot['share_mixed']:.3f} ({ot['groups']}) | {ot['pooled_purity']:.4f} |")
    L_ += ["", "## D6 — GF − RAW (same checkpoint and rows; tie-aware; where RAW is stored)", "",
           "CURRENT / CPD RAW = stageT2C raw codon of the deployed forward (K1, slot 0 raw); GF(raw) == final code re-checked in the "
           "manifest. CURRENT / CPD RAW for s43 / s44 and CUR-B RAW: not stored (unavailable).", "",
           "| row | RAW tie | GF tie | GF−RAW tie [95 % CI] | GF−RAW stable | P(d10=0) RAW → GF | distinct codes RAW → GF | edits/code q, g |",
           "|---|---|---|---|---|---|---|---|"]
    for gid, d in sorted(o["D6"].items(), key=lambda kv: (kv[1]["panel"] or "", kv[0])):
        b = d["gf_minus_raw_tie"]
        L_.append(f"| {nm(gid)} | {d['raw_tie']:.4f} | {d['gf_tie']:.4f} | {b['mean']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | "
                  f"{d['gf_minus_raw_stable']['mean']:+.4f} | {d['raw_P_d10_eq_0']:.3f} → {d['gf_P_d10_eq_0']:.3f} | "
                  f"{d['raw_distinct_gallery_codes_rate']:.3f} → {d['gf_distinct_gallery_codes_rate']:.3f} | "
                  f"{d['edits']['mean_per_code_query']:.2f}, {d['edits']['mean_per_code_gallery']:.2f} |")
    L_ += ["", "## D7 — seed spread (baseline seed variability not controlled)", "",
           "| model | metric | s42 | s43 | s44 | mean | sd | range |", "|---|---|---|---|---|---|---|---|"]
    for n in ("CURRENT", "CPD"):
        for m in ("tie", "stable"):
            d = o["D7"][n][m]
            L_.append(f"| {n} | {m} | {d['s42']:.4f} | {d['s43']:.4f} | {d['s44']:.4f} | {d['mean']:.4f} | {d['sd_ddof1']:.4f} | {d['range']:.4f} |")
    rr = M["reading_rules"]
    L_ += ["", "## Readings (pre-specified rules from the manifest; descriptive, no causal claim, no remedy decision)", ""]
    for h in ("H1", "H2", "H3", "H4", "H5", "H6"):
        L_.append(f"- **{h}: {o['readings'][h]}** — rule: {rr[h]}.")
    L_ += [f"- H2 (e059 vs e009): {o['readings']['H2_e059_vs_e009']}; H3 for CPD: {o['readings']['H3_CPD']}.", "",
           "Scope: validation only; one baseline seed (42); substitute caches for the NDB / native lanes (same feature cache dir as "
           "CURRENT); query bootstrap intervals are conditional on fixed checkpoints and unadjusted; CURRENT's natural-language "
           "interpretability is the primary objective and NUS label retrieval a utility check — a label-informed axis redesign is not "
           "justified by rank alone; no training arm, prompt revision, endpoint adoption or CGR run is authorised by this pass."]
    return "\n".join(L_) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--build-manifest", action="store_true")
    g.add_argument("--run", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.build_manifest:
        return build_manifest()
    return run()


if __name__ == "__main__":
    sys.exit(main())
