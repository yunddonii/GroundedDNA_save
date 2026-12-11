"""Stage CS scoring (PREREGISTRATION_CS.md + Amendment 1). Tie-aware caption similarity of the Hamming top-k on COCO
validation (1000 queries vs 9000 opt_train gallery). Roster, metrics, bootstrap and gates are fixed in the pre-registration.
Usage: cs_score.py EMB.npz OUT_PREFIX [--fixtures-only]   (refuses to overwrite)"""
import hashlib, itertools, json, os, sys, time
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageRA"))
from slot_aware_projection import gf_batch_project_to_valid  # noqa: E402

A2 = os.path.join(TD, "stageSR/out/codes_attempt2_20261125")
TCX = os.path.join(TD, "stageTCX/score/out/codes/coco/e044")
BL = os.path.join(TD, "stageSR/baseline/out_s42/extract14")
CACHE = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"
BASELINES = ["bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc_paper"]
SEEDS = (42, 43, 44)
KS = (10, 50, 100)
B, BOOT_SEED = 2000, 20261202
OFF_PROVENANCE = {"checkpoints": {s: f"/home/yschoi/GroundedDNA/result/261101+mscoco_setting1_td1_coco_S2cK64G0OFFW15_N44_s{s}+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044" for s in (42, 43, 44)},
                  "source": "stageSR/out/extract_manifest_attempt2_20261125.json (arm OFF, coco)",
                  "args_diff_vs_CURRENT_s42": ["disable_text_supervision True vs False", "free_router none vs anchors", "lambda_anchor_distill 0 vs 1", "lambda_plan_distill 0 vs 1",
                                              "plan_distill_target premask vs postmask", "axis_center anchors vs none", "caption cache s2cap (captions_s2v3, whiten localOnly) vs v6c1f (axes_v6r3a, perSlot)", "ema_writer caption (key present only in OFF)"],
                  "args_diff_CPD_vs_CURRENT_s42": ["routing_plan_detach_pool True", "plus default-valued keys added by later parsers"],
                  "labels": {"CURRENT-OFF": "text-ON system vs stored text-OFF control (not pure text-only)", "CPD-OFF": "system-control comparison (different recipe)"}}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return p[p.index("images/"):]


# ---------------------------------------------------------------- tie-aware s@k
def s_at_k(dist, s, k):
    """dist, s: [Q, G]. Tie-aware: items with d < d_c count fully, the d_c group fills the remaining places with its mean s."""
    out = np.empty(len(dist))
    for i in range(len(dist)):
        d, v = dist[i], s[i]
        dc = np.partition(d, k - 1)[k - 1]
        lt = d < dc; eq = d == dc
        out[i] = (v[lt].sum() + (k - lt.sum()) * v[eq].mean()) / k
    return out


def s_at_k_stable_mutant(dist, s, k):
    """Deliberately wrong: first k in stable index order (must fail G4)."""
    return np.array([s[i][np.argsort(dist[i], kind="stable")[:k]].mean() for i in range(len(dist))])


def brute(d, v, k):
    """Exact expectation over all orders inside each tie group (enumerate permutations of the boundary group)."""
    order = np.argsort(d, kind="stable"); ds = d[order]; dc = ds[k - 1]
    lt = d < dc; grp = np.flatnonzero(d == dc); need = k - lt.sum()
    tot, n = 0.0, 0
    for comb in itertools.combinations(grp, need):
        tot += (v[lt].sum() + v[list(comb)].sum()) / k; n += 1
    return tot / n


def fixtures():
    rng = np.random.default_rng(7); res = {"brute_cases": 0, "max_err": 0.0, "mutant_max_err": 0.0}
    for _ in range(200):
        G = int(rng.integers(6, 12)); k = int(rng.integers(1, G))
        d = rng.integers(0, 3, G).astype(float); v = rng.normal(size=G)
        a = s_at_k(d[None], v[None], k)[0]; b = brute(d, v, k); m = s_at_k_stable_mutant(d[None], v[None], k)[0]
        res["max_err"] = max(res["max_err"], abs(a - b)); res["mutant_max_err"] = max(res["mutant_max_err"], abs(m - b)); res["brute_cases"] += 1
    # hand fixtures
    d = np.array([0, 1, 1, 1, 2.]); v = np.array([1., 0., 3., 6., 9.])      # boundary tie: k=2 -> (1 + mean(0,3,6)) / 2 = 2
    h1 = abs(s_at_k(d[None], v[None], 2)[0] - 2.0) < 1e-12
    d = np.zeros(5); v = np.array([1., 2., 3., 4., 10.])                   # all tied: any k -> overall mean 4
    h2 = all(abs(s_at_k(d[None], v[None], k)[0] - 4.0) < 1e-12 for k in (1, 3, 5))
    u = np.array([[1., 0.], [0., 1.]]); w = np.array([[1., 0.], [1., 0.]])   # pair mean vs centroid
    mq, mg = u.mean(0), w.mean(0); pair = mq @ mg                           # = mean of the 4 pair cosines = .5
    cen = (mq / np.linalg.norm(mq)) @ (mg / np.linalg.norm(mg))             # = .7071
    h3 = abs(pair - 0.5) < 1e-12 and abs(cen - 2 ** -0.5) < 1e-12
    res.update({"hand_boundary_tie": bool(h1), "hand_all_tied": bool(h2), "hand_pair_vs_centroid": bool(h3)})
    res["G4"] = bool(res["max_err"] <= 1e-9 and res["mutant_max_err"] > 1e-6 and h1 and h2 and h3)
    return res


# ---------------------------------------------------------------- roster
def hamming(qc, gc):
    D = np.zeros((len(qc), len(gc)), np.int16)
    for j in range(qc.shape[1]):
        D += (qc[:, j][:, None] != gc[:, j][None, :])
    return D


def pack(bits):
    p = np.asarray(bits).astype(np.int8).reshape(len(bits), 15, 2); return (2 * p[..., 0] + p[..., 1]).astype(np.int8)


def gf(bits, gates, name):
    r = gf_batch_project_to_valid(pack(bits), progress=False)
    gates.setdefault("G7", {})[name] = {"n_failed": int(r["n_failed"]), "compliance": float(r["compliance_rate"])}
    return r["projected_codes"].astype(np.int8)


def roster(gates):
    R, src = {}, {}
    for s in SEEDS:
        for nm, p in (("CURRENT", f"{A2}/CURRENT_coco_s{s}.npz"), ("CPD", f"{TCX}/BASE_coco_s{s}.npz"), ("OFF", f"{A2}/OFF_coco_s{s}.npz")):
            z = np.load(p); assert z["q_dna"].shape[1] == 15 and z["g_dna"].shape[1] == 15 and set(np.unique(z["q_dna"])) | set(np.unique(z["g_dna"])) <= {0, 1, 2, 3}, p; R[f"{nm}_s{s}"] = (z, z["q_dna"].astype(np.int8), z["g_dna"].astype(np.int8)); src[f"{nm}_s{s}"] = {"path": p, "sha256": sha(p), "repr": "stored final 15-nt (no re-projection)"}
    c = np.load(f"{A2}/CPD_coco_s42.npz"); z = R["CPD_s42"][0]
    gates["G5"] = bool((c["q_dna"] == z["q_dna"]).all() and (c["g_dna"] == z["g_dna"]).all())
    for b in BASELINES:
        p = f"{BL}/{b}_estar.npz"; z = np.load(p)
        assert z["q_bits"].shape[1] == 30 and set(np.unique(z["q_bits"])) <= {0, 1} and set(np.unique(z["g_bits"])) <= {0, 1}, b
        R[f"{b}_s42"] = (z, gf(z["q_bits"], gates, b + "_q"), gf(z["g_bits"], gates, b + "_g")); src[f"{b}_s42"] = {"path": p, "sha256": sha(p), "repr": "q_bits/g_bits -> pack -> GF once"}
    return R, src


# ---------------------------------------------------------------- main
def boot_diff(a, b, rng_idx):
    d = a - b; return float(d.mean()), [float(x) for x in np.percentile(d[rng_idx].mean(1), [2.5, 97.5])]


def main(emb, prefix, fixtures_only=False):
    t0 = time.time(); gates = {"G4_detail": fixtures()}; gates["G4"] = gates["G4_detail"]["G4"]
    if fixtures_only:
        print(json.dumps(gates)); return
    for ext in (".json", ".md"):
        assert not os.path.exists(prefix + ext), prefix + ext
    E = np.load(emb); paths = list(E["paths"]); M = E["mean_emb"].astype(np.float64)
    R, src = roster(gates)
    ref = R["CURRENT_s42"][0]; qp = [rel(p) for p in ref["q_paths"]]; gp = [rel(p) for p in ref["g_paths"]]
    ids = json.load(open(os.path.join(CACHE, "image_ids.json")))
    g1 = len(qp) == 1000 and len(gp) == 9000 and not (set(qp) & set(gp)) and paths == qp + gp
    g1 &= [ids[r] for r in ref["q_rows"]] == qp and [ids[r] for r in ref["g_rows"]] == gp
    for nm, (z, _, _) in R.items():
        g1 &= [rel(p) for p in z["q_paths"]] == qp and [rel(p) for p in z["g_paths"]] == gp
    gates["G1"] = bool(g1); gates["G2"] = {"min_caps": int(E["n_caps"].min()), "hist": {int(k): int(v) for k, v in zip(*np.unique(E["n_caps"], return_counts=True))}}
    ce32 = E["caption_emb"]; nrm = np.linalg.norm(ce32.astype(np.float64), axis=1); mn = np.linalg.norm(M, axis=1)
    gates["G8"] = {"finite": bool(np.isfinite(ce32).all() and np.isfinite(M).all()), "caption_norm_maxdev": float(np.abs(nrm - 1).max()),
                   "image_mean_norm_min": float(mn.min()), "pass": bool(np.isfinite(ce32).all() and np.isfinite(M).all() and np.abs(nrm - 1).max() <= 1e-4 and mn.min() > 0)}
    Mq, Mg = M[:1000], M[1000:]; S = Mq @ Mg.T
    # G3: pair-mean identity on 50 random pairs
    rng = np.random.default_rng(3); ce = E["caption_emb"].astype(np.float64); own = E["owner"]; err = 0.0
    for _ in range(50):
        i, j = int(rng.integers(1000)), int(rng.integers(9000))
        a, b = ce[own == i], ce[own == 1000 + j]; e_ = abs((a @ b.T).mean() - S[i, j]); err = float("inf") if not np.isfinite(e_) else max(err, e_)
    gates["G3"] = {"max_err": err, "pass": bool(err <= 1e-5)}
    gates["G7_pass"] = all(v["n_failed"] == 0 and v["compliance"] == 1.0 for v in gates["G7"].values())
    ok = gates["G1"] and gates["G2"]["min_caps"] >= 1 and gates["G3"]["pass"] and gates["G4"] and gates["G5"] and gates["G7_pass"] and gates["G8"]["pass"]
    if not ok:
        json.dump({"gates": gates, "status": "GATE_FAIL"}, open(prefix + ".json", "x"), indent=1, default=str); print("GATE FAIL", gates); sys.exit(3)
    Mqn, Mgn = Mq / np.linalg.norm(Mq, axis=1, keepdims=True), Mg / np.linalg.norm(Mg, axis=1, keepdims=True); SC = Mqn @ Mgn.T
    s_rand = S.mean(1)
    V = np.load(os.path.join(CACHE, "visual_global.f16.npy"), mmap_mode="r").astype(np.float64)
    vq, vg = V[ref["q_rows"]], V[ref["g_rows"]]; vq /= np.linalg.norm(vq, axis=1, keepdims=True); vg /= np.linalg.norm(vg, axis=1, keepdims=True)
    rows = {}
    def score(nm, Dm, kind):
        r = {"kind": kind}
        per = {k: s_at_k(Dm, S, k) for k in KS}
        r.update({f"s@{k}": float(per[k].mean()) for k in KS})
        r["s@10-s_rand"] = float((per[10] - s_rand).mean())
        r["centroid_s@10"] = float(s_at_k(Dm, SC, 10).mean())
        if kind == "hamming":
            d0 = (Dm == 0).sum(1); d10 = np.sort(Dm, axis=1)[:, 9]
            r["tie"] = {"share_q_ge10_at_d0": float((d0 >= 10).mean()), "median_d0_group": float(np.median(d0)),
                        "mean_d0_group": float(d0.mean()), "median_d_rank10": float(np.median(d10)),
                        "distinct_gallery_codes_per_9000": None}
        rows[nm] = r; return per[10]
    per10 = {}
    for nm, (z, qc, gc) in R.items():
        Dm = hamming(qc, gc); per10[nm] = score(nm, Dm, "hamming")
        rows[nm]["tie"]["distinct_gallery_codes_per_9000"] = float(len(np.unique(gc, axis=0)) / 9000)
    per10["CLIP_kNN"] = score("CLIP_kNN", -(vq @ vg.T), "continuous")
    per10["oracle"] = score("oracle", -S, "oracle")
    rows["random"] = {"kind": "random", **{f"s@{k}": float(s_rand.mean()) for k in KS}, "s@10-s_rand": 0.0, "centroid_s@10": float(SC.mean(1).mean())}
    den = rows["oracle"]["s@10"] - rows["random"]["s@10"]
    for nm, r in rows.items():
        if "s@10" in r:
            r["oracle_norm@10"] = (r["s@10"] - rows["random"]["s@10"]) / den if den >= .01 else None
    gates["G6"] = all(rows["oracle"][f"s@{k}"] >= rows[nm][f"s@{k}"] - 1e-12 for nm in rows for k in KS)
    if not gates["G6"]:
        json.dump({"gates": gates, "status": "GATE_FAIL_G6"}, open(prefix + ".json", "x"), indent=1, default=str); print("GATE FAIL G6"); sys.exit(3)
    brng = np.random.default_rng(BOOT_SEED); idx = brng.integers(0, 1000, (B, 1000))
    comps = {}
    for s in SEEDS:
        for a, b in (("CURRENT", "OFF"), ("CPD", "OFF"), ("CURRENT", "CPD")):
            comps[f"{a}_s{s} - {b}_s{s}"] = boot_diff(per10[f"{a}_s{s}"], per10[f"{b}_s{s}"], idx)
    for a in ("CURRENT", "CPD"):
        for b in BASELINES:
            comps[f"{a}_s42 - {b}_s42"] = boot_diff(per10[f"{a}_s42"], per10[f"{b}_s42"], idx)
    for a in ("CURRENT", "CPD", "OFF"):
        v = [rows[f"{a}_s{s}"]["s@10"] for s in SEEDS]; rows[f"{a}_3seed"] = {"kind": "summary", "s@10_mean": float(np.mean(v)), "s@10_sd": float(np.std(v, ddof=1))}
    reading = {}
    for a, b in (("CURRENT", "OFF"), ("CPD", "OFF"), ("CURRENT", "CPD")):
        ci = [comps[f"{a}_s{s} - {b}_s{s}"][1] for s in SEEDS]
        reading[f"{a} vs {b}"] = "higher" if all(c[0] > 0 for c in ci) else ("lower" if all(c[1] < 0 for c in ci) else "mixed")
    rec_off = OFF_PROVENANCE
    rec = {"off_provenance": rec_off, "prereg": {"path": os.path.join(TD, "stageCS/PREREGISTRATION_CS.md"), "sha256": sha(os.path.join(TD, "stageCS/PREREGISTRATION_CS.md"))},
           "emb": {"path": emb, "sha256": sha(emb)}, "script_sha256": sha(os.path.abspath(__file__)), "sources": src,
           "gates": gates, "rows": rows, "comparisons_s@10": comps, "reading": reading, "bootstrap": {"B": B, "seed": BOOT_SEED},
           "seconds": round(time.time() - t0, 1), "status": "OK"}
    json.dump(rec, open(prefix + ".json", "x"), indent=1, default=float)
    L = ["# Stage CS results — caption similarity of Hamming top-k (COCO validation 1000 vs opt_train 9000)", "",
         f"pre-registration sha {rec['prereg']['sha256'][:8]}; embeddings sha {rec['emb']['sha256'][:8]}; script sha {rec['script_sha256'][:8]}; "
         f"evaluator all-mpnet-base-v2 e8c3b32e; gates G1 {gates['G1']} G2 min {gates['G2']['min_caps']} G3 {gates['G3']['pass']} G4 {gates['G4']} G5 {gates['G5']} G6 {gates['G6']} G7 {gates['G7_pass']}", "",
         "| row | s@10 | s@10 - s_rand | oracle-norm@10 | s@50 | s@100 | centroid s@10 | q with >=10 at d=0 | median d=0 group | median d@10 | distinct gallery codes |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm, r in rows.items():
        if "s@10" not in r:
            continue
        t = r.get("tie"); on = r.get("oracle_norm@10")
        L.append(f"| {nm} | {r['s@10']:.4f} | {r['s@10-s_rand']:.4f} | {'NA' if on is None else f'{on:.3f}'} | {r['s@50']:.4f} | {r['s@100']:.4f} | {r['centroid_s@10']:.4f} | "
                 + (f"{t['share_q_ge10_at_d0']:.3f} | {t['median_d0_group']:.0f} | {t['median_d_rank10']:.0f} | {t['distinct_gallery_codes_per_9000']:.3f} |" if t else "- | - | - | - |"))
    L += ["", "3-seed s@10 (mean, SD): " + "; ".join(f"{a} {rows[a + '_3seed']['s@10_mean']:.4f} ({rows[a + '_3seed']['s@10_sd']:.4f})" for a in ("CURRENT", "CPD", "OFF")),
          "", "| paired difference of s@10 | mean | 95 % interval (query bootstrap, unadjusted) |", "|---|---|---|"]
    L += [f"| {k} | {v[0]:+.4f} | [{v[1][0]:+.4f}, {v[1][1]:+.4f}] |" for k, v in comps.items()]
    L += ["", "Labels: CURRENT - OFF = text-ON system vs the stored text-OFF control (args differ in text supervision and its dependent student-router / distillation terms, and also in axis_center none vs anchors and caption-cache paths; not a pure text-only effect). CPD - OFF = system-control comparison (CPD adds routing_plan_detach_pool). OFF checkpoints and the args diff: JSON off_provenance."]
    L += ["", "Reading (pre-registered, 3/3 seeds): " + "; ".join(f"{k}: {v}" for k, v in reading.items()),
          "", "Scope: an evaluator not trained in our pipeline (proxy), not human semantic truth; object words can dominate; reported apart from mAP@R / SR / FGR; "
          "baseline rows are seed 42 E* only (seed variation not covered); intervals conditional on the fixed checkpoints."]
    open(prefix + ".md", "x").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--fixtures-only" in sys.argv)
