"""Terminal evaluation r1 comparison (2026-11-02; terminal_evaluation_plan_20261102.txt r1 + review_terminal_r1_source fixes). ONE function for
every arm and every baseline: global-first 15-nt codes (slot_aware_projection.gf_batch_project_to_valid, GC .40-.60, max run 3, compliance 1.0)
of the RAW base codes, mAP@R by scripts/apply_bio_projection.map_at_r (stable DB-order ties, R = 5000), U/N and pair collision
sum n_b (n_b - 1) / (N (N - 1)) on the same GF DB codes.
Conditions checked on the actual arrays (any failure -> that comparison UNESTABLISHED, never pass / fail):
- code budget: RAW and GF codes of query and DB are 15 nt;
- same images: every npz carries image_paths; canonical id = basename (unique within the split, else the last two path components; recorded);
  query / DB id sequences equal ours, the same SET in another order is re-ordered to our order (recorded); labels then equal row by row;
- seeds: each arm (ON, OFF) is exactly the distinct seeds {42, 43, 44}; ON - OFF is paired by seed; each of the 9 pinned baseline methods must
  have exactly seeds {42, 43, 44}, all comparable — otherwise no floor statement;
- cross-check: our values equal score_test_codes_gf's per-run bio_mAP_at_R (|diff| <= 1e-6) and bio_unique_db (|diff| <= 1e-9) with no
  projection failure; a mismatch or a missing scorer record holds the floor (no value is chosen).
Floor = best baseline method mean + .01 (3 seeds), judged only when every condition above holds.
  terminal_compare.py --ours_on D.. --ours_off D.. --baselines JOBS_TXT --dataset MSCOCO --gf_scores_json SCORES.json --out OUT.json
  terminal_compare.py selftest"""
import argparse, json, os, re, sys, tempfile
from collections import Counter

import numpy as np

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(WT, "result/analysis/textdiag_2026-10/stageRA"))
GC_LO, GC_HI, RUN, R, L_NT = 0.40, 0.60, 3, 5000, 15
SEEDS = {42, 43, 44}
METHODS = ("bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc-paper")   # the pinned BP-REPROJ matrix


def canon(paths):
    b = [os.path.basename(str(p)) for p in paths]
    if len(set(b)) == len(b):
        return b, "basename"
    t = ["/".join(str(p).replace("\\", "/").split("/")[-2:]) for p in paths]
    return (t, "last2") if len(set(t)) == len(t) else (None, "not unique")


def pair_stats(codes):
    n = np.array(list(Counter(r.tobytes() for r in np.ascontiguousarray(codes)).values()), dtype=np.int64); N = int(codes.shape[0])
    return {"N": N, "U_over_N": len(n) / N, "pair_collision": float((n * (n - 1)).sum()) / (N * (N - 1)) if N >= 2 else None}


def load(d):
    q, db = np.load(os.path.join(d, "extract_query.npz")), np.load(os.path.join(d, "extract_db.npz"))
    return {s: {k: np.asarray(z[k]) for k in z.files} for s, z in (("query", q), ("db", db))}


class _Npz:
    def __init__(self, d): self.d, self.files = d, list(d)
    def __getitem__(self, k): return self.d[k]


def score(x, ref_ids, ref_lab, get_base, map_at_r, gf):
    """Same-image check, 15-nt budget, GF codes, mAP@R, U/N / pair for one code set. Returns (dict | None, status)."""
    out = {}
    for s in ("query", "db"):
        if "image_paths" not in x[s] or "multi_hot_labels" not in x[s]:
            return None, f"UNESTABLISHED: {s} lacks image_paths / labels"
        ids, rule = canon(x[s]["image_paths"])
        if ids is None or len(ids) != len(ref_ids[s]) or set(ids) != set(ref_ids[s]):
            return None, f"UNESTABLISHED: {s} ids differ ({rule})"
        if ids != ref_ids[s]:
            pos = {k: i for i, k in enumerate(ids)}; perm = np.array([pos[k] for k in ref_ids[s]])
            x[s] = {k: v[perm] if hasattr(v, "shape") and v.shape[:1] == (len(ids),) else v for k, v in x[s].items()}; out[f"{s}_reordered"] = True
        if not np.array_equal(np.asarray(x[s]["multi_hot_labels"]).astype(np.int64), ref_lab[s]):
            return None, f"UNESTABLISHED: {s} labels differ row by row after the id match"
    raw = {s: get_base(_Npz(x[s])) for s in ("query", "db")}
    if any(raw[s].ndim != 2 or raw[s].shape[1] != L_NT for s in raw):
        return None, f"UNESTABLISHED: RAW code length {[tuple(raw[s].shape) for s in raw]} is not {L_NT} nt"
    z = {s: gf(raw[s], GC_LO, GC_HI, RUN) for s in ("query", "db")}
    if any(z[s]["compliance_rate"] != 1.0 or z[s]["projected_codes"].shape[1] != L_NT for s in z):
        return None, "UNESTABLISHED: GF codes not fully compliant or not 15 nt"
    out["mAP_at_R"] = float(map_at_r(z["query"]["projected_codes"], z["db"]["projected_codes"], ref_lab["query"], ref_lab["db"], R, device="cpu"))
    out.update({f"db_{k}": v for k, v in pair_stats(z["db"]["projected_codes"]).items()}); out["code_len"] = L_NT
    return out, "ok"


def seed_of(name, pat):
    m = re.search(pat, name)
    return int(m.group(1)) if m else None


def arm_ok(L):
    seeds = [r.get("seed") for r in L]
    return len(L) == 3 and set(seeds) == SEEDS and all(r["status"] == "ok" for r in L)


def run(a, get_base, map_at_r, gf, methods=METHODS):
    on, off = [load(d) for d in a.ours_on], [load(d) for d in (a.ours_off or [])]
    if not on:
        return {"status": "no ON runs"}
    ref_ids, ref_lab = {}, {}
    for s in ("query", "db"):
        if "image_paths" not in on[0][s]:
            return {"status": "UNESTABLISHED: our ON run lacks image_paths"}
        ref_ids[s], rule = canon(on[0][s]["image_paths"]); ref_lab[s] = np.asarray(on[0][s]["multi_hot_labels"]).astype(np.int64)
        if ref_ids[s] is None:
            return {"status": f"UNESTABLISHED: our ids not unique ({rule})"}
    sc = json.load(open(a.gf_scores_json)) if a.gf_scores_json and os.path.exists(a.gf_scores_json) else None
    scored = {}
    for r0 in (sc or {}).get("runs", []):
        d = str(r0["run"]).rstrip("/"); scored[os.path.basename(os.path.dirname(os.path.dirname(d))) + "__" + os.path.basename(d)] = r0
    res = {"canonical_rule": canon(on[0]["db"]["image_paths"])[1], "R": R, "policy": "global_first (gf_batch_project_to_valid)", "ours_on": [], "ours_off": [], "baselines": {}}
    for arm, X, dirs in (("ours_on", on, a.ours_on), ("ours_off", off, a.ours_off or [])):
        for x, d in zip(X, dirs):
            o, st = score(x, ref_ids, ref_lab, get_base, map_at_r, gf)
            rec = {"dir": d, "seed": seed_of(os.path.basename(d.rstrip("/")), r"_s(\d+)\+"), "status": st, **(o or {})}
            s0 = scored.get(os.path.basename(d.rstrip("/")))
            if o and s0:
                dm, du = abs(float(s0["bio_mAP_at_R"]) - o["mAP_at_R"]), abs(float(s0["bio_unique_db"]) - o["db_U_over_N"])
                pf = s0.get("proj_failed") or [1]
                rec["crosscheck"] = {"scorer_bio_mAP_at_R": s0["bio_mAP_at_R"], "scorer_bio_unique_db": s0["bio_unique_db"], "abs_diff_mAP": dm,
                                     "abs_diff_unique": du, "proj_failed": s0.get("proj_failed"),
                                     "ok": bool(dm <= 1e-6 and du <= 1e-9 and all(int(v or 0) == 0 for v in pf))}
            else:
                rec["crosscheck"] = {"ok": False, "reason": "no scorer record for this run" if o else "not comparable"}
            res[arm].append(rec)
    for line in open(a.baselines):
        name, cell = line.split()[:2]
        if f"_{a.dataset_key}_" not in name:
            continue
        meth = name.split("_")[1]; o, st = score(load(cell), ref_ids, ref_lab, get_base, map_at_r, gf)
        res["baselines"].setdefault(meth, []).append({"cell": cell, "seed": seed_of(name, r"seed(\d+)$"), "status": st, **(o or {})})
    base_ok = set(res["baselines"]) == set(methods) and all(arm_ok(res["baselines"][m]) for m in methods)
    cross_ok = all(r["crosscheck"]["ok"] for r in res["ours_on"] + res["ours_off"])
    if arm_ok(res["ours_on"]) and base_ok and cross_ok:
        bm = {m: float(np.mean([r["mAP_at_R"] for r in res["baselines"][m]])) for m in methods}
        best = max(bm, key=bm.get); on_mean = float(np.mean([r["mAP_at_R"] for r in res["ours_on"]]))
        res["floor"] = {"judged": True, "best_method": best, "best_mean": bm[best], "floor": bm[best] + .01, "ours_on_mean": on_mean,
                        "margin": on_mean - bm[best], "met": bool(on_mean >= bm[best] + .01)}
    else:
        res["floor"] = {"judged": False, "reason": f"ON seeds complete {arm_ok(res['ours_on'])}; all 9 baseline methods x 3 seeds comparable "
                                                   f"{base_ok}; scorer cross-check {cross_ok}"}
    if arm_ok(res["ours_on"]) and arm_ok(res["ours_off"]):
        by = lambda L: {r["seed"]: r["mAP_at_R"] for r in L}
        on_s, off_s = by(res["ours_on"]), by(res["ours_off"]); d = {s: on_s[s] - off_s[s] for s in sorted(SEEDS)}
        res["on_minus_off"] = {"per_seed": d, "mean": float(np.mean(list(d.values())))}
    else:
        res["on_minus_off"] = {"judged": False}
    res["status"] = "complete" if res["floor"]["judged"] else "incomplete"
    return res


def selftest():
    """Synthetic (no real data): judged when everything holds; not judged / UNESTABLISHED for a baseline without image_paths, ON with 2 seeds,
    a duplicated seed, a missing pinned method, 12-nt codes, a scorer mismatch or no scorer record; a permuted DB order is re-ordered; pair formula."""
    import apply_bio_projection as ABP
    from slot_aware_projection import gf_batch_project_to_valid as GF
    rng = np.random.default_rng(0); tmp = tempfile.mkdtemp(); ok = []
    paths = {"query": [f"/x/q{i}.jpg" for i in range(4)], "db": [f"/x/d{i}.jpg" for i in range(6)]}
    lab = {"query": rng.integers(0, 2, (4, 3)), "db": rng.integers(0, 2, (6, 3))}

    def mk(name, perm=None, no_paths=False, L=15):
        d = os.path.join(tmp, name); os.makedirs(d)
        for s in ("query", "db"):
            idx = np.arange(len(paths[s])) if (perm is None or s == "query") else perm
            f = {"base_indices": rng.integers(0, 4, (len(paths[s]), L))[idx], "multi_hot_labels": lab[s][idx]}
            if not no_paths:
                f["image_paths"] = np.asarray(paths[s])[idx]
            np.savez(os.path.join(d, f"extract_{s}.npz"), **f)
        return d

    def scores(dirs, bump=0.0):
        rows = []
        for d in dirs:
            o, _ = score(load(d), {s: canon(paths[s])[0] for s in paths}, {s: lab[s].astype(np.int64) for s in lab}, ABP.get_base, ABP.map_at_r, GF)
            rows.append({"run": os.path.join(tmp, os.path.basename(d).split("__")[0], "epoch_ckpt", "e044"), "bio_mAP_at_R": o["mAP_at_R"] + bump,
                         "bio_unique_db": o["db_U_over_N"], "proj_failed": [0, 0]})
        p = os.path.join(tmp, f"scores{len(os.listdir(tmp))}.json"); json.dump({"runs": rows}, open(p, "w")); return p

    def jobs(rows):
        p = os.path.join(tmp, f"jobs{len(os.listdir(tmp))}.txt")
        open(p, "w").write("".join(f"u0_{m}_mscoco_30b_seed{s} {d}\n" for m, ds in rows for s, d in zip((42, 43, 44), ds))); return p

    on = [mk(f"RUN_on_s{s}+bs__e044") for s in (42, 43, 44)]
    good = [mk(f"b{s}") for s in range(3)]; perm = [mk(f"p{s}", perm=np.array([5, 4, 3, 2, 1, 0])) for s in range(3)]
    nopath = [mk("nb0", no_paths=True), mk("nb1"), mk("nb2")]; short = [mk("sh0", L=12), mk("sh1"), mk("sh2")]
    A = lambda on_, jb, sj: argparse.Namespace(ours_on=on_, ours_off=[], baselines=jb, dataset_key="mscoco", gf_scores_json=sj)
    S = scores(on); M1, M2 = ("m1",), ("m1", "m2"); J = lambda r: r["floor"]["judged"]
    G = (ABP.get_base, ABP.map_at_r, GF)
    ok.append(J(run(A(on, jobs([("m1", good)]), S), *G, M1)) is True)
    r = run(A(on, jobs([("m1", good), ("m2", nopath)]), S), *G, M2)
    ok.append(J(r) is False and r["baselines"]["m2"][0]["status"].startswith("UNESTABLISHED"))
    ok.append(J(run(A(on[:2], jobs([("m1", good)]), S), *G, M1)) is False)                                   # n = 2
    dup = on[:2] + [mk("RUN_dup_s42+bs__e044")]
    ok.append(J(run(A(dup, jobs([("m1", good)]), scores(dup)), *G, M1)) is False)                            # duplicated seed
    ok.append(J(run(A(on, jobs([("m1", good)]), S), *G, M2)) is False)                                       # a pinned method missing
    r = run(A(on, jobs([("m1", short)]), S), *G, M1)
    ok.append(J(r) is False and r["baselines"]["m1"][0]["status"].startswith("UNESTABLISHED: RAW code length"))  # 12-nt codes
    ok.append(J(run(A(on, jobs([("m1", good)]), scores(on, bump=1e-3)), *G, M1)) is False)                   # scorer mismatch
    ok.append(J(run(A(on, jobs([("m1", good)]), None), *G, M1)) is False)                                    # no scorer record
    r = run(A(on, jobs([("m1", perm)]), S), *G, M1)
    ok.append(J(r) is True and r["baselines"]["m1"][0].get("db_reordered") is True)
    ok.append(pair_stats(np.array([[0, 1], [0, 1], [2, 3]]))["pair_collision"] == 2 / 6 and pair_stats(np.array([[1, 1]]))["pair_collision"] is None)
    return ok


def main():
    if sys.argv[1:2] == ["selftest"]:
        r = selftest(); print(f"[terminal_compare selftest] {sum(r)} of {len(r)}: {r}"); return 0 if all(r) else 1
    import apply_bio_projection as ABP
    from slot_aware_projection import gf_batch_project_to_valid
    ap = argparse.ArgumentParser(); ap.add_argument("--ours_on", nargs="+", required=True); ap.add_argument("--ours_off", nargs="*")
    ap.add_argument("--baselines", required=True); ap.add_argument("--dataset", required=True, choices=["MSCOCO", "NUSWIDE", "Flickr25k"])
    ap.add_argument("--out", required=True); ap.add_argument("--gf_scores_json", required=True); a = ap.parse_args()
    a.dataset_key = {"MSCOCO": "mscoco", "NUSWIDE": "nuswide", "Flickr25k": "flickr25k"}[a.dataset]
    res = run(a, ABP.get_base, ABP.map_at_r, gf_batch_project_to_valid); res["dataset"] = a.dataset
    json.dump(res, open(a.out, "w"), indent=1, default=float); print(json.dumps({k: res.get(k) for k in ("status", "floor", "on_minus_off")}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
