"""Q2 (2026-12-10, user order): Flickr interpretability BU0 vs BU0TW with the confirmed label columns (PRENOTE_TW_ANALYSIS_20261210.md).

CPU only. Stored stage-TW Flickr validation codes; scorer stageSR/sr_score.score_model imported unchanged. Axes are built from
setting1 train.txt labels (sr_data.train_split) -- sr_axes.build_axes is NOT called (it reads the official split files).
Step 1 (positive control): old grouping (sr_data.GROUPS flickr, provisional flag and graded axes as stored) must reproduce the stored
TW Flickr score JSONs exactly (models + bootstrap). Any difference -> exit 3 before step 2.
Step 2: closed-definition grouping (object -> slot 1, condition -> slot 2, scene -> slot 4; portrait / plant_life excluded),
provisional flag off, graded nDCG over the three groups; paired bootstrap as sr_score.main (1,000, seed 0).
Usage: q2_flickr_rescore.py OUT_DIR
"""
import hashlib, json, os, sys
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageSR"))
import sr_data as D      # noqa: E402
import sr_axes as AX     # noqa: E402
import sr_metrics as SM  # noqa: E402
import sr_score as S     # noqa: E402

DS = "flickr"
EPS = ("e009", "e059")
SEEDS = (42, 43, 44)
STORED = os.path.join(TD, "stageTW/sr/out/score/F3/flickr")
NEW_GROUPS = {
    "object": ["people", "car", "female", "male", "baby", "animals", "dog", "bird", "tree", "flower", "food", "structures", "transport"],
    "condition": ["sky", "clouds", "sunset", "night"],
    "scene": ["indoor", "sea", "lake", "river", "water"],
}
EXCLUDED = ["portrait", "plant_life"]
OWN = {"object": 1, "condition": 2, "scene": 4}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def axes_from(groups, prov):
    paths, lab = D.train_split(DS)
    cols = D.FLICKR_COLUMNS
    assert lab.shape[1] == len(cols) == 24, lab.shape
    axes = {}
    for g, members in groups.items():
        axes[g] = {"M": lab[:, [cols.index(m) for m in members]].astype(bool), "vocab": list(members), "provisional": prov}
    axes["_paths"] = paths
    axes["_labels"] = lab
    return axes


def score_pair(axes, stored):
    names = list(stored["models"])                       # e.g. BU0TW_s42, BU0_s42
    base = [k[len("bootstrap_vs_"):] for k in stored if k.startswith("bootstrap_vs_")]
    assert len(base) == 1, base
    base = base[0]
    loaded = {}
    for n in names:
        p = stored["inputs"][n]["path"]
        assert sha(p) == stored["inputs"][n]["sha256"], f"code file changed: {p}"
        loaded[n] = dict(np.load(p))
    S.check_same_population(loaded, axes["_paths"], D.DS_ROOT[DS])
    models, perq = {}, {}
    for n in names:
        models[n], perq[n] = S.score_model(DS, axes, loaded[n], None)
    boot = {n: {k: SM.paired_bootstrap(perq[n][k], perq[base][k], n_boot=1000, seed=0) for k in perq[n]}
            for n in perq if n != base}
    return models, boot, base, loaded, perq


def jround(x):
    return json.loads(json.dumps(x))


def deep_eq(a, b, path="", diffs=None):
    """Exact equality after a JSON round trip; NaN equals NaN (separately parsed NaN floats are distinct objects)."""
    if diffs is None:
        diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append(f"{path}: keys differ {sorted(set(a) ^ set(b))[:5]}")
        for k in set(a) & set(b):
            deep_eq(a[k], b[k], f"{path}/{k}", diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            deep_eq(x, y, f"{path}[{i}]", diffs)
    elif isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        pass
    elif type(a) is not type(b) or a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")
    return diffs


def u1_own(z, axes, axis, slot):
    """P(same own-slot codon | judged on the axis, no shared label) and E1 / precision recomputed (pair counts)."""
    q, g = S.split_query_gallery(z["q_paths"], z["g_paths"], axes["_paths"], D.DS_ROOT[DS])
    share, judged = AX.share_judged(axes[axis], q, g)
    qc, gc = S.codon_id(z["q_slot"])[:, slot], S.codon_id(z["g_slot"])[:, slot]
    eq = qc[:, None] == gc[None, :]
    ns = judged & ~share
    return {"U1": float((eq & ns).sum() / max(ns.sum(), 1)), "U1_support": int(ns.sum()),
            "E1": float((eq & share).sum() / max(share.sum(), 1)), "E1_support": int(share.sum()),
            "precision": float((eq & share).sum() / max((eq & judged).sum(), 1)), "precision_support": int((eq & judged).sum())}


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    # ---- step 1: positive control (stored module settings) ----
    assert AX.PROVISIONAL == {"flickr"} and AX.GRADED_AXES["flickr"] == ["object", "scene"], (AX.PROVISIONAL, AX.GRADED_AXES)
    old = axes_from(D.GROUPS[DS], True)
    pc = {}
    ok_all = True
    for ep in EPS:
        for s in SEEDS:
            sp = os.path.join(STORED, ep, f"flickr_BU0TW_vs_BU0_s{s}.json")
            stored = json.load(open(sp))
            models, boot, base, _, _ = score_pair(old, stored)
            dm = deep_eq(jround(models), stored["models"])
            db = deep_eq(jround(boot), stored[f"bootstrap_vs_{base}"])
            m_ok, b_ok = not dm, not db
            pc[f"{ep}_s{s}"] = {"stored": sp, "stored_sha256": sha(sp), "models_equal": m_ok, "bootstrap_equal": b_ok,
                                "first_diffs": (dm + db)[:10]}
            ok_all &= m_ok and b_ok
            print(f"[pc] {ep} s{s} models_equal={m_ok} bootstrap_equal={b_ok}", flush=True)
    rec = {"positive_control": pc, "positive_control_pass": bool(ok_all),
           "scorer_sha256": {"sr_score": sha(S.__file__), "sr_axes": sha(AX.__file__), "sr_metrics": sha(SM.__file__),
                             "sr_data": sha(D.__file__), "this": sha(os.path.abspath(__file__))}}
    if not ok_all:
        json.dump(rec, open(os.path.join(out_dir, "q2_flickr_rescore.json"), "x"), indent=1)
        print("[pc] FAIL -> step 2 not run")
        sys.exit(3)
    # ---- step 2: closed-definition grouping ----
    grouped = sorted(sum(NEW_GROUPS.values(), []) + EXCLUDED)
    assert grouped == sorted(D.FLICKR_COLUMNS), "groups + excluded do not partition the columns"
    AX.PROVISIONAL = set()
    AX.GRADED_AXES["flickr"] = ["object", "condition", "scene"]
    new = axes_from(NEW_GROUPS, False)
    res = {}
    perq_all = {}
    for ep in EPS:
        for s in SEEDS:
            stored = json.load(open(os.path.join(STORED, ep, f"flickr_BU0TW_vs_BU0_s{s}.json")))
            models, boot, base, loaded, perq = score_pair(new, stored)
            # negative control: the regrouping must change the scorer output (else the new axes were not used)
            assert deep_eq(jround(models), stored["models"]), f"{ep} s{s}: new grouping reproduced the old output"
            extra = {n: {ax: u1_own(loaded[n], new, ax, OWN[ax]) for ax in OWN} for n in loaded}
            res[f"{ep}_s{s}"] = {"inputs": stored["inputs"], "models": models, f"bootstrap_vs_{base}": boot, "own_pairs_recount": extra}
            for n, d in perq.items():
                for k, v in d.items():
                    perq_all[f"{ep}::{n}::{k}"] = np.asarray([np.nan if x is None else x for x in v], dtype=np.float64)
            print(f"[new] {ep} s{s} done", flush=True)
    rec.update({"grouping": NEW_GROUPS, "excluded": EXCLUDED, "own_slot": OWN, "graded_axes": AX.GRADED_AXES["flickr"],
                "provisional": False, "results": res})
    with open(os.path.join(out_dir, "q2_flickr_rescore.json"), "x") as f:
        json.dump(rec, f, indent=1)
    np.savez(os.path.join(out_dir, "q2_flickr_rescore_perquery.npz"), **perq_all)
    print("wrote", os.path.join(out_dir, "q2_flickr_rescore.json"))


if __name__ == "__main__":
    main()
