"""(2026-11-30 user order item 5) validation label-disjoint pair collision.
Population: the opt_train GALLERY of the SR validation split (COCO 9000 / NUS 9450 / Flickr 4500 images), all unordered pairs i<j.
A collision = two images with the identical final 15-nt DNA code. Pairs are split by the dataset's multi-hot labels:
  shared   = both images labelled and sharing >= 1 label
  disjoint = both images labelled and sharing NO label            <- the requested quantity
  unlabelled pairs (an image with no label) are counted separately and excluded from both.
Per code: U/N (unique codes / N), P(collide) over all pairs, P(collide | shared), P(collide | disjoint), the share of colliding
labelled pairs that are disjoint, and counts.
Codes (stored arrays only; no model, no forward):
  ours      stageSR/out/codes_attempt2_20261125/<ARM>_<ds>_s<seed>.npz  g_dna (final BIOG 15-nt): CURRENT s42-44, CPD s42, OFF s42-44
  baselines seed-42 E* rows: COCO stageSR/baseline/out_s42/extract14/<m>_estar.npz; NUS / Flickr stageSR/baseline/dna_nf/out_20261129/
            extract/<ds>/<m>_estar.npz; native bits g_bits -> 'pack' (bit pairs -> 15 bases) -> 'packbio' (dp_base_hamming_v1
            projection to the same constraints, GC .40-.60, max run 3); packbio is the reported code (same as the validation SRB-DNA
            tables), pack is shown as a control column.
Usage: ldc.py --out OUT.json"""
import argparse, hashlib, json, os, sys, time
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, "/home/yschoi/gdna_textdiag")
from dna_utils.bio_constraints import batch_project_to_valid, is_valid_batch  # noqa: E402
OURS = os.path.join(TD, "stageSR/out/codes_attempt2_20261125")
BASE = {"coco": os.path.join(TD, "stageSR/baseline/out_s42/extract14"),
        "nus": os.path.join(TD, "stageSR/baseline/dna_nf/out_20261129/extract/nus"),
        "flickr": os.path.join(TD, "stageSR/baseline/dna_nf/out_20261129/extract/flickr")}
METHODS = ["crovca", "sdc_paper", "oh", "cibhash", "bihalf", "cimon", "mls3rduh", "greedyhash", "hhch"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pack(bits01):
    b = np.asarray(bits01).astype(np.int8); assert b.ndim == 2 and b.shape[1] == 30 and np.isin(b, (0, 1)).all()
    p = b.reshape(b.shape[0], 15, 2); return (2 * p[..., 0] + p[..., 1]).astype(np.int8)


def key(dna):
    d = np.asarray(dna).astype(np.int64); assert d.shape[1] == 15 and d.min() >= 0 and d.max() <= 3
    return (d * (4 ** np.arange(15, dtype=np.int64))).sum(1)


def stats(k, lab):
    N = len(k); labelled = lab.sum(1) > 0
    iu = np.triu_indices(N, 1)
    eq = (k[:, None] == k[None, :])[iu]
    sh = ((lab.astype(np.int32) @ lab.T.astype(np.int32)) > 0)[iu]
    both = (labelled[:, None] & labelled[None, :])[iu]
    shared, disj = both & sh, both & ~sh
    n_all, n_sh, n_dj = eq.size, int(shared.sum()), int(disj.sum())
    c_all, c_sh, c_dj = int(eq.sum()), int((eq & shared).sum()), int((eq & disj).sum())
    c_unl = int((eq & ~both).sum())
    return {"N": N, "n_labelled": int(labelled.sum()), "unique_over_N": len(np.unique(k)) / N,
            "pairs": n_all, "pairs_shared": n_sh, "pairs_disjoint": n_dj, "pairs_unlabelled": int((~both).sum()),
            "coll": c_all, "coll_shared": c_sh, "coll_disjoint": c_dj, "coll_unlabelled": c_unl,
            "p_coll": c_all / n_all, "p_coll_shared": c_sh / max(n_sh, 1), "p_coll_disjoint": c_dj / max(n_dj, 1),
            "disjoint_share_of_labelled_collisions": c_dj / max(c_sh + c_dj, 1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    assert not os.path.exists(a.out), a.out
    rec = {"created": time.strftime("%F %T %Z"), "inputs": {}, "results": {}}
    for ds in ("coco", "nus", "flickr"):
        res = {}; ref_paths = None; ref_lab = None
        for arm, seeds in (("CURRENT", (42, 43, 44)), ("CPD", (42,)), ("OFF", (42, 43, 44))):
            for s in seeds:
                p = os.path.join(OURS, f"{arm}_{ds}_s{s}.npz"); z = np.load(p)
                if ref_paths is None:
                    ref_paths, ref_lab = z["g_paths"], z["g_labels"]
                assert (z["g_paths"] == ref_paths).all() and (z["g_labels"] == ref_lab).all(), (p, "population differs")
                rec["inputs"][f"{ds}/{arm}_s{s}"] = [p, sha(p)]
                res[f"{arm}_s{s}"] = stats(key(z["g_dna"]), z["g_labels"])
        for m in METHODS:
            p = os.path.join(BASE[ds], f"{m}_estar.npz")
            if not os.path.isfile(p):
                res[m] = {"missing": p}; continue
            z = np.load(p)
            gp = [os.path.basename(x) for x in z["g_paths"]]; rp = [os.path.basename(x) for x in ref_paths]
            assert gp == rp and (z["g_labels"] == ref_lab).all(), (p, "population differs")
            rec["inputs"][f"{ds}/{m}_estar"] = [p, sha(p)]
            pk = pack(z["g_bits"]); pb = batch_project_to_valid(pk, progress=False)["projected_codes"].astype(np.int8)
            assert is_valid_batch(pb).all()
            r = stats(key(pb), z["g_labels"]); r["pack_control"] = {k: v for k, v in stats(key(pk), z["g_labels"]).items()
                                                                    if k in ("unique_over_N", "p_coll", "p_coll_disjoint")}
            res[m] = r
        rec["results"][ds] = res
        print(ds, "done", time.strftime("%T"), flush=True)
    json.dump(rec, open(a.out, "x"), indent=1)


if __name__ == "__main__":
    main()
