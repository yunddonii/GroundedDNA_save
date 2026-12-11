"""(2026-12-02 user item 2, review only) Where do exact duplicates of STORED gallery codes come from: low per-slot usage or
dependence between the 5 three-nucleotide groups (slots)? For each code set: per-group entropy (bits, max 6), and the distinct-code
rate of the observed codes vs codes resampled from the PRODUCT of the per-group marginals (same N; 20 draws, seed 0). If the
independent resample is already low, per-group usage limits distinctness; the gap (independent - observed) is due to dependence.
Same roster as col_ties.py (ours stored; baselines GF once). Usage: col_slots.py OUT.json"""
import json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageCOL")); sys.path.insert(0, os.path.join(TD, "stageRA"))
import col_ties as T  # noqa: E402
from slot_aware_projection import gf_batch_project_to_valid  # noqa: E402


def one(gc, rng):
    g = gc.reshape(len(gc), 5, 3).astype(np.int64); key = g[..., 0] * 16 + g[..., 1] * 4 + g[..., 2]   # [N, 5] in 0..63
    H, marg = [], []
    for m in range(5):
        p = np.bincount(key[:, m], minlength=64) / len(key); marg.append(p); nz = p[p > 0]; H.append(float(-(nz * np.log2(nz)).sum()))
    obs = len(np.unique(key, axis=0)) / len(key)
    ind = [len(np.unique(np.stack([rng.choice(64, len(key), p=marg[m]) for m in range(5)], 1), axis=0)) / len(key) for _ in range(20)]
    return {"H_per_group": [round(h, 3) for h in H], "H_sum": round(sum(H), 3), "distinct_observed": round(obs, 4),
            "distinct_if_independent": round(float(np.mean(ind)), 4), "gap_due_to_dependence": round(float(np.mean(ind)) - obs, 4)}


def main(out):
    assert not os.path.exists(out); rng = np.random.default_rng(0); rec = {}
    for ds in ("coco", "nus", "flickr"):
        r = {}
        for s in (42, 43, 44):
            for nm, p in (("CURRENT", f"{T.A2}/CURRENT_{ds}_s{s}.npz"), ("CPD", f"{TD}/stageTCX/score/out/codes/{ds}/{T.EP[ds]}/BASE_{ds}_s{s}.npz"), ("OFF", f"{T.A2}/OFF_{ds}_s{s}.npz")):
                r[f"{nm}_s{s}"] = one(np.load(p)["g_dna"], rng)
        for b in T.BL:
            z = np.load(f"{T.BLD[ds]}/{b}_estar.npz"); rr = gf_batch_project_to_valid(T.pack(z["g_bits"]), progress=False); assert rr["n_failed"] == 0
            r[f"{b}_s42"] = one(rr["projected_codes"], rng)
        rec[ds] = r; print(ds, flush=True)
    rec["script_sha256"] = T.sha(os.path.abspath(__file__)); json.dump(rec, open(out, "x"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
