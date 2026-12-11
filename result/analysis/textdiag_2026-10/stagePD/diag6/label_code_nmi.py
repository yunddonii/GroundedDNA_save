"""Addendum P reading P4 (2026-10-20; labels evaluation-only): label information carried by each slot's DEPLOYED codon, per run.

The diag5 `label_concepts.py --codes` measure, kept per run instead of averaged over seeds: for every dataset label and every slot
(0 global, 1..4 local) of the deployed codes on the held-out rows (train_all - opt_train, the A3 validation rows), the normalised mutual
information of the binary label with the slot codon minus its mean over 5 label shuffles (seed 1234; plug-in bias). Codes come from
seed_stability.codes_for (no captions at test time; the run's own cache). Usage:
  label_code_nmi.py --dataset nus|coco --runs RUN_OR_EPOCH_DIR ... --out OUT.json
"""
import argparse, json, os, sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stagePD")); sys.path.insert(0, os.path.join(TD, "stagePD", "diag5")); sys.path.insert(0, os.path.join(TD, "stageS0"))
import seed_stability as SS          # noqa: E402  (imports the worktree model first and asserts it)
import label_concepts as LC          # noqa: E402

DS = "/home/yschoi/GroundedDNA/dataset"
SPLIT = {"coco": f"{DS}/MSCOCO/setting1/train.txt", "nus": f"{DS}/NUSWIDE/setting1/train.txt", "flickr25k": f"{DS}/Flickr25k/setting1/train.txt"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=["coco", "nus", "flickr25k"])
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    names = LC.coco_labels() if a.dataset == "coco" else list((LC.FLICKR if a.dataset == "flickr25k" else LC.NUS).keys())
    lab_by_path = {}
    for line in open(SPLIT[a.dataset]):
        p = line.split(); lab_by_path[p[0]] = np.array([int(x) for x in p[1:]], dtype=np.int64)
    out = {"dataset": a.dataset, "labels": names, "runs": {}}
    for rd in a.runs:
        args = SS.parse_args_txt(os.path.join(rd, "args.txt")); cache = args.siglip2_feature_cache_dir
        ids = json.load(open(os.path.join(cache, "image_ids.json")))
        opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
        val = sorted(set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy"))) - opt)
        rows, cw, cd, _ = SS.codes_for(rd, dev)
        assert rows == val, "held-out rows differ from the sorted A3 validation rows"
        Y = np.stack([lab_by_path[str(ids[r])] for r in val]); assert Y.shape[1] == len(names), (Y.shape, len(names))
        codon = cd[:, :, 0] * 16 + cd[:, :, 1] * 4 + cd[:, :, 2]
        rng = np.random.default_rng(1234); perms = [rng.permutation(len(val)) for _ in range(5)]

        def corr(y, c):
            v = LC.nmi_binary(y, c)
            if v is None:
                return None
            return v - float(np.mean([LC.nmi_binary(y[pp], c) for pp in perms]))
        res = {n: [None if (v := corr(Y[:, j], codon[:, m])) is None else round(float(v), 5) for m in range(codon.shape[1])] for j, n in enumerate(names)}
        out["runs"][rd] = {"cache": cache, "n_rows": len(val), "nmi_corrected_per_slot": res}
        print(os.path.basename(rd.rstrip("/")), {n: res[n] for n in names[:4]}, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
