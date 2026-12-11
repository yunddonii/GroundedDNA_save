"""Diagnostic A (2026-11-01, supervision decision_g6c_collision_nus_20261101.txt item 4): retrieval cost of exact DNA collisions.
Run under postbio_score.py --mode BIOG (global-first DNA):  postbio_score.py --mode BIOG -- collision_cost.py --result_dir EPOCH_DIR --out OUT.json
For every held-out query the final-DNA Hamming ranking is the scorer's own (evaluation_siglip2._compute_distance, argsort kind="stable").
EXACT_BUCKET: DB images with an identical 15-nt code form a group; the rank positions the group occupies in that query's ranking are kept and only
the order of its members inside those positions changes: stable (current), random seeds 0 / 1 / 2, oracle positive-first / negative-first
(the query's relevance), feature (image-only pre-VQ tokens: per-slot L2-normalised cosine, equal-weight mean over the 5 slots, high first).
ALL_HAMMING_TIES (separate table): the same orders inside groups of equal query distance (different codes included). mAP@R = evaluation_siglip2._ap_at_r
with the scorer's cut-off. Oracle / feature use information outside the DNA: diagnostics only."""
import argparse, json, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import extraction_siglip2 as EX                             # noqa: E402
import evaluation_siglip2 as EV                             # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
for _m in (MS, DL, TR, EX, EV):
    assert _m.__file__.startswith(WT + "/"), _m.__file__


def reorder(order, group, key):
    """Keep the positions each group occupies in `order`; inside a group place members by descending key (ties: stable by position)."""
    n = len(order); rank = np.empty(n, dtype=np.int64); rank[order] = np.arange(n)
    by_pos = np.lexsort((rank, group))                     # members of each group in rank order -> their positions
    by_key = np.lexsort((rank, -key, group))               # members of each group by key (desc), ties by rank
    new = np.empty(n, dtype=np.int64); new[rank[by_pos]] = by_key
    return new


def selftest():
    # 6 items; codes A A B A C B; distances all equal except C; stable order 0..5 by distance
    d = np.array([1, 1, 2, 1, 0, 2]); order = np.argsort(d, kind="stable")          # [4, 0, 1, 3, 2, 5]
    group = np.array([0, 0, 1, 0, 2, 1]); key = np.array([0., 5., 1., 9., 0., 3.])
    new = reorder(order, group, key)
    assert list(new) == [4, 3, 1, 0, 5, 2], new                                       # group A positions 1,2,3 get 3,1,0; B positions 4,5 get 5,2
    rel = np.array([0, 0, 0, 1, 0, 0]); pos_first = reorder(order, group, rel.astype(float)); assert list(pos_first[:2]) == [4, 3], pos_first
    assert list(reorder(order, group, np.zeros(6))) == list(order)                   # all-equal key = stable order
    print("[collision_cost] selftest passed", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    selftest()
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(a.result_dir, "model_state_dict.pth")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    mk = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
    feats = []; morig = MS.SigLIP2SemanticOTModel.forward

    def mfwd(self, *x, **kw):
        o = morig(self, *x, **kw)
        if not self.training and kw.get("cached_text_part_raw") is None:
            feats.append(o["quantizer_input"].detach().float())
        return o
    MS.SigLIP2SemanticOTModel.forward = mfwd
    q = EX.encode_split(model, mk(val_idx), "cpu", split_name="cc-q"); fq = torch.cat(feats); feats.clear()
    db = EX.encode_split(model, mk(opt_idx), "cpu", split_name="cc-db"); fd = torch.cat(feats); feats.clear()
    MS.SigLIP2SemanticOTModel.forward = morig
    assert len(fq) == len(q["base_indices"]) and len(fd) == len(db["base_indices"])
    dm = str(getattr(args, "dna_distance_mode", "base")); R = EV.resolve_map_at_r(args.dataset)
    ref = EV.evaluate_retrieval(q, db, distance_mode=dm, precision_at_k_list=(1,), map_at_r=R)["mAP_at_R"]
    qn = torch.nn.functional.normalize(fq, dim=-1); dn = torch.nn.functional.normalize(fd, dim=-1)
    S = torch.einsum("qmd,nmd->qn", qn, dn).numpy() / qn.shape[1]                     # equal-weight mean of the 5 slot cosines
    _, group = np.unique(np.asarray(db["base_indices"]), axis=0, return_inverse=True); group = group.reshape(-1)
    qmh = np.asarray(q["multi_hot_labels"]).astype(np.float32); dmh = np.asarray(db["multi_hot_labels"]).astype(np.float32)
    D = EV._compute_distance(np.asarray(q["base_indices"]), np.asarray(db["base_indices"]), q.get("hash_2bit"), db.get("hash_2bit"), mode=dm)
    REL = EV._compute_relevance(None, None, qmh, dmh, threshold=0.0)
    variants = ["stable", "random0", "random1", "random2", "oracle_pos_first", "oracle_neg_first", "feature"]
    res = {"EXACT_BUCKET": {v: [] for v in variants}, "ALL_HAMMING_TIES": {v: [] for v in ("stable", "random0", "oracle_pos_first", "oracle_neg_first", "feature")}}
    rngs = {f"random{i}": np.random.default_rng(i) for i in range(3)}
    for i in range(D.shape[0]):
        d, r = D[i], REL[i].astype(np.int64); order = np.argsort(d, kind="stable")
        keys = {"stable": np.zeros(len(d)), "oracle_pos_first": r.astype(float), "oracle_neg_first": -r.astype(float), "feature": S[i]}
        for k in ("random0", "random1", "random2"):
            keys[k] = rngs[k].random(len(d))
        for v in variants:
            res["EXACT_BUCKET"][v].append(EV._ap_at_r(r[reorder(order, group, keys[v])], R=int(R)))
        for v in res["ALL_HAMMING_TIES"]:
            res["ALL_HAMMING_TIES"][v].append(EV._ap_at_r(r[reorder(order, d.astype(np.int64), keys[v])], R=int(R)))
    out = {"result_dir": a.result_dir, "n_query": int(D.shape[0]), "n_db": int(D.shape[1]), "R": int(R), "scorer_mAP_at_R": float(ref),
           "EXACT_BUCKET": {v: float(np.mean(x)) for v, x in res["EXACT_BUCKET"].items()},
           "ALL_HAMMING_TIES": {v: float(np.mean(x)) for v, x in res["ALL_HAMMING_TIES"].items()},
           "db_groups": int(group.max() + 1), "db_rows_in_multi_member_groups": int((np.bincount(group)[group] > 1).sum())}
    out["control_stable_equals_scorer"] = bool(abs(out["EXACT_BUCKET"]["stable"] - ref) < 1e-12)
    json.dump(out, open(a.out, "w"), indent=1); print("[collision_cost]", json.dumps({k: out[k] for k in ("scorer_mAP_at_R", "EXACT_BUCKET", "control_stable_equals_scorer")}), flush=True)
    if not out["control_stable_equals_scorer"]:
        sys.exit(4)


if __name__ == "__main__":
    main()
