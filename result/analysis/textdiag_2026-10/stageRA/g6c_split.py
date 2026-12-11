"""Diagnostic B (2026-11-01, supervision decision_g6c_collision_nus_20261101.txt item 5): post-fit centre re-estimation evaluated on a database the
centres were NOT fitted on. Run under postbio_score.py --mode BIOG:  postbio_score.py --mode BIOG -- g6c_split.py --result_dir E --ds DS --seed S --out OUT
opt_train rows are split once 50:50 (numpy default_rng(20261101) permutation). For fold A->B the HQ (alpha 1) / HQ0 (alpha 0) centres are fitted on
half A only (G6c procedure: 10 fixed mean-update steps from the trained codewords under the G6c metric; vocabulary and anchors = the existing G6c fit
assets of the same checkpoint), and retrieval uses the held-out validation queries against DB = half B; fold B->A the reverse. CURRENT uses the same
queries and DB halves. Reported per fold: global-first val mAP@R (scorer rule, cut-off unchanged), and on the DB half unique U/N and pair collision.
The base model has seen A ∪ B in training: this is not a non-transductive test of the whole model."""
import argparse, json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch                                   # noqa: E402
import g6c_hq as G                                          # noqa: E402  (worktree model module first, via codon_word_decoding)
import collision_cost as CC                                 # noqa: E402  (same imports: dataloaders, train / extraction / evaluation modules)
MS, DL, TR, EX, EV = G.MS, CC.DL, CC.TR, CC.EX, CC.EV
assert CC.MS is MS
SPLIT_SEED = 20261101


def pair_collision(codes):
    c = np.array(list(Counter(x.tobytes() for x in np.ascontiguousarray(codes)).values())); N = len(codes)
    return float((c * (c - 1)).sum()) / (N * (N - 1)), len(c) / N


def fit_centres(Z, C0, A, alpha, anchors):
    C = C0.clone(); diag = {}
    for m in range(1, 5):
        act = torch.arange(C0.shape[1]); Cm = C0[m].clone(); z = Z[:, m]; empty = 0
        for _ in range(G.ITERS):
            lab = G.hq_assign(z, Cm, anchors[m], alpha)
            for k in range(Cm.shape[0]):
                sel = lab == k
                if sel.any():
                    Cm[k] = z[sel].mean(0)
                else:
                    empty += 1
        C[m] = Cm; diag[m] = {"empty_cell_steps": empty, "cells_used_final": int(G.hq_assign(z, Cm, anchors[m], alpha).unique().numel())}
    return C, diag


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--ds", required=True); ap.add_argument("--seed", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    args, model = G.load_model(a.result_dir)
    am = model.quantizer.get_effective_active_mask()
    assert bool(am[1:].all()), "G6c fits had 64 active codewords on every local slot; this split test assumes the same"
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(opt_idx)); A = np.sort(perm[: len(perm) // 2]); B = np.sort(perm[len(perm) // 2:])
    mk = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, list(idx)), batch_size=args.batch_size, shuffle=False, num_workers=0)
    hqfit = torch.load(os.path.join(HERE, "g6c", f"hq_{a.ds}_base_s{a.seed}.pt"), weights_only=False)
    anchors = {1: {m: hqfit["slots"][m]["anchors"] for m in range(1, 5)}, 0: {m: None for m in range(1, 5)}}
    C0 = model.quantizer.get_effective_codebooks().detach().float().clone()
    qorig = MS.SemanticCodebookQuantizer.forward; state = {"C": None, "alpha": None, "calls": 0}; Zcap = []

    def qfwd(self, z):
        o = qorig(self, z)
        if self.training:
            raise RuntimeError("evaluation only")
        Zcap.append(z.detach().float())
        if state["C"] is None:
            return o
        o = dict(o); idx = o["codebook_indices"].clone(); qt = o["quantized_tokens_raw"].clone()
        for m in range(1, 5):
            Cm = state["C"][m].to(z.device); j = G.hq_assign(z[:, m].float(), Cm, anchors[state["alpha"]][m], state["alpha"])
            idx[:, m] = j; qt[:, m] = Cm[j].to(qt.dtype)
        o["codebook_indices"] = idx; o["quantized_tokens_raw"] = qt; o["quantized_tokens"] = qt; state["calls"] += 1
        return o
    MS.SemanticCodebookQuantizer.forward = qfwd
    dm = str(getattr(args, "dna_distance_mode", "base")); R = EV.resolve_map_at_r(args.dataset)
    ev = lambda q, db: float(EV.evaluate_retrieval(q, db, distance_mode=dm, precision_at_k_list=(1,), map_at_r=R)["mAP_at_R"])
    # CURRENT + deployment tokens of every opt row (one pass; the hook records the quantizer input)
    q_cur = EX.encode_split(model, mk(val_idx), "cpu", split_name="split-q"); Zcap.clear()
    db_cur = EX.encode_split(model, mk(opt_idx), "cpu", split_name="split-db"); Z = torch.cat(Zcap); Zcap.clear()
    assert len(Z) == len(opt_idx)
    out = {"result_dir": a.result_dir, "split_seed": SPLIT_SEED, "n_query": int(len(val_idx)), "half_sizes": [int(len(A)), int(len(B))], "R": int(R), "folds": {}}
    for fold, (F, T) in {"A_fit_B_db": (A, B), "B_fit_A_db": (B, A)}.items():
        res = {"CURRENT": {"mAP_at_R": ev(q_cur, CC_sub(db_cur, T))}}
        res["CURRENT"]["pair_collision"], res["CURRENT"]["unique"] = pair_collision(np.asarray(db_cur["base_indices"])[T])
        for alpha, lab in ((0, "HQ0"), (1, "HQ")):
            C, diag = fit_centres(Z[F], C0, F, alpha, anchors[alpha])
            state["C"], state["alpha"] = C, alpha
            q = EX.encode_split(model, mk(val_idx), "cpu", split_name=f"split-q-{lab}"); db = EX.encode_split(model, mk(opt_idx), "cpu", split_name=f"split-db-{lab}")
            Zcap.clear(); state["C"] = None
            pc, uq = pair_collision(np.asarray(db["base_indices"])[T])
            res[lab] = {"mAP_at_R": ev(q, CC_sub(db, T)), "pair_collision": pc, "unique": uq, "fit_diag": diag}
        for lab in ("HQ0", "HQ"):
            res[lab]["delta_mAP_vs_CURRENT"] = res[lab]["mAP_at_R"] - res["CURRENT"]["mAP_at_R"]
        out["folds"][fold] = res
    MS.SemanticCodebookQuantizer.forward = qorig; out["patched_quantizer_calls"] = state["calls"]
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("[g6c_split]", json.dumps({f: {k: round(v["mAP_at_R"], 4) for k, v in r.items()} for f, r in out["folds"].items()}), flush=True)


def CC_sub(ext, rows):
    n = len(ext["base_indices"])
    return {k: (v[rows] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in ext.items()}


if __name__ == "__main__":
    main()
