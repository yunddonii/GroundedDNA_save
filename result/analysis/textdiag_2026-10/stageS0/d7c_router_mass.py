"""D7c — where does the TRAINED B1 router send each local slot? (Stage S0; rules in PREREGISTRATION.md)

For the D7b target rows (held-out COCO images whose C_primary_object caption names an annotated category),
loads a B1 MS-COCO checkpoint and runs the caption-routed forward (train mode, frozen quantizer, captions in) and
the deployed forward (eval, codebook-mean anchors) with d4d6_train_vs_deploy.forward. Slot weights
w_m(p) = P[p, m] / sum_p P[p, m] from `local_routing_matrix` [n, 196, 4]; mass ratio on the target mask
= sum_p w_m(p) cov_p / mean_p cov_p (chance 1). Reports slot 1 (primary object), the mean of slots 2-4, and the
paired difference, with image bootstrap CIs.
Usage: d7c_router_mass.py --targets d7_targets.npz --out d7c.json RUN_DIR [RUN_DIR ...]
"""
import argparse, json, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TD, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, TD)
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
# Import every project module from THIS worktree before slot_role_probe (it prepends the main tree).
import model_siglip2 as MS                 # noqa: E402
import dataloaders as DL                   # noqa: E402
import dna_utils.runtime_state as RS       # noqa: E402
from d4d6_train_vs_deploy import forward   # noqa: E402
for _m in (MS, DL, RS):
    assert os.path.abspath(_m.__file__).startswith(ROOT + os.sep), (_m.__name__, _m.__file__)
from slot_role_probe import parse_args_txt  # noqa: E402


def boot(vals, B=1000, seed=1234):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n": int(len(v))}


def ratios(plan, cov):
    """plan [n,196,4], cov [n,196] -> [n,4] mass ratios."""
    w = plan / plan.sum(axis=1, keepdims=True).clip(1e-12)
    return (w * cov[:, :, None]).sum(axis=1) / cov.mean(axis=1, keepdims=True).clip(1e-9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--targets", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+"); a = ap.parse_args()
    T = np.load(a.targets); trows = [int(r) for r in T["rows"]]; tcov = np.asarray(T["cov"], np.float64)
    res = {"targets": a.targets, "n_target_rows": len(trows), "runs": {}}
    for rd in a.runs:
        args = parse_args_txt(os.path.join(rd, "args.txt")); args.lambda_mec = 0.0; args.device = "cpu"
        ckpt = os.path.join(rd, "model_state_dict.pth")
        model = MS.SigLIP2SemanticOTModel(args).eval()
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
        RS.apply_inference_epoch(model, ckpt, args)
        tr, _, _ = DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"),
                                   train_transform=None, test_transform=None, load_train=True, load_database=False, load_test=False,
                                   return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                                   siglip2_feature_cache_dir=args.siglip2_feature_cache_dir)
        rows = np.asarray(tr._feat_cache_rows)
        # (2026-10-09, S1) a compact cache renumbers rows; map them back to the SOURCE cache rows that
        # d7_targets.npz uses. Caches without source_rows.npy are unchanged (identity).
        _src = os.path.join(args.siglip2_feature_cache_dir, "source_rows.npy")
        if os.path.exists(_src):
            rows = np.load(_src)[rows]
        pos = {int(r): i for i, r in enumerate(rows)}
        keep = [k for k, r in enumerate(trows) if r in pos]
        idx = [pos[trows[k]] for k in keep]; cov = tcov[keep]
        A = forward(model, tr, idx, with_text=True, training=True, prune=bool(model.bidirectional_token_prune))
        B = forward(model, tr, idx, with_text=False, training=False, prune=bool(model.bidirectional_token_prune))
        out = {"rows_used": len(idx), "mode_caption_routed": A["mode"], "mode_deployed": B["mode"],
               "plan_shape": list(A["plan"].shape)}
        for name, X in (("caption_routed", A), ("deployed", B)):
            P = X["plan"].double().numpy()
            out[name + "_patch_mass_sum_over_slots_mean"] = round(float(P.sum(axis=2).mean()), 5)
            R = ratios(P, cov)
            out[name] = {"slot1_primary_object": boot(R[:, 0]), "slots2_4_mean": boot(R[:, 1:].mean(axis=1)),
                         "slot1_minus_slots2_4": boot(R[:, 0] - R[:, 1:].mean(axis=1)),
                         "per_slot_mean": [round(float(x), 4) for x in R.mean(axis=0)]}
        res["runs"][os.path.basename(rd.rstrip("/"))] = out
        print(json.dumps({os.path.basename(rd.rstrip('/')): {k: out[k] for k in ("rows_used", "mode_caption_routed", "mode_deployed")} |
                          {n: out[n]["per_slot_mean"] for n in ("caption_routed", "deployed")}}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
