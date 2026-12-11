"""U2 index-usage check (2026-11-13, PREREGISTRATION_U2.md): deployment forward (eval, no captions) of one model over the first N opt_train
rows of its cache; per local slot: distinct codewords used of K and the perplexity of their frequencies. Either a trained checkpoint
(--ckpt) or the initial model (--init: built under the run's seed, no weights loaded). Worktree modules only.
Usage: u2_usage.py --run RUN_DIR [--ckpt REL | --init] [--n 1000] --out OUT.json"""
import argparse, json, math, os, random, sys
WT = "/home/yschoi/gdna_textdiag"; sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402
import dataloaders as DL                                    # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
for _m in (MS, DL):
    assert os.path.abspath(_m.__file__).startswith(WT + os.sep), _m.__file__


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default=None); ap.add_argument("--init", action="store_true")
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--out", required=True); a = ap.parse_args()
    assert bool(a.ckpt) != bool(a.init), "give --ckpt or --init"
    args = parse_args_txt(os.path.join(a.run, "args.txt")); dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev
    seed = int(getattr(args, "random_seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = MS.SigLIP2SemanticOTModel(args)
    if a.ckpt:
        ck = os.path.join(a.run, a.ckpt)
        res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
        assert not [k for k in res.missing_keys if "backbone." not in k], res.missing_keys[:5]
        assert not [k for k in res.unexpected_keys if "backbone." not in k], res.unexpected_keys[:5]
        apply_inference_epoch(model, ck, args)
    model.to(dev).eval()
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True, load_database=False,
                               load_test=False, return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in opt][:a.n]
    I = []
    with torch.no_grad():
        for s0 in range(0, len(idx), 50):
            smp = [tr[i] for i in idx[s0:s0 + 50]]
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev),
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev), cached_text_part_raw=None, cached_has_text=None)
            I.append(o["codebook_indices"].cpu())
    I = torch.cat(I); K = int(model.quantizer.codebook_size); res = {"run": a.run, "ckpt": a.ckpt, "init": a.init, "rows": len(idx), "K": K,
                                                                    "rigid_local": bool(model.quantizer.rigid_local), "u2_meta": model.u2_meta, "slots": {}}
    for m in range(1, I.shape[1]):
        c = torch.bincount(I[:, m], minlength=K).double(); p = c / c.sum()
        res["slots"][m] = {"used": int((c > 0).sum()), "perplexity": round(float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), 3)}
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res["slots"]))


if __name__ == "__main__":
    main()
