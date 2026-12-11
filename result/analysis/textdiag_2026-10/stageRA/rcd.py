"""Addendum RCD (2026-11-01): one-step deployment-path recentring of the local-slot codewords, then any scorer on the fixed new centres.
  build:  rcd.py build --result_dir E --out FIT.pt [--identity: keep the original centres, positive control]   (all opt_train rows; eval, plain view, no captions; EMA writes / revival off)
  score:  rcd.py score --fit FIT.pt -- <scorer.py or wrapper> <args>
Build: each local token assigned once to the ORIGINAL codebook (euclidean); centre = mean of its tokens; empty cell keeps the original centre.
Score: a patched quantizer forward assigns every local token to the fixed new centres (euclidean argmin) and returns them as the quantized tokens,
so the model's codon heads re-code them; the global slot keeps the model's assignment; codebook_distances are left unchanged (no loss runs here)."""
import os, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch                                   # noqa: E402
import collision_cost as CC                                 # noqa: E402  (worktree model / data / train / extraction modules)
MS, DL, TR = CC.MS, CC.DL, CC.TR
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
LOCAL = (1, 2, 3, 4)


def build(rd, out, identity=False):
    args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(rd, "model_state_dict.pth")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    q = model.quantizer; q.update_mode = "frozen_for_diag"
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    opt_idx, _, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    Z = []
    with torch.no_grad():
        for s0 in range(0, len(opt_idx), 64):
            smp = [trainset[int(i)] for i in opt_idx[s0:s0 + 64]]
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]),
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]), cached_text_part_raw=None, cached_has_text=None)
            assert o["routing_mode"] != "text"
            Z.append(o["quantizer_input"].detach().float())
    Z = torch.cat(Z); C0 = q.get_effective_codebooks().detach().float().clone(); C = C0.clone(); diag = {}
    for m in LOCAL:
        lab = torch.cdist(Z[:, m], C0[m]).argmin(1); cnt = torch.bincount(lab, minlength=C0.shape[1]).float()
        mu = torch.zeros_like(C0[m]).index_add_(0, lab, Z[:, m]) / cnt.clamp_min(1).unsqueeze(1)
        C[m] = C0[m] if identity else torch.where((cnt > 0).unsqueeze(1), mu, C0[m]); diag[m] = {"empty_cells": int((cnt == 0).sum()), "mean_shift": float((C[m] - C0[m]).norm(dim=1).mean())}
    torch.save({"centres": C, "n_fit_rows": int(len(opt_idx)), "diag": diag, "identity": identity}, out)
    print("[rcd] fitted", out, len(opt_idx), diag, flush=True)


def score(fit, rest):
    f = torch.load(fit, weights_only=False); C = f["centres"]; cnt = {"q": 0}; qorig = MS.SemanticCodebookQuantizer.forward

    def qfwd(self, z):
        o = qorig(self, z)
        if self.training:
            raise RuntimeError("RC-D patch must only see evaluation forwards")
        o = dict(o); idx = o["codebook_indices"].clone(); qt = o["quantized_tokens_raw"].clone()
        for m in LOCAL:
            Cm = C[m].to(z.device); j = torch.cdist(z[:, m].float(), Cm.float()).argmin(1)
            idx[:, m] = j; qt[:, m] = Cm[j].to(qt.dtype)
        o["codebook_indices"] = idx; o["quantized_tokens_raw"] = qt; o["quantized_tokens"] = qt; cnt["q"] += 1
        return o
    MS.SemanticCodebookQuantizer.forward = qfwd
    sys.argv = list(rest)
    try:
        runpy.run_path(rest[0], run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    print(f"[rcd] patched quantizer calls {cnt['q']}", flush=True)
    if cnt["q"] == 0:
        sys.exit(3)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build(a[a.index("--result_dir") + 1], a[a.index("--out") + 1], identity="--identity" in a)
    else:
        k = a.index("--"); o = a[1:k]; score(o[o.index("--fit") + 1], a[k + 1:])
