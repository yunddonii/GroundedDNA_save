"""EMA codebook diagnosis (2026-11-01; pre-registration note "EMA codebook diagnosis"). Run under postbio_score.py --mode BIOG so every
deployment forward is projected with the adopted global-first rule:
  postbio_score.py --mode BIOG -- ema_diag.py --result_dir EPOCH_DIR --out OUT.json
Paths (quantizer EMA frozen; out["quantizer_input"]): Ta = train mode + captions + aug0 view (the EMA's input), Tp = train mode + captions + plain
view, D = eval, no captions, plain view (deployment). Recentring fits one euclidean mean step on half A of opt_train; retrieval uses the held-out
validation queries against DB = half B (non-transductive) or half A (transductive)."""
import argparse, json, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules first
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import extraction_siglip2 as EX                             # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
for _m in (MS, DL, TR, EX):
    assert _m.__file__.startswith(WT + "/"), _m.__file__
LOCAL = (1, 2, 3, 4)


def tokens(model, ds, idx, path):
    q = model.quantizer; saved = q.update_mode; q.update_mode = "frozen_for_diag"; model.train(path in ("Ta", "Tp"))
    Z, mode = [], None
    with torch.no_grad():
        for s0 in range(0, len(idx), 64):
            smp = [ds[i] for i in idx[s0:s0 + 64]]
            vt = "cached_visual_tokens_aug0" if path == "Ta" else "cached_visual_tokens_raw"
            vg = "cached_visual_global_aug0" if path == "Ta" else "cached_visual_global"
            kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([s[vt] for s in smp]), cached_visual_global=torch.stack([s[vg] for s in smp]))
            if path in ("Ta", "Tp"):
                kw.update(cached_text_part_raw=torch.stack([s["cached_text_part_raw"] for s in smp]),
                          cached_has_text=torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool())
            else:
                kw.update(cached_text_part_raw=None, cached_has_text=None)
            o = model(**kw); Z.append(o["quantizer_input"].detach().float()); mode = o.get("routing_mode")
    q.update_mode = saved; model.eval()
    return torch.cat(Z), mode


def assign(z, C):
    return torch.cdist(z, C).argmin(1)


def encode(model, loader):
    return EX.encode_split(model, loader, "cpu", split_name="ema-diag")


def sub(ext, rows):
    n = len(ext["base_indices"])
    return {k: (v[rows] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in ext.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    assert float(getattr(args, "adapter_dropout", 0.0)) == 0.0 and not bool(getattr(args, "use_gumbel_softmax", False)), "train-mode forward must be deterministic"
    model = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(a.result_dir, "model_state_dict.pth")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    from evaluation_siglip2 import evaluate_retrieval, resolve_map_at_r
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    opt = opt_idx.tolist(); perm = np.random.default_rng(0).permutation(len(opt)); A = np.sort(perm[: len(opt) // 2]); B = np.sort(perm[len(opt) // 2:])
    C0 = model.quantizer.get_effective_codebooks().detach().float().clone()
    Z = {}; modes = {}
    for p in ("Ta", "Tp", "D"):
        Z[p], modes[p] = tokens(model, trainset, opt, p)
    out = {"result_dir": a.result_dir, "routing_modes": modes, "N_opt": len(opt), "half_A": int(len(A)), "half_B": int(len(B)), "slots": {}}
    for m in LOCAL:
        C = C0[m]; r = {}
        lab = {p: assign(Z[p][:, m], C) for p in Z}
        for p in Z:
            z = Z[p][:, m]; err = ((z - C[lab[p]]) ** 2).sum(1).mean(); tot = ((z - z.mean(0)) ** 2).sum(1).mean()
            cnt = torch.bincount(lab[p], minlength=C.shape[0]).float(); used = cnt > 0
            mu = torch.zeros_like(C).index_add_(0, lab[p], z) / cnt.clamp_min(1).unsqueeze(1)
            pooled = (((z - mu[lab[p]]) ** 2).sum(1).mean()).sqrt()                    # slot-level within-cell RMS spread
            off = ((mu - C) ** 2).sum(1).sqrt() / pooled.clamp_min(1e-12)
            r[p] = {"rel_quant_error": float(err / tot), "codewords_used": int(used.sum()), "cells_lt2_tokens": int((cnt < 2).sum()),
                    "centre_offset_over_pooled_spread": float((off[used] * cnt[used]).sum() / cnt[used].sum())}
        r["agree_Ta_D"] = float((lab["Ta"] == lab["D"]).float().mean()); r["agree_Tp_D"] = float((lab["Tp"] == lab["D"]).float().mean())
        r["agree_Ta_Tp"] = float((lab["Ta"] == lab["Tp"]).float().mean())
        out["slots"][m] = r
    # recentred codebooks, fitted on half A
    fits = {}
    for p in ("Ta", "D"):
        Cn = C0.clone()
        for m in LOCAL:
            z = Z[p][A, m]; lab = assign(z, C0[m]); cnt = torch.bincount(lab, minlength=C0.shape[1]).float()
            mu = torch.zeros_like(C0[m]).index_add_(0, lab, z) / cnt.clamp_min(1).unsqueeze(1)
            Cn[m] = torch.where((cnt > 0).unsqueeze(1), mu, C0[m])
        fits[p] = Cn
    mk = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, list(idx)), batch_size=args.batch_size, shuffle=False, num_workers=0)
    qorig = MS.SemanticCodebookQuantizer.forward; state = {"C": None, "calls": 0}

    def qfwd(self, z):
        o = qorig(self, z)
        if state["C"] is None or self.training:
            return o
        o = dict(o); idx = o["codebook_indices"].clone(); qt = o["quantized_tokens_raw"].clone()
        for m in LOCAL:
            Cm = state["C"][m].to(z.device); j = torch.cdist(z[:, m].float(), Cm.float()).argmin(1)
            idx[:, m] = j; qt[:, m] = Cm[j].to(qt.dtype)
        o["codebook_indices"] = idx; o["quantized_tokens_raw"] = qt; o["quantized_tokens"] = qt; state["calls"] += 1
        return o
    MS.SemanticCodebookQuantizer.forward = qfwd
    dm = str(getattr(args, "dna_distance_mode", "base")); R = resolve_map_at_r(args.dataset); ret = {}
    for lab, C in (("CURRENT", None), ("RC_Ta", fits["Ta"]), ("RC_D", fits["D"])):
        state["C"] = C; ext_q = encode(model, mk(val_idx.tolist())); ext_db = encode(model, mk(opt))
        ev = lambda db: float(evaluate_retrieval(ext_q, db, distance_mode=dm, precision_at_k_list=(1,), map_at_r=R)["mAP_at_R"])
        ret[lab] = {"DB_half_B": ev(sub(ext_db, B)), "DB_half_A": ev(sub(ext_db, A))}
        if lab == "CURRENT":
            ret[lab]["DB_all"] = ev(ext_db)
    MS.SemanticCodebookQuantizer.forward = qorig
    out["retrieval_BIOG_mAP_at_R"] = ret; out["patched_quantizer_calls"] = state["calls"]
    json.dump(out, open(a.out, "w"), indent=1)
    print("[ema_diag]", json.dumps({k: v for k, v in ret.items()}), flush=True)


if __name__ == "__main__":
    main()
