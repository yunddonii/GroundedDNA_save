"""Stage K1' secondary endpoint (EVALUATION ONLY — user decision 2026-10-10): dataset labels as the pairing rule.

Deployed codes (codebook-mean routing, no captions) on the held-out validation rows of one run. Pairs = two images that
share at least one dataset label (COCO 80 categories / NUS 21 tags / Flickr 24 labels, multi-hot). For every local slot m:
lift_m = P(same code in slot m | pair shares a label) / P(same code in slot m), at the codeword and codon level, with the
"global codeword differs" stratum beside it; R_label = log(lift_1 / mean(lift_2..4)) for the object slot. Labels are
image-level, so this cannot separate axes; it is a label-based check that no tuning may use. Same model loading as a3_v2.
Usage: label_codon_agreement.py --result_dir DIR --out OUT.json [--set KEY=VALUE ...]"""
import argparse, ast, json, os, sys
import numpy as np
import torch

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts"); sys.path.insert(0, TD)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[]); a = ap.parse_args()
    os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
    import model_siglip2 as MS
    from dataloaders import load_dataset
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except Exception:
            pass
        setattr(args, k, v)
    args.lambda_mec = 0.0; args.device = "cpu"
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
    model = MS.SigLIP2SemanticOTModel(args).eval()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    apply_inference_epoch(model, ckpt, args)
    cache = args.siglip2_feature_cache_dir
    opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
    allr = set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
    tr, _, _ = load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"),
                            train_transform=None, test_transform=None, load_train=True, load_database=False, load_test=False,
                            return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    L = torch.tensor(np.asarray(tr.img_labels)[idx] > 0)                                   # [N, C]
    cw, bases = [], []
    with torch.no_grad():
        for s0 in range(0, len(idx), 50):
            sm = [tr[i] for i in idx[s0:s0 + 50]]
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([x["cached_visual_tokens_raw"] for x in sm]),
                      cached_visual_global=torch.stack([x["cached_visual_global"] for x in sm]), cached_text_part_raw=None, cached_has_text=None)
            cw.append(o["codebook_indices"].cpu().long()); bases.append(o["base_indices_per_codebook"].cpu().long())
    cw, bases = torch.cat(cw), torch.cat(bases)                                               # [N, 5], [N, 5, 3]
    codon = bases[:, :, 0] * 16 + bases[:, :, 1] * 4 + bases[:, :, 2]
    N = cw.shape[0]; iu = torch.triu(torch.ones(N, N, dtype=torch.bool), 1)
    share = ((L.float() @ L.float().T) > 0) & iu
    gdiff = (cw[:, 0][:, None] != cw[:, 0][None, :]) & iu
    res = {"result_dir": a.result_dir, "dataset": args.dataset, "rows": N, "label_dims": int(L.shape[1]),
           "pairs_sharing_label": int(share.sum()), "share_of_pairs_sharing_label": round(float(share.sum()) / float(iu.sum()), 4),
           "pairs_sharing_label_global_differs": int((share & gdiff).sum())}
    for lvl, codes in (("codeword", cw), ("codon", codon)):
        for strat_name, strat in (("all", iu), ("global_differs", gdiff)):
            lifts = []
            for m in range(1, codes.shape[1]):
                same = (codes[:, m][:, None] == codes[:, m][None, :])
                p_pair = float((same & share & strat).sum()) / max(1.0, float((share & strat).sum()))
                p_all = float((same & strat).sum()) / max(1.0, float(strat.sum()))
                lifts.append(p_pair / max(p_all, 1e-9))
            res[f"{lvl}_{strat_name}"] = {"lift_per_local_slot": [round(x, 3) for x in lifts],
                                          "R_label_slot1": round(float(np.log(max(lifts[0], 1e-9) / max(np.mean(lifts[1:]), 1e-9))), 4)}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "result_dir"}))


if __name__ == "__main__":
    main()
