"""D3 drop composition (2026-10-23, after addendum Z-C): which slots' teacher assignments does the kl_lowest selection leave out? No training.
Training-mode forward with captions (caption routing, quantizer frozen) on held-out rows; per caption row, KL(teacher post-mask plan row || student
pre-mask plan row) per patch as in loss_siglip2 (plan_distill_target postmask); the lowest-KL half is "kept". Reports, by the teacher's top slot of
each patch, the share of that slot's patches that are kept, and the mean KL. Frozen source snapshot via router_probe.
Usage: d3_drop_by_slot.py --run RUN [--n 1000] --out OUT.json"""
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import router_probe as RP                                   # noqa: E402
import numpy as np, torch                                   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = RP.parse_args_txt(os.path.join(a.run, "args.txt")); dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = RP.DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                                  load_database=False, load_test=False, return_index=True,
                                  qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows); idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)][:a.n]
    model = RP.build(args, os.path.join(a.run, "model_state_dict.pth"), dev, student=True); model.train(); model.quantizer.update_mode = "frozen_for_diag"
    kept_cnt = np.zeros(4); tot_cnt = np.zeros(4); kl_sum = np.zeros(4); agree = np.zeros(4)
    with torch.no_grad():
        for s0 in range(0, len(idx), 50):
            smp = [tr[i] for i in idx[s0:s0 + 50]]
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev),
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev),
                      cached_text_part_raw=torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev),
                      cached_has_text=torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool().to(dev))
            t = o["local_routing_matrix"].float(); s = o["free_plan_premask"].float()
            tn = t / t.sum(-1, keepdim=True).clamp_min(1e-12); sn = s / s.sum(-1, keepdim=True).clamp_min(1e-12)
            kl = (tn * (tn.clamp_min(1e-12).log() - sn.clamp_min(1e-12).log())).sum(-1)               # [B, N]
            valid = t.sum(-1) > 0
            k = torch.ceil(valid.sum(-1).double() * 0.5).long()
            score = kl.masked_fill(~valid, float("inf")); order = torch.sort(score, dim=-1, stable=True).indices
            rank = torch.empty_like(order).scatter_(-1, order, torch.arange(order.shape[-1], device=order.device).expand_as(order))
            sel = valid & (rank < k.unsqueeze(-1))
            top = tn.argmax(-1); stop = sn.argmax(-1)
            for m in range(4):
                msk = valid & (top == m)
                tot_cnt[m] += float(msk.sum()); kept_cnt[m] += float((msk & sel).sum()); kl_sum[m] += float(kl[msk].sum())
                agree[m] += float((msk & (stop == m)).sum())
    res = {"run": a.run, "rows": len(idx), "teacher_top_slot_share": (tot_cnt / tot_cnt.sum()).round(4).tolist(),
           "kept_share_by_teacher_top_slot": (kept_cnt / np.maximum(tot_cnt, 1)).round(4).tolist(),
           "mean_kl_by_teacher_top_slot": (kl_sum / np.maximum(tot_cnt, 1)).round(4).tolist(),
           "student_argmax_agrees_by_teacher_top_slot": (agree / np.maximum(tot_cnt, 1)).round(4).tolist()}
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res))


if __name__ == "__main__":
    main()
