"""Why do CLIP's last-layer patch tokens point away from the caption's object? (2026-10-26, user question). No training.

Frozen CLIP ViT-B/16 (stageS0/dense_clip.py backbone) on the 1,000 held-out MS-COCO rows with GT maps (build_coco_targets.py; v6c1f image
order). The last encoder layer is split into its parts, h_L = h_{L-1} + A_qk + F with
  h_{L-1} = the input to the last layer (residual stream after layer 11),
  A_qk    = out_proj(softmax(q k^T s) v)(ln_1 h_{L-1})        the standard attention output,
  F       = mlp(ln_2(h_{L-1} + A_qk))                         the feed-forward output,
plus A_qq = out_proj(softmax(q q^T s) v) (the ClearCLIP-style dense token stored in the cache) and A_v = out_proj(v) (value only, no mixing).
Every part is read through the frozen head visual_projection(post_layernorm(.)) and compared with the image's raw CLIP caption embeddings
(cached text_part, slots 1-4). Readings per part: within-image AUC of cos(token, caption) for the target vs non-target patches (primary ->
slot-1 caption, other object -> slot-2 caption, background = 1 - all instances -> slot-4 scene caption; chance .5), the mean cosine of each
patch to the image's own CLS output (how much the part is "the whole image"), and patch-patch cosine. Attention: the share of each patch's q-k
attention that lands on the 5 most-attended tokens of the image, whether those sink tokens lie on objects, and the token-norm picture of h_L
(fraction of patches above 3 x the median norm and their coverage of objects). Also the AUC of h_L with the high-norm patches left out, and of
earlier layers' outputs read through the same head.
Usage: clip_layer_decomp.py --targets coco_targets.npz [--n 1000] --out OUT.json"""
import argparse, json, os, sys

import numpy as np, torch, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageS0"))
import dense_clip as DC  # noqa: E402

CACHE = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"; ROOT = "/home/yschoi/GroundedDNA/dataset/MSCOCO"
TARGETS = (("primary", 0), ("other", 1), ("background", 3))


def auc_row(s, pos, neg):
    a, b = s[pos], s[neg]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--targets", required=True); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=50); ap.add_argument("--out", required=True); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = np.load(a.targets); rows = T["rows"][:a.n]
    ids = json.load(open(os.path.join(CACHE, "image_ids.json"))); tp_all = np.load(os.path.join(CACHE, "text_part.f16.npy"), mmap_mode="r")
    bb = DC.load_backbone(dev); tf = DC.transform(); vm = bb.model.vision_model
    head = lambda z: bb.model.visual_projection(vm.post_layernorm(z))
    layer = vm.encoder.layers[-1]; attn = layer.self_attn; H = int(attn.num_heads); d = int(attn.head_dim)
    acc = {}
    def add(k, v):
        acc.setdefault(k, []).extend(np.atleast_1d(np.asarray(v, float)).tolist())
    check = []
    with torch.no_grad():
        for s0 in range(0, len(rows), a.batch):
            rr = rows[s0:s0 + a.batch]; j0 = s0
            pix = torch.stack([tf(Image.open(os.path.join(ROOT, ids[int(r)])).convert("RGB")) for r in rr]).to(dev)
            out = vm(pixel_values=pix, output_hidden_states=True)
            hs = out.hidden_states; h_prev = hs[-2]; h_last = out.last_hidden_state
            x = layer.layer_norm1(h_prev); B, Tn, C = x.shape
            q = attn.q_proj(x).view(B, Tn, H, d).transpose(1, 2); k = attn.k_proj(x).view(B, Tn, H, d).transpose(1, 2)
            v = attn.v_proj(x).view(B, Tn, H, d).transpose(1, 2)
            Aqk = torch.softmax((q @ k.transpose(-1, -2)) * float(attn.scale), dim=-1)                    # [B, H, T, T]
            A_qk = attn.out_proj((Aqk @ v).transpose(1, 2).reshape(B, Tn, C))
            A_qq = attn.out_proj((torch.softmax((q @ q.transpose(-1, -2)) * float(attn.scale), dim=-1) @ v).transpose(1, 2).reshape(B, Tn, C))
            A_v = attn.out_proj(v.transpose(1, 2).reshape(B, Tn, C))
            h_mid = h_prev + A_qk
            Fo = layer.mlp(layer.layer_norm2(h_mid))
            recon = h_mid + Fo
            check.append(float((recon - h_last).abs().max()))
            cls_out = F.normalize(head(h_last[:, 0]), dim=-1)                                              # [B, P]
            parts = {"h_L (current routing keys)": h_last, "h_{L-1} (input to the last layer)": h_prev, "h_{L-1} + A_qk (no FFN)": h_mid,
                     "A_qk alone (standard attention)": A_qk, "F alone (feed-forward)": Fo, "A_qq alone (ClearCLIP dense)": A_qq,
                     "A_v alone (value only)": A_v, "h_{L-1} + A_qq": h_prev + A_qq}
            for li in (6, 9, 10):
                parts[f"layer {li} output"] = hs[li]
            caps = torch.as_tensor(np.asarray(tp_all[rr], dtype=np.float32)[:, 1:5], device=dev)       # [B, 4, P]
            capn = F.normalize(caps, dim=-1)
            covs = {"primary": T["primary"][j0:j0 + len(rr)], "other": T["other"][j0:j0 + len(rr)], "background": 1.0 - T["fg"][j0:j0 + len(rr)]}
            for name, Z in parts.items():
                P = F.normalize(head(Z[:, 1:]), dim=-1)                                                    # [B, 196, P]
                S = torch.einsum("bnp,bmp->bnm", P, capn).cpu().numpy()
                cls_sim = (P @ cls_out.unsqueeze(-1)).squeeze(-1)                                         # [B, 196]
                add(f"{name}|to_cls", cls_sim.mean(-1).cpu().numpy())
                Po = F.normalize(P - cls_sim.unsqueeze(-1) * cls_out.unsqueeze(1), dim=-1)               # CLS direction removed
                So = torch.einsum("bnp,bmp->bnm", Po, capn).cpu().numpy(); cs = cls_sim.cpu().numpy()
                fgb = T["fg"][j0:j0 + len(rr)]
                for i in range(len(rr)):
                    if np.isfinite(fgb[i]).all() and 0.01 <= fgb[i].mean() <= 0.80:
                        add(f"{name}|object_vs_bg_cls_auc", auc_row(cs[i], fgb[i] >= 0.5, fgb[i] == 0))
                    cvp = T["primary"][j0 + i]
                    if np.isfinite(cvp).all() and 0.01 <= cvp.mean() <= 0.80:
                        add(f"{name}|primary_auc_cls_removed", auc_row(So[i, :, 0], cvp >= 0.5, cvp == 0))
                add(f"{name}|patch_patch", (((P @ P.transpose(1, 2)).sum((1, 2)) - 196) / (196 * 195)).cpu().numpy())
                for t, m in TARGETS:
                    cv = covs[t]
                    for i in range(len(rr)):
                        if not np.isfinite(cv[i]).all() or not (0.01 <= cv[i].mean() <= 0.80):
                            continue
                        add(f"{name}|{t}_auc", auc_row(S[i, :, m], cv[i] >= 0.5, cv[i] == 0))
            # attention sinks and token norms
            att = Aqk.mean(1)[:, 1:, :]                                                                    # [B, 196 queries, 197 keys], head mean
            recv = att.sum(1)                                                                              # attention received per key
            top5 = recv[:, 1:].topk(5, dim=-1).indices                                                     # patch keys only
            add("attn|share_on_top5_patch_keys", torch.gather(att[:, :, 1:], 2, top5.unsqueeze(1).expand(-1, 196, -1)).sum(-1).mean(-1).cpu().numpy())
            add("attn|share_on_cls", att[:, :, 0].mean(-1).cpu().numpy())
            nrm = h_last[:, 1:].norm(dim=-1).cpu().numpy()                                                 # [B, 196]
            fg = T["fg"][j0:j0 + len(rr)]
            for i in range(len(rr)):
                if not np.isfinite(fg[i]).all():
                    continue
                sink = top5[i].cpu().numpy()
                add("attn|sink_tokens_on_objects", float((fg[i][sink] >= 0.5).mean())); add("attn|patches_on_objects", float((fg[i] >= 0.5).mean()))
                hi = nrm[i] > 3 * np.median(nrm[i])
                add("norm|high_norm_frac", hi.mean())
                if hi.any():
                    add("norm|high_norm_on_objects", float((fg[i][hi] >= 0.5).mean()))
                add("norm|auc_norm_vs_object", auc_row(nrm[i], fg[i] >= 0.5, fg[i] == 0))
                cv = covs["primary"][i]
                if np.isfinite(cv).all() and 0.01 <= cv.mean() <= 0.80:
                    keep = ~hi
                    P = F.normalize(head(h_last[i:i + 1, 1:]), dim=-1)[0].cpu().numpy(); s = P @ capn[i, 0].cpu().numpy()
                    add("h_L without high-norm patches|primary_auc", auc_row(s[keep], (cv >= 0.5)[keep], (cv == 0)[keep]))
            print(f"{s0 + len(rr)}/{len(rows)}", flush=True)
    res = {"rows": int(len(rows)), "recon_max_abs_err": max(check), "readings": {k: round(float(np.nanmean(v)), 4) for k, v in acc.items()},
           "n": {k: int(np.isfinite(np.asarray(v, float)).sum()) for k, v in acc.items()}}
    json.dump(res, open(a.out, "w"), indent=1)
    names = sorted({k.split("|")[0] for k in res["readings"] if k.split("|")[1].endswith("_auc") or k.split("|")[1] in ("to_cls",)})
    print("recon max abs err", res["recon_max_abs_err"])
    for n in names:
        g = lambda k: res["readings"].get(f"{n}|{k}", float("nan"))
        print(f"{n:38s} AUC primary {g('primary_auc'):.3f} other {g('other_auc'):.3f} background {g('background_auc'):.3f} | cos to CLS {g('to_cls'):.3f} | patch-patch {g('patch_patch'):.3f} | object-vs-bg CLS-likeness AUC {g('object_vs_bg_cls_auc'):.3f} | primary AUC with CLS removed {g('primary_auc_cls_removed'):.3f}")
    for k in sorted(res["readings"]):
        if k.startswith(("attn|", "norm|")):
            print(k, res["readings"][k])


if __name__ == "__main__":
    main()
