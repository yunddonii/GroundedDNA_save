"""Epsilon sweep for the frozen-CLIP dense plan (2026-10-25, after addenda AA / AB). No training.

On a trained checkpoint (default: the base V6c1fK64apG0PS N44), caption-routed training forward to record the router's kwargs, then the same
router module run on visual_projection(post_layernorm(dense half)) and the raw caption embeddings with epsilon_override in a grid. Per epsilon:
top-1 of the pre-mask plan for primary -> slot 1 / other -> slot 2 / background -> slot 4 (COCO GT, coverage >= .5), slots per patch after the
mask, the slot-token cosine of the pooled ADAPTED values of that checkpoint (what the codes would see), and spread / epsilon of the similarity.
The trained run's own operating point (adapted keys, its anchors, its epsilon) is reported alongside. Frozen snapshot via GDNA_SNAP.
Usage: eps_sweep.py --run RUN --targets coco_targets.npz [--n 1000] [--eps .1,.05,.03,.02,.015,.01] --out OUT.json"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import router_probe as RP                                   # noqa: E402
import numpy as np, torch, torch.nn.functional as F         # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageS0"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--targets", required=True)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--eps", default="0.1,0.05,0.03,0.02,0.015,0.01"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); grid = [float(x) for x in a.eps.split(",")]
    args = RP.parse_args_txt(os.path.join(a.run, "args.txt")); dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = RP.DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                                  load_database=False, load_test=False, return_index=True,
                                  qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows); T = np.load(a.targets); pos = {int(r): j for j, r in enumerate(T["rows"])}
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt) and int(rows[i]) in pos][:a.n]
    import dense_clip as DC
    bb = DC.load_backbone(dev); vm = bb.model.vision_model; head = lambda z: bb.model.visual_projection(vm.post_layernorm(z))
    model = RP.build(args, os.path.join(a.run, "model_state_dict.pth"), dev, student=True)
    calls = []; orig = model.router.forward
    def rec(**kw):
        calls.append(dict(kw)); return orig(**kw)
    model.router.forward = rec
    capV = {}
    model.visual_adapter.register_forward_hook(lambda m, i, o: capV.__setitem__("V", o.detach().float()))
    acc = {}
    def add(key, v):
        acc.setdefault(key, []).extend(np.atleast_1d(np.asarray(v, float)).tolist())
    with torch.no_grad():
        for s0 in range(0, len(idx), 50):
            ii = idx[s0:s0 + 50]; smp = [tr[i] for i in ii]
            X = torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev)
            tp = torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev).float()
            calls.clear(); model.train(); model.quantizer.update_mode = "frozen_for_diag"
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=X,
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev), cached_text_part_raw=tp,
                      cached_has_text=torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool().to(dev))
            kw0 = calls[0]; V = capV["V"]
            cov = {"primary": (0, np.stack([T["primary"][pos[int(rows[i])]] for i in ii])), "other": (1, np.stack([T["other"][pos[int(rows[i])]] for i in ii])),
                   "background": (3, 1.0 - np.stack([T["fg"][pos[int(rows[i])]] for i in ii]))}
            Kd = head(X.float()[..., 768:]); A = tp[:, 1:5]
            spaces = {f"frozen@{e}": (Kd, A, e) for e in grid}
            spaces["trained"] = (kw0["visual_tokens"].float(), kw0["text_part_tokens"].float(), None)
            for name, (K, An, e) in spaces.items():
                kw = dict(kw0); kw["visual_tokens"] = K; kw["text_part_tokens"] = An
                if e is not None:
                    kw["epsilon_override"] = e
                r = orig(**kw); Ppre = r["routing_matrix_premask"].float(); Ppost = r["routing_matrix"].float()
                eps_used = e if e is not None else float(kw0.get("epsilon_override") or model.router.epsilon)
                S = torch.einsum("bnd,bmd->bnm", F.normalize(K, dim=-1), F.normalize(An, dim=-1))
                add(f"{name}|spread_over_eps", (S.std(1).mean(-1) / eps_used).cpu().numpy())
                add(f"{name}|slots_per_patch", (Ppost > 0).float().sum(-1).mean(-1).cpu().numpy())
                w = Ppost / Ppost.sum(1, keepdim=True).clamp_min(1e-12); z = F.normalize(torch.einsum("bnm,bnd->bmd", w, V), dim=-1)
                iu = torch.triu_indices(4, 4, 1); add(f"{name}|slot_token_cos", (z @ z.transpose(1, 2))[:, iu[0], iu[1]].mean(-1).cpu().numpy())
                top = Ppre.argmax(-1).cpu().numpy()
                for t, (mt, cv) in cov.items():
                    ok = np.isfinite(cv).all(1); tg = (np.nan_to_num(cv) >= 0.5) & ok[:, None]
                    for i in np.where(tg.any(1))[0]:
                        add(f"{name}|{t}_top1", (top[i, tg[i]] == mt).mean())
    res = {"run": a.run, "rows": len(idx), "snapshot": RP.SNAP, "readings": {k: round(float(np.mean(v)), 4) for k, v in acc.items()}}
    json.dump(res, open(a.out, "w"), indent=1)
    names = ["trained"] + [f"frozen@{e}" for e in grid]
    print("space | spread/eps | slots/patch | slot-token cos | top-1 primary / other / background")
    for n in names:
        g = lambda k: res["readings"].get(f"{n}|{k}", float("nan"))
        print(f"{n:14s} | {g('spread_over_eps'):.2f} | {g('slots_per_patch'):.2f} | {g('slot_token_cos'):.3f} | {g('primary_top1'):.2f} / {g('other_top1'):.2f} / {g('background_top1'):.2f}")


if __name__ == "__main__":
    main()
