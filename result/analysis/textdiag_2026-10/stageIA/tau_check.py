"""IA pre-launch degeneracy check (2026-11-03; directive_independent_attention_20261103.txt section 2: report a numerically degenerate
reader before any training result). No training. On 32 fixed half-A rows (rowsA[:32], clean view): entropy / effective patch count / max
weight of the IA reader softmax_n(<q, k_n> / tau) for tau .1 and .01 with Q = (i) a freshly initialised IA student, (ii) the 1-epoch IA
smoke student, (iii) the raw CLIP caption embeddings of the 4 local axes (the anchor-distillation target); K = frozen CLIP dense keys.
Also the per-image spread of cos(q, k_n) over patches, and the CURRENT parent's deployment plan per axis (column-normalised) for reference.
ia_reader is imported for its pure attention() only (not installed).
  tau_check.py --ia_run IA_EPOCH_DIR --parent PARENT_EPOCH_DIR --ids_json RCP.json --out OUT.json"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageGD")); sys.path.insert(0, HERE)
import torch                                                # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402
import ia_reader as IR                                      # noqa: E402


def st(A):
    ent = -(A.clamp_min(1e-12) * A.clamp_min(1e-12).log()).sum(-1)                       # [B, L]
    return {"effective_patches": float(ent.exp().mean()), "entropy_nats": float(ent.mean()), "max_weight": float(A.max(-1).values.mean()),
            "effective_patches_per_axis": [round(float(x), 2) for x in ent.exp().mean(0)]}


def spread(Q, K):
    c = torch.einsum("bld,bnd->bln", F.normalize(Q, dim=-1), F.normalize(K, dim=-1))     # [B, L, N]
    return {"cos_mean": float(c.mean()), "cos_std_over_patches": float(c.std(-1).mean()),
            "cos_max_minus_min_over_patches": float((c.max(-1).values - c.min(-1).values).mean())}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--ia_run", "--parent", "--ids_json", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(); torch.set_grad_enabled(False); rep = {"rows": "half A [:32], clean view", "taus": [0.1, 0.01]}
    args, model, *_ = GD.build(a.ia_run, "cpu")
    assert model.routing_space == "clip_dense" and int(model.free_router.dim) == 512
    trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    smp = [trainset[int(i)] for i in rowsA[:32]]
    vt = torch.stack([x["cached_visual_tokens_raw"] for x in smp]); vg = torch.stack([x["cached_visual_global"] for x in smp])
    tp = torch.stack([x["cached_text_part_raw"] for x in smp])[:, 1:5].float()
    hv = int(model.visual_encoder.hidden_dim); K = model._clip_dense_keys(vt[..., hv:]).float()
    Kn = F.normalize(K, dim=-1); pc = torch.einsum("bnd,bmd->bnm", Kn, Kn)
    rep["key_pairwise_cos_mean_within_image"] = float(pc.mean())
    torch.manual_seed(int(args.random_seed)); fresh = GD.MS.SigLIP2SemanticOTModel(args).eval()
    Qs = {"fresh_init_student": fresh.free_router(K, None).float(), "epoch1_ia_student": model.free_router(K, None).float(), "raw_caption_target": tp}
    for name, Q in Qs.items():
        rep[name] = {"cos": spread(Q, K)}
        for tau in rep["taus"]:
            IR.TAU = tau; rep[name][f"tau_{tau}"] = st(IR.attention(Q, K))
    IR.TAU = 0.1
    _, parent, *_ = GD.build(a.parent, "cpu")
    P = GD.fwd(parent, vt, vg)["local_routing_matrix"].float()                         # [B, N, 4] Sinkhorn + top-p deployment plan
    rep["CURRENT_parent_deploy_plan_column_normalised"] = st((P / P.sum(1, keepdim=True).clamp_min(1e-12)).transpose(1, 2))
    rep["ia_run"], rep["parent"] = a.ia_run, a.parent
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
