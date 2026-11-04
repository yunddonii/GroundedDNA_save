"""IA core smoke (2026-11-03; directive_independent_attention_20261103.txt section 4 (a)-(e)); run ONLY through ia_entry.py --ia 1:
  ia_entry.py --ia 1 -- stageIA/smoke_ia.py --result_dir RUN_EPOCH_DIR --ids_json RCP_OUT.json --out OUT.json
(a) deployment forward twice on the same cached rows -> identical RAW / BIOG / codeword ids; singleton == batch;
(b) every axis's patch weights sum to 1; perturbing one axis's query leaves the other axes' attention bit-identical (fixed Q / K);
(c) training-mode forward: captions present vs shuffled across the batch vs absent -> identical main plan;
(d) dense keys frozen (no grad on the CLIP head); a main-path scalar reaches the query (free_router) and the values (visual_adapter) with
    finite non-zero gradients; the caption target is attached on caption-bearing training forwards (anchor distillation active);
(e) 5 codeword ids in [0, 64), 15-nt RAW, BIOG valid 1.0 / 15.
Also: attention entropy / effective patch count / max weight for the loaded model and for a freshly initialised IA model (degeneracy check)."""
import argparse, json, math, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TD, "stageGD"))
import numpy as np, torch                                   # noqa: E402
import ia_reader as IR                                      # noqa: E402  (already installed by ia_entry)
import global_dna as GD                                     # noqa: E402
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402

assert IR.STATE["on"], "run through ia_entry.py --ia 1"


def att_stats(A):
    ent = -(A.clamp_min(1e-12) * A.clamp_min(1e-12).log()).sum(-1)
    return {"entropy_nats": float(ent.mean()), "effective_patches": float(ent.exp().mean()), "max_weight": float(A.max(-1).values.mean()),
            "uniform_entropy": math.log(A.shape[-1])}


def qk(model, vt):
    """Q (student anchors) and K (frozen CLIP dense keys) of a deployment forward's inputs."""
    hv = int(model.visual_encoder.hidden_dim)
    K = model._clip_dense_keys(vt[..., hv:]).float()
    Q = model.free_router(K.detach(), None).float()
    return Q, K


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--ids_json", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    torch.manual_seed(0); dev = "cpu"; rep = {}
    args, model, ck, chk, miss = GD.build(a.result_dir, dev)
    assert model._free_router_stage2 and model._free_router_grad and model.routing_space == "clip_dense"
    trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    rows = rowsA[:32]; smp = [trainset[int(i)] for i in rows]
    st = lambda k: torch.stack([x[k] for x in smp])
    vt, vg = st("cached_visual_tokens_raw"), st("cached_visual_global")
    tp, ht = st("cached_text_part_raw"), torch.tensor([bool(x["has_text"]) for x in smp])
    with torch.no_grad():
        o1, o2 = GD.fwd(model, vt, vg), GD.fwd(model, vt, vg)
        os_ = [GD.fwd(model, vt[i:i + 1], vg[i:i + 1]) for i in range(8)]
    raw1, raw2 = o1["base_indices"].numpy(), o2["base_indices"].numpy(); b1 = GD.batch_global_first(raw1.astype(np.int8))
    rep["a_repeat_raw_equal"] = bool((raw1 == raw2).all()); rep["a_repeat_codeword_equal"] = bool(torch.equal(o1["codebook_indices"], o2["codebook_indices"]))
    rep["a_repeat_biog_equal"] = bool((b1 == GD.batch_global_first(raw2.astype(np.int8))).all())
    rep["a_singleton_equals_batch_raw"] = bool(all((os_[i]["base_indices"].numpy()[0] == raw1[i]).all() for i in range(8)))
    rep["routing_mode_deploy"] = str(o1.get("routing_mode"))
    P = o1["local_routing_matrix"]                                                       # [B, N, 4]
    rep["b_axis_patch_weight_sum_maxabs_dev"] = float((P.sum(1) - 1).abs().max())
    with torch.no_grad():
        Q, K = qk(model, vt)
        A0 = IR.attention(Q, K); Qp = Q.clone(); Qp[:, 0] = Qp[:, 0] + torch.randn_like(Qp[:, 0]); Ap = IR.attention(Qp, K)
    rep["b_other_axes_unchanged_when_axis0_query_perturbed"] = bool(torch.equal(A0[:, 1:], Ap[:, 1:]))
    rep["b_axis0_changed"] = bool(not torch.equal(A0[:, 0], Ap[:, 0]))
    rep["b_reader_matches_forward_plan_maxabs"] = float((A0.transpose(1, 2) - P.float()).abs().max())
    rep["attention_loaded_model"] = att_stats(A0)
    # (c) training-mode forwards: captions present / shuffled / absent
    model.train()
    for p in model.parameters():
        p.requires_grad_(False)
    kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt, cached_visual_global=vg)
    with torch.no_grad():
        oc = model(**kw, cached_text_part_raw=tp, cached_has_text=ht)
        os2 = model(**kw, cached_text_part_raw=tp[torch.randperm(len(tp))], cached_has_text=ht)
        on = model(**kw, cached_text_part_raw=None, cached_has_text=None)
    rep["c_train_routing_mode"] = [str(oc.get("routing_mode")), str(os2.get("routing_mode")), str(on.get("routing_mode"))]
    rep["c_plan_equal_caption_shuffled"] = bool(torch.equal(oc["local_routing_matrix"], os2["local_routing_matrix"]))
    rep["c_plan_equal_caption_absent"] = bool(torch.equal(oc["local_routing_matrix"], on["local_routing_matrix"]))
    rep["d_teacher_target_attached_with_captions"] = oc.get("free_teacher_anchors") is not None and tuple(oc["free_teacher_anchors"].shape) == (len(rows), 4, 512)
    rep["d_teacher_target_is_raw_caption"] = bool(rep["d_teacher_target_attached_with_captions"] and torch.equal(oc["free_teacher_anchors"].float(), tp[:, 1:5].float()))
    rep["d_text_path_computed_with_captions"] = oc.get("text_part_tokens") is not None or oc.get("text_codebook_indices") is not None
    # (d) gradients of one main-path scalar (quantizer input of the 4 local slots) w.r.t. query and value parameters
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(("free_router.", "visual_adapter.")) or "backbone" in n and False)
    model.zero_grad(set_to_none=True)
    og = model(**kw, cached_text_part_raw=tp, cached_has_text=ht)
    w = torch.randn_like(og["quantizer_input"][:, 1:5]); (og["quantizer_input"][:, 1:5] * w).sum().backward()
    gq = {n: float(p.grad.norm()) for n, p in model.named_parameters() if n.startswith("free_router.") and p.grad is not None}
    gv = [float(p.grad.norm()) for n, p in model.named_parameters() if n.startswith("visual_adapter.") and p.grad is not None]
    rep["d_query_grad_norms"] = gq; rep["d_query_grads_finite_nonzero"] = bool(gq) and all(np.isfinite(x) and x > 0 for x in gq.values())
    rep["d_value_grads_finite_nonzero"] = bool(gv) and all(np.isfinite(x) for x in gv) and any(x > 0 for x in gv)
    core = getattr(model.backbone, "model", None)
    rep["d_clip_head_frozen"] = all(not p.requires_grad and p.grad is None for p in list(core.visual_projection.parameters()) + list(model.visual_encoder.parameters()))
    model.eval()
    # (e) code structure
    k = o1["codebook_indices"].numpy()
    rep["e_codebook_indices_shape"] = list(k.shape); rep["e_codeword_ids_in_0_64"] = bool(k.min() >= 0 and k.max() < 64)
    rep["e_raw_length"] = int(raw1.shape[1]); rep["e_biog_valid_fraction"] = float(is_valid_batch(b1.astype(np.int8)).mean())
    # degeneracy check on a freshly initialised IA model (same args, no checkpoint)
    torch.manual_seed(int(args.random_seed)); fresh = GD.MS.SigLIP2SemanticOTModel(args).eval()
    with torch.no_grad():
        Qf, Kf = qk(fresh, vt)
        rep["attention_fresh_init"] = att_stats(IR.attention(Qf, Kf))
    rep["reader_state"] = IR.summary(); rep["result_dir"] = a.result_dir; rep["ids"] = ids
    keys = [k_ for k_ in rep if k_.startswith(("a_", "b_other", "b_axis0", "c_plan", "d_", "e_codeword"))]
    rep["all_boolean_checks_true"] = all(rep[k_] is True for k_ in keys if isinstance(rep[k_], bool))
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    print("[smoke_ia]", json.dumps(rep, default=float), flush=True)


if __name__ == "__main__":
    main()
