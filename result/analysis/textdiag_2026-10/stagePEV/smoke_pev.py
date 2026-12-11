"""PEV minimal smoke (2026-11-03; directive_sib_pev_20261103.txt section 2), run ONLY through pev_entry.py --pev mean|lse:
  pev_entry.py --pev mean|lse -- stagePEV/smoke_pev.py --result_dir PARENT_EPOCH_DIR --ids_json RCP.json --out OUT.json
On the trained CURRENT parent (a fixed real model; nothing is saved), 32 fixed half-A rows:
 (1) deployment indices: PEV k* vs the old nearest-mean argmin (same tie rule: first index) on every local slot; final codes vs --pev off;
 (2) synthetic same-mean / different-patch-set example: MEAN equal, LSE differs (pure pev_core);
 (3) hard forward = the selected codeword; a loss on quantized_tokens reaches the patch values (visual_adapter) through pi; the patched
     text-code KL / usage read pi (manual recomputation) and differ from the original functions;
 (4) exactly one EMA write per training image call (text-only quantizer call: none);
 (5) deterministic repeat and singleton == batch (eval);
 (6) global slot index / codeword == the old path; text-side outputs identical to an unpatched-quantizer copy;
 (7) 15 nt, BIOG valid 1.0."""
import argparse, copy, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TD, "stageGD"))
import numpy as np, torch                                   # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402
import pev_quant as PQ                                      # noqa: E402
import loss_siglip2 as LS                                   # noqa: E402
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402

assert PQ.CFG["mode"] in ("mean", "lse"), "run through pev_entry.py --pev mean|lse"


def synthetic(mode):
    D = 4; a = torch.tensor([4.0, 0, 0, 0]); b = torch.tensor([0, 4.0, 0, 0]); m = (a + b) / 2
    C = torch.stack([m, a, torch.tensor([0, 0, 4.0, 0])]).unsqueeze(0)              # [1, 3, D]
    V1 = torch.stack([a, b]).unsqueeze(0); V2 = torch.stack([m, m]).unsqueeze(0)    # same mean, different patch sets
    P = torch.tensor([[[0.5], [0.5]]])                                               # [1, 2, 1]
    r1 = PQ.pev_core(V1, P, C, mode, 0.05, 1.0); r2 = PQ.pev_core(V2, P, C, mode, 0.05, 1.0)
    return {"k_patchset_ab": int(r1["k"]), "k_patchset_mm": int(r2["k"]), "e_ab": r1["e"].flatten().tolist(), "e_mm": r2["e"].flatten().tolist()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--ids_json", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    torch.manual_seed(0); rep = {"mode": PQ.CFG["mode"], "tau_p": PQ.CFG["tau_p"], "tau_c": PQ.CFG["tau_c"]}
    args, model, *_ = GD.build(a.result_dir, "cpu")
    trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    smp = [trainset[int(i)] for i in rowsA[:32]]; st = lambda k: torch.stack([x[k] for x in smp])
    vt, vg, tp, ht = st("cached_visual_tokens_raw"), st("cached_visual_global"), st("cached_text_part_raw"), torch.tensor([bool(x["has_text"]) for x in smp])
    # (1) / (5) / (6) / (7) deployment
    s0 = dict(PQ.STATS)
    with torch.no_grad():
        o1, o2 = GD.fwd(model, vt, vg), GD.fwd(model, vt, vg)
        o8 = [GD.fwd(model, vt[i:i + 1], vg[i:i + 1]) for i in range(8)]
        PQ.CFG["mode"], mode = "off", PQ.CFG["mode"]
        oo = GD.fwd(model, vt, vg)
        PQ.CFG["mode"] = mode
    rep["1_local_k_vs_old_argmin_mismatch"] = PQ.STATS["mean_old_index_mismatch"] - s0["mean_old_index_mismatch"]
    rep["1_local_assignments_checked"] = PQ.STATS["local_assignments"] - s0["local_assignments"]
    rep["1_codebook_indices_equal_off_fraction_local"] = float((o1["codebook_indices"][:, 1:] == oo["codebook_indices"][:, 1:]).float().mean())
    rep["1_final_raw_equal_off_fraction"] = float((o1["base_indices"] == oo["base_indices"]).all(1).float().mean())
    rep["5_repeat_equal"] = bool(torch.equal(o1["base_indices"], o2["base_indices"]) and torch.equal(o1["codebook_indices"], o2["codebook_indices"]))
    rep["5_singleton_equals_batch"] = all(torch.equal(o8[i]["base_indices"][0], o1["base_indices"][i]) for i in range(8))
    rep["6_global_index_equal_off"] = bool(torch.equal(o1["codebook_indices"][:, 0], oo["codebook_indices"][:, 0]))
    rep["6_global_codeword_equal_off"] = bool(torch.equal(o1["quantized_tokens_raw"][:, 0], oo["quantized_tokens_raw"][:, 0]))
    rep["6_semantic_tokens_equal_off"] = bool(torch.equal(o1["semantic_visual_tokens"], oo["semantic_visual_tokens"]))
    raw = o1["base_indices"].numpy(); bg = GD.batch_global_first(raw.astype(np.int8))
    rep["7_length"] = int(raw.shape[1]); rep["7_biog_valid"] = float(is_valid_batch(bg.astype(np.int8)).mean())
    rep["extras_present"] = all(k in o1 for k in ("vq_commitment_input", "pev_e", "pev_logits", "pev_pi"))
    # (2)
    rep["2_synthetic_mean"] = synthetic("mean"); rep["2_synthetic_lse"] = synthetic("lse")
    # (3) hard forward / gradient / loss wiring; (4) EMA writes; (6) text contract, on deep copies in training mode
    tm = copy.deepcopy(model).train(); ref = copy.deepcopy(model).train()
    cnt = {"n": 0}; orig_upd = tm.quantizer._ema_update
    def upd(*x, **y):
        cnt["n"] += 1; return orig_upd(*x, **y)
    tm.quantizer._ema_update = upd
    for n, p in tm.named_parameters():
        p.requires_grad_(n.startswith(("visual_adapter.", "router.", "free_router.")))
    kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
              cached_visual_global=vg, cached_text_part_raw=tp, cached_has_text=ht)
    e0 = PQ.STATS["ema_writes"]; ot = tm(**kw)
    rep["4_ema_update_calls_one_forward"] = cnt["n"]; rep["4_stats_ema_writes"] = PQ.STATS["ema_writes"] - e0
    k = ot["codebook_indices"][:, 1:]; Cs = ot["codebooks"].detach() if ot.get("codebooks") is not None else None
    rep["3_hard_forward_is_selected_codeword_maxabs"] = float((ot["quantized_tokens"][:, 1:] - ot["quantized_tokens_raw"][:, 1:]).abs().max())
    (ot["quantized_tokens"][:, 1:] * torch.randn_like(ot["quantized_tokens"][:, 1:])).sum().backward()
    gv = [float(p.grad.norm()) for n, p in tm.named_parameters() if n.startswith("visual_adapter.") and p.grad is not None]
    rep["3_value_grad_through_pi_finite_nonzero"] = bool(gv) and all(np.isfinite(x) for x in gv) and any(x > 0 for x in gv)
    crit = LS.DNACodonHashLoss(args)
    with torch.no_grad():
        o = {k_: (v.detach() if torch.is_tensor(v) else v) for k_, v in ot.items()}
        tok = PQ.LOSS_OUT.set(o)
        try:
            tck = crit._loss_text_code_kl_per_codebook(o["semantic_visual_tokens"], o["text_part_tokens"], o["codebooks"],
                                                       codebook_active_mask=o.get("codebook_active_mask"))
            bu = crit._loss_bu(o["codebook_distances"])
            vq = crit._loss_vq(o["semantic_visual_tokens"], o["quantized_tokens_raw"])
        finally:
            PQ.LOSS_OUT.reset(tok)
        tck0 = PQ.ORIG["l_tck"](crit, o["semantic_visual_tokens"], o["text_part_tokens"], o["codebooks"], codebook_active_mask=o.get("codebook_active_mask"))
        vq0 = PQ.ORIG["l_vq"](crit, o["semantic_visual_tokens"], o["quantized_tokens_raw"])
        # manual text-code KL with pi (local slots, conf threshold as configured)
        cb = F.normalize(o["codebooks"], dim=-1); zt = F.normalize(o["text_part_tokens"], dim=-1); L = []
        for m in range(1, 5):
            pt = F.softmax(zt[:, m] @ cb[m].T / max(crit.text_code_kl_tau_t, 1e-6), -1)
            ent = -(pt * pt.clamp_min(1e-8).log()).sum(-1); conf = (1 - ent / np.log(cb.shape[1])).clamp(0, 1)
            if crit.text_code_kl_conf_threshold > 0:
                conf = torch.where(conf > crit.text_code_kl_conf_threshold, conf, torch.zeros_like(conf))
            kl = F.kl_div(F.log_softmax(o["pev_logits"][:, m - 1], -1), pt, reduction="none").sum(-1) * conf
            L.append(kl.sum() / (conf > 0).float().sum().clamp_min(1) if crit.text_code_kl_conf_threshold > 0 else kl.mean())
        manual = torch.stack(L).mean()
    rep["3_text_code_kl_pev"] = float(tck); rep["3_text_code_kl_manual_pi"] = float(manual); rep["3_text_code_kl_original_fn"] = float(tck0)
    rep["3_text_code_kl_matches_manual"] = bool(abs(float(tck) - float(manual)) < 1e-5 * max(1.0, abs(float(manual))))
    rep["3_bu_pev"] = {k_: float(v) for k_, v in bu.items()}; rep["3_vq_pev"] = float(vq); rep["3_vq_original"] = float(vq0)
    rep["3_e_over_tau_c_std_mean"] = float((o["pev_e"] / PQ.CFG["tau_c"]).std(-1).mean()); rep["3_pi_max_mean"] = float(o["pev_pi"].max(-1).values.mean())
    # (6) text contract: the same training forward on an unpatched-quantizer copy
    PQ.CFG["mode"], mode = "off", PQ.CFG["mode"]
    with torch.no_grad():
        orr = ref(**kw)
    PQ.CFG["mode"] = mode
    tk = [k_ for k_, v in orr.items() if k_.startswith("text") and torch.is_tensor(v) and k_ in ot and torch.is_tensor(ot[k_])]
    rep["6_text_outputs_compared"] = tk
    rep["6_text_outputs_equal"] = all(torch.equal(ot[k_].detach(), orr[k_].detach()) for k_ in tk if ot[k_].shape == orr[k_].shape)
    rep["stats"] = PQ.summary()
    keys = [k_ for k_ in rep if k_[:2] in ("3_", "4_", "5_", "6_") and isinstance(rep[k_], bool)]
    rep["boolean_checks_true"] = {k_: rep[k_] for k_ in keys}
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    print("[smoke_pev]", json.dumps(rep, default=float), flush=True)


if __name__ == "__main__":
    main()
