"""GLOBAL-DNA (2026-11-02; supervision decision_global_dna_stage_20261102.txt). Short extra training of ONLY global_adapter + codon_heads[0] on a
frozen working parent, with the existing full-DNA NT-Xent (DNACodonHashLoss._loss_ntxent_dna, called directly) on the final global-first (BIOG)
15-nt hard code of two image-only paired augmented views. Explicit STE: u = onehot(BIOG(raw)); global positions u0 = onehot0 - sg(c0) + c0 with c0 =
codon_heads[0] continuous_code (its input is the quantizer's straight-through token, so the gradient reaches global_adapter); local positions are the
constant one-hot (no gradient). Not an exact derivative of the projection.
  global_dna.py train --result_dir PARENT_EPOCH_DIR --out_dir CAND_EPOCH_DIR --ids_json RCP_OUT.json [--steps 200 --bs 64 --lr 1e-4 --tau 0.3
                      --seed 42] [--smoke K]
Fit rows = opt_train half A (rcp.py / ema_diag.py halves, ids hash-checked against the existing RC-P output); half B, validation and test rows are
never read. model.eval() throughout (CodonHead st=hard, quantizer EMA / revival gated on self.training); no caption input (text inputs None).
--smoke K: K steps plus the smoke checks (step-0 identity vs the CPU extraction path, gradients, frozen state, local RAW, hard similarity ==
1 - Hamming/15, validity, batch independence, paired views); writes no candidate checkpoint."""
import argparse, hashlib, json, os, shutil, sys, time

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
sys.path.insert(0, os.path.join(WT, "result/analysis/textdiag_2026-10/stageRA"))
import numpy as np, torch                                   # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules first
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import extraction_siglip2 as EX                             # noqa: E402
import loss_siglip2 as LS                                   # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
from slot_aware_projection import batch_global_first        # noqa: E402
for _m in (MS, DL, TR, EX, LS):
    assert _m.__file__.startswith(WT + "/"), _m.__file__
TRAIN_PREFIX = ("global_adapter.", "codon_heads.0.")


def ste_code(raw, cont0):
    """raw [B,15] long (model RAW bases), cont0 [B,3,4] global continuous code (grad) -> (u [B,15,4], proj [B,15] BIOG ints)."""
    proj = batch_global_first(raw.detach().cpu().numpy().astype(np.int8)).astype(np.int64)
    oh = F.one_hot(torch.from_numpy(proj).to(cont0.device), 4).to(cont0.dtype)            # [B, 15, 4], constant
    g = oh[:, :3] - cont0.detach() + cont0                                                # forward = BIOG one-hot, backward = continuous
    return torch.cat([g, oh[:, 3:]], dim=1), proj


def ntxent(u1, u2, tau):
    return LS.DNACodonHashLoss._loss_ntxent_dna(None, u1, u2, temperature=tau)          # the method reads no attribute of self


def build(result_dir, device):
    args = parse_args_txt(os.path.join(result_dir, "args.txt")); args.device = device; args.lambda_mec = 0.0
    chk = {"adapter_dropout 0": float(getattr(args, "adapter_dropout", 0.0)) == 0.0, "gumbel off": not bool(getattr(args, "use_gumbel_softmax", False)),
           "G0": bool(args.disable_global_gate), "codon_residual_gamma 0": float(args.codon_residual_gamma) == 0.0,
           "local_residual_quant off": not bool(getattr(args, "local_residual_quant", False)),
           "routed_cls_add_gamma 0": float(getattr(args, "routed_cls_add_gamma", 0.0)) == 0.0,
           "codon_input_source quantized": str(getattr(args, "codon_input_source", "quantized")) == "quantized",
           "c_global_source siglip2_global": str(getattr(args, "c_global_source", "")) == "siglip2_global",
           "quant_center_local off": not bool(getattr(args, "quant_center_local", False)),
           "pq_slot_subspace off": not bool(getattr(args, "pq_slot_subspace", False)), "siglip_cos": str(args.hash_target_mode) == "siglip_cos",
           "5 slots": int(args.num_semantic_parts) == 5 and int(args.num_codebooks) == 5}
    assert all(chk.values()), {k: v for k, v in chk.items() if not v}
    model = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(result_dir, "model_state_dict.pth")
    miss = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    apply_inference_epoch(model, ck, args); model.to(device); model.eval()
    assert model.global_adapter is not None and len(model.codon_heads) == 5 and model.codon_heads[0].structure == "shared"
    return args, model, ck, chk, miss


def dataset_and_split(args, ids_json):
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    opt = np.asarray(opt_idx.tolist()); perm = np.random.default_rng(0).permutation(len(opt))
    A = np.sort(perm[: len(opt) // 2]); B = np.sort(perm[len(opt) // 2:])                  # positions in opt (rcp.py / ema_diag.py)
    h = lambda x: hashlib.sha256(np.asarray(x, dtype=np.int64).tobytes()).hexdigest()[:16]
    ids = {"opt": h(opt.tolist()), "A": h(A), "B": h(B), "val": h(val_idx)}
    ref = json.load(open(ids_json))["ids"]
    assert ids == ref, ("A/B ids differ from the RC-P output", ids, ref)
    rowsA = opt[A]; rowsB = opt[B]
    assert not set(rowsA.tolist()) & set(rowsB.tolist()) and not set(rowsA.tolist()) & set(np.asarray(val_idx).tolist())
    return trainset, opt, A, B, val_idx, rowsA, rowsB, ids


def fwd(model, vt, vg):
    o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
              cached_visual_tokens_raw=vt, cached_visual_global=vg, cached_text_part_raw=None, cached_has_text=None)
    assert str(o.get("routing_mode")) != "text", o.get("routing_mode")
    return o


class Rows(torch.utils.data.Dataset):
    """trainset rows with the trainset row number attached (to prove every fit row is in half A)."""
    def __init__(self, ds, rows):
        self.ds, self.rows = ds, [int(r) for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        s = dict(self.ds[self.rows[i]]); s["_row"] = self.rows[i]
        return s


def batches(trainset, rows, bs, seed, steps):
    sub = Rows(trainset, rows); gen = torch.Generator().manual_seed(seed)
    ld = torch.utils.data.DataLoader(sub, batch_size=bs, shuffle=True, drop_last=True, num_workers=6, generator=gen, persistent_workers=True)
    n = 0
    while True:
        for b in ld:
            yield b; n += 1
            if n >= steps:
                return


def plain_codes(model, trainset, rows, device, bs=64):
    """Deployment forward on the plain view: (RAW [N,15], codebook indices [N,5])."""
    R, K = [], []
    with torch.no_grad():
        for s0 in range(0, len(rows), bs):
            smp = [trainset[int(i)] for i in rows[s0:s0 + bs]]
            o = fwd(model, torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(device), torch.stack([s["cached_visual_global"] for s in smp]).to(device))
            R.append(o["base_indices"].cpu()); K.append(o["codebook_indices"].cpu())
    return torch.cat(R).numpy(), torch.cat(K).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["train"]); ap.add_argument("--result_dir", required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--ids_json", required=True); ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--smoke", type=int, default=0); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); np.random.seed(a.seed)
    args, model, ck, chk, miss = build(a.result_dir, dev)
    trainset, opt, A, B, val_idx, rowsA, rowsB, ids = dataset_and_split(args, a.ids_json)
    steps = a.smoke if a.smoke else a.steps
    for n_, p in model.named_parameters():
        p.requires_grad_(n_.startswith(TRAIN_PREFIX))
    trained = [n_ for n_, p in model.named_parameters() if p.requires_grad]
    assert trained and all(n_.startswith(TRAIN_PREFIX) for n_ in trained), trained
    snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rep = {"result_dir": a.result_dir, "device": dev, "config": {k: getattr(a, k) for k in ("steps", "bs", "lr", "tau", "seed", "smoke")},
           "asserted_args": chk, "missing_keys_on_load": len(miss.missing_keys), "unexpected_keys_on_load": len(miss.unexpected_keys),
           "trained_params": trained, "n_trained": int(sum(model.get_parameter(n_).numel() for n_ in trained)), "ids": ids,
           "fit_rows_half_A": int(len(rowsA)), "opt": int(len(opt)), "half_B": int(len(rowsB))}
    probe = rowsA[:256]                                       # fixed probe rows (fit set) for step-0 / local-RAW checks
    raw0, k0 = plain_codes(model, trainset, probe, dev)
    if a.smoke:                                               # step-0 identity vs the CPU extraction path (the scorers' path) on the same rows
        cpu_args, cpu_model, _, _, _ = build(a.result_dir, "cpu")
        ld = torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, probe.tolist()), batch_size=64, shuffle=False, num_workers=0)
        ext = EX.encode_split(cpu_model, ld, "cpu", split_name="gd-smoke")
        rep["smoke_step0_raw_equal_cpu_extraction"] = float((ext["base_indices"] == raw0).all(1).mean())
        rep["smoke_step0_biog_equal_cpu_extraction"] = float((batch_global_first(ext["base_indices"].astype(np.int8)) == batch_global_first(raw0.astype(np.int8))).all(1).mean())
        one = np.stack([batch_global_first(ext["base_indices"][i:i + 1].astype(np.int8))[0] for i in range(16)])
        rep["smoke_biog_batch_independent"] = bool((one == batch_global_first(ext["base_indices"][:16].astype(np.int8))).all())
        _, cs = plain_codes(model, trainset, probe[:1], dev); _, cb = plain_codes(model, trainset, probe[:8], dev)
        r1, _ = plain_codes(model, trainset, probe[:1], dev); r8, _ = plain_codes(model, trainset, probe[:8], dev)
        rep["smoke_deploy_batch_independent_first_row"] = bool((r1[0] == r8[0]).all() and (cs[0] == cb[0]).all())
        del cpu_model
    opt_ = torch.optim.Adam([model.get_parameter(n_) for n_ in trained], lr=a.lr, weight_decay=0.0)
    log, t0 = [], time.time(); first = True; seen = set()
    for step, b in enumerate(batches(trainset, rowsA, a.bs, a.seed, steps)):
        bi = b["_row"]
        o1 = fwd(model, b["cached_visual_tokens_aug0"].to(dev), b["cached_visual_global_aug0"].to(dev))
        o2 = fwd(model, b["cached_visual_tokens_aug1"].to(dev), b["cached_visual_global_aug1"].to(dev))
        u1, p1 = ste_code(o1["base_indices"], o1["continuous_codes_per_codebook"][:, 0])
        u2, p2 = ste_code(o2["base_indices"], o2["continuous_codes_per_codebook"][:, 0])
        loss = ntxent(u1, u2, a.tau)
        opt_.zero_grad(set_to_none=True); loss.backward()
        if first:
            gn = {n_: float(model.get_parameter(n_).grad.norm()) if model.get_parameter(n_).grad is not None else None for n_ in trained}
            frozen_grads = [n_ for n_, p in model.named_parameters() if not p.requires_grad and p.grad is not None]
            rep["step1_grad_norms"] = gn; rep["step1_frozen_params_with_grad"] = frozen_grads
            if a.smoke:
                z = torch.cat([u1, u2]).detach().cpu(); pj = np.concatenate([p1, p2])
                sim = torch.einsum("brc,src->bsr", z, z).mean(-1).numpy(); ham = (pj[:, None, :] != pj[None, :, :]).sum(-1)
                rep["smoke_hard_sim_equals_1_minus_hamming_over_15"] = bool(np.allclose(sim, 1 - ham / 15.0, atol=1e-6))
                rep["smoke_biog_valid_fraction"] = float(is_valid_batch(pj.astype(np.int8)).mean()); rep["smoke_code_length"] = int(pj.shape[1])
                v0, v1 = b["cached_visual_tokens_aug0"], b["cached_visual_tokens_aug1"]
                rep["smoke_paired_views_differ_rows"] = float((v0 != v1).flatten(1).any(1).float().mean())
            rep["fit_rows_step1_in_half_A"] = bool(set(np.asarray(bi).tolist()) <= set(rowsA.tolist()))
            first = False
        opt_.step()
        with torch.no_grad():
            pos = float(torch.einsum("brc,brc->br", u1.detach(), u2.detach()).mean())
            g_agree = float((p1[:, :3] == p2[:, :3]).all(1).mean())
        seen.update(np.asarray(bi).tolist())
        log.append({"step": step + 1, "loss": float(loss), "pos_sim": pos, "global_codon_view_agreement": g_agree, "sec": round(time.time() - t0, 2)})
        if (step + 1) % 20 == 0 or step + 1 == steps or step < 3:
            print(f"[gd] step {step + 1}/{steps} loss {float(loss):.4f} pos_sim {pos:.4f} global-view-agree {g_agree:.3f} {time.time() - t0:.1f}s", flush=True)
    rep["fit_rows_all_in_half_A"] = bool(seen <= set(rowsA.tolist())); rep["fit_rows_distinct"] = len(seen)
    rep["train_seconds"] = round(time.time() - t0, 2); rep["sec_per_step"] = round(rep["train_seconds"] / max(1, steps), 3); rep["log"] = log
    after = model.state_dict()
    changed_frozen = [k for k, v in snap.items() if not k.startswith(TRAIN_PREFIX) and not torch.equal(v, after[k].detach().cpu())]
    changed_trained = [k for k in snap if k.startswith(TRAIN_PREFIX) and not torch.equal(snap[k], after[k].detach().cpu())]
    rep["frozen_state_changed"] = changed_frozen; rep["trained_state_changed"] = changed_trained
    raw1, k1 = plain_codes(model, trainset, probe, dev)
    rep["probe_local_raw_unchanged"] = bool((raw1[:, 3:] == raw0[:, 3:]).all()) and bool((k1[:, 1:] == k0[:, 1:]).all())
    rep["probe_global_codeword_changed_frac"] = float((k1[:, 0] != k0[:, 0]).mean()); rep["probe_global_raw_codon_changed_frac"] = float((raw1[:, :3] != raw0[:, :3]).any(1).mean())
    b0, b1 = batch_global_first(raw0.astype(np.int8)), batch_global_first(raw1.astype(np.int8))
    rep["probe_local_biog_changed_frac"] = float((b0[:, 3:] != b1[:, 3:]).any(1).mean())
    os.makedirs(a.out_dir if not a.smoke else os.path.dirname(a.out_dir), exist_ok=True)
    if not a.smoke:                                           # candidate epoch dir: parent files + updated weights + refreshed sidecar
        cpu_sd = {k: v.detach().cpu() for k, v in after.items()}
        base = torch.load(ck, map_location="cpu", weights_only=False)
        assert set(cpu_sd) >= set(base), "state keys missing"
        new = {k: (cpu_sd[k] if k.startswith(TRAIN_PREFIX) else base[k]) for k in base}
        os.makedirs(a.out_dir, exist_ok=True); shutil.copy2(os.path.join(a.result_dir, "args.txt"), os.path.join(a.out_dir, "args.txt"))
        dst = os.path.join(a.out_dir, "model_state_dict.pth"); torch.save(new, dst)
        side = json.load(open(ck + ".runtime.json")); side["checkpoint_path"] = dst
        side["checkpoint_sha256"] = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        side.setdefault("extra", {})["global_dna"] = {"parent": ck, "parent_sha256": json.load(open(ck + ".runtime.json"))["checkpoint_sha256"],
                                                      "trained": list(TRAIN_PREFIX), "config": rep["config"]}
        json.dump(side, open(dst + ".runtime.json", "w"), indent=2)
        rep["candidate_checkpoint"] = dst; rep["candidate_sha256"] = side["checkpoint_sha256"]
    out_json = (a.out_dir.rstrip("/") + "_smoke.json") if a.smoke else os.path.join(a.out_dir, "global_dna_train.json")
    json.dump(rep, open(out_json, "w"), indent=1, default=float)
    print("[gd] done", json.dumps({k: rep[k] for k in rep if k not in ("log", "trained_params", "step1_grad_norms")}, default=float), flush=True)


if __name__ == "__main__":
    main()
