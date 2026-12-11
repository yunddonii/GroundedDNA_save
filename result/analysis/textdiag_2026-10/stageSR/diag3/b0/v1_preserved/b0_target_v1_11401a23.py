"""B0 -- caption-side target quality reference for CURRENT s42 COCO (endpoint e044), scored on the SR human ground truth.

Label (fixed, A03 / supervision 2026-11-26): "training-source provenance unknown; reference value reconstructed with the
FIXED CURRENT SOURCE". The run's records carry no source hash and the loss/model source was first committed after the run
(84a7acc8, 2026-10-31 20:43 > run start 01:27). Nothing here is an upper bound on the image code, a student result, or a
recovered historical training signal.

What is read (text side only; the image path is NOT run except in the one real-path equivalence check below):
  stage T1  cached caption features  text_part.f16.npy rows -> float32, first N_PARTS columns (dataloaders.get, line ~604)
  stage T2  per-slot partial whitening  model._whiten_slots(raw, 0) -> raw dtype       (text_embed_transform partial_whiten)
  stage T3  per-slot text adapter  model.text_adapter[m](.)  -> text_part_tokens [B, M, D]
  stage T4  codeword TARGET (text_code_kl, own-caption form): local slot m = 1..M-1,
            p_t = softmax(cos(text_part_tokens[:, m], C_m) / tau_t) over active codewords (inactive logit -1e9),
            conf = clamp(1 - H(p_t)/log K, 0, 1), zeroed when conf <= threshold; target = argmax p_t.
            C = quantizer.get_effective_codebooks(), active = quantizer.get_effective_active_mask() (eval; no EMA step).
  stage T5  text-DNA path (text_hash_ntxent per_codebook): quantizer(text_part_tokens) codeword (euclidean VQ) and the codon
            heads' RAW codon (argmax per nucleotide; no bio projection), via model._encode_text_tokens_to_dna(
            allow_mm_ema=False, deterministic_codon=True, local_global_context=None). This is the instance-contrast PARTNER
            code of the image codon, not a training target; reported separately.
  image     CURRENT s42 final slot codon (BIOG) from the validated SR code file, as in D1 (side-by-side only).
Checks (refuse on failure): enabled-path flags (args + model attributes), checkpoint sha = the SR extraction record and the
run's runtime record, code-file validation (diag_d1d2.load_fixed_codes), row alignment (dataset paths == code paths),
dataset text rows == direct cache rows (64 rows), REAL-PATH equivalence (a train-mode forward of a deep copy on 64 gallery
rows reproduces text_part_tokens within 1e-6 and the same targets), determinism (stage T1-T5 twice on 512 rows, bitwise),
buffer / parameter invariance (state hash before == after), finite values.
Scoring: SR axes O / A / L (human labels / human captions; never the training captions), validation queries x opt_train
gallery, pair metrics E1 / U1 / precision / lift with supports (stageSR/diag pair_block), per local slot. Confidence:
target rows with conf <= threshold are reported separately (coverage of query / gallery rows and of judged pairs).
Usage: b0_target.py --out OUT.json     (OUT must not exist)
"""
import argparse
import copy
import hashlib
import io
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WT = "/home/yschoi/gdna_textdiag"
PROD_SR = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR"
RUN = "/home/yschoi/GroundedDNA/result/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42+bs+64+e+60+proj_lr+0.001"
E044 = os.path.join(RUN, "epoch_ckpt", "e044")
CKPT_SHA = "27c73d2c5e83774c4bee81a807563f64dd2cb24c2aacdd7838cf688f5f8a71d1"   # SR attempt-2 extraction record (same e044 file)
AXES = ("O", "A", "L")
N_EQ = 64
TOL_EQ = 1e-6
LABEL = ("B0 caption-target quality REFERENCE; training-source provenance unknown; reconstructed with the fixed current "
         "source; not an upper bound, not a student result, not a recovered historical signal")
# enabled-path expectations for CURRENT s42 (args.txt values as strings; None = flag must be absent from args.txt)
EXPECT_ARGS = {
    "text_embed_transform": "partial_whiten", "text_whiten_per_slot": "True", "use_codebook_text_prompts": "False",
    "use_text_token_attention": "False", "per_slot_text_adapter": "True", "text_transform_routing_only": "False",
    "bidirectional_token_prune": "False", "soft_visual_grounded_text_pool": "False",
    "cosine_visual_grounded_text_pool": "False", "axis_center": "none", "lambda_text_code_kl": "0.1",
    "text_code_kl_path": "text", "text_code_kl_share": "0.0", "text_code_kl_skip_global": "True",
    "text_code_kl_tau_t": "0.07", "text_code_kl_conf_threshold": "0.2", "text_code_kl_target": None,
    "disable_global_gate": "True", "text_codon_global_context": "none", "local_residual_quant": "False",
    "codon_input_source": "quantized", "codon_residual_gamma": "0.0", "codon_text_anchor": "False", "mm_ema": "False",
    "lambda_text_hash_ntxent": "0.1", "text_hash_ntxent_mode": "per_codebook", "adapter_dropout": "0.0",
    "hash_target_mode": "siglip_cos", "vq_distance_mode": "euclidean",
}


class B0Error(RuntimeError):
    pass


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def args_raw(path):
    import re
    out = {}
    for line in open(path):
        m = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def check_enabled_args(raw):
    bad = {}
    for k, v in EXPECT_ARGS.items():
        got = raw.get(k)
        if v is None:
            if k in raw:
                bad[k] = (got, "absent")
        elif got != v:
            bad[k] = (got, v)
    if bad:
        raise B0Error(f"enabled-path flags differ from the reconstructed path (got, expected): {bad}")
    return {k: raw.get(k, "ABSENT") for k in EXPECT_ARGS}


def check_model_path(model, nn):
    """Model attributes of the text path the reconstruction follows."""
    q = model.quantizer
    checks = {
        "codebook_text_prompts is None": getattr(model, "codebook_text_prompts", None) is None,
        "per-slot text adapter (ModuleList)": isinstance(model.text_adapter, nn.ModuleList),
        "clip_text_suffix is None": getattr(model, "clip_text_suffix", None) is None,
        "partial_whiten per slot": getattr(model, "text_embed_transform", None) == "partial_whiten" and bool(getattr(model, "_text_whiten_per_slot", False)),
        "quantizer not shared / rigid / sphere": not q.share_codebook and not q.rigid_local and not q.sphere_local,
        "no dropout p>0 / batch norm in the text adapter": not any(
            (isinstance(mod, nn.Dropout) and mod.p > 0) or isinstance(mod, nn.modules.batchnorm._BatchNorm)
            for mod in model.text_adapter.modules()),
        "mm_ema off": not bool(getattr(model, "mm_ema", False)),
    }
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise B0Error(f"model text path differs from the reconstruction: {bad}")
    return checks


def state_hash(model):
    """sha256 over every state-dict entry (name, dtype, shape, bytes)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- pure math (tested directly)
def target_from_tokens(text_tokens, codebooks, active_mask, tau_t, conf_threshold, torch, F):
    """Stage T4 for local slots 1..M-1: returns (target [B, M-1] int64, conf [B, M-1] float64 after thresholding,
    conf_raw [B, M-1], p_t list). Same operations as loss_siglip2._loss_text_code_kl_per_codebook (own-caption form)."""
    B, M, D = text_tokens.shape
    if codebooks.shape[0] != M or codebooks.shape[2] != D:
        raise B0Error(f"codebooks {tuple(codebooks.shape)} vs text tokens {tuple(text_tokens.shape)}")
    K = int(codebooks.shape[1])
    z_t_n = F.normalize(text_tokens, dim=-1)
    cb_n = F.normalize(codebooks, dim=-1)
    log_K = math.log(float(K))
    tgts, confs, raws, pts = [], [], [], []
    for m in range(1, M):
        logits_t = z_t_n[:, m, :] @ cb_n[m].T / max(float(tau_t), 1e-6)
        if active_mask is not None:
            active = active_mask[m].to(dtype=torch.bool)
            logits_t = torch.where(active.unsqueeze(0), logits_t, torch.full_like(logits_t, -1e9))
        p_t = F.softmax(logits_t, dim=-1)
        ent = -(p_t * (p_t.clamp_min(1e-8)).log()).sum(dim=-1)
        conf_raw = (1.0 - ent / log_K).clamp(0.0, 1.0)
        conf = torch.where(conf_raw > conf_threshold, conf_raw, torch.zeros_like(conf_raw)) if conf_threshold > 0 else conf_raw
        tgts.append(p_t.argmax(dim=-1))
        confs.append(conf)
        raws.append(conf_raw)
        pts.append(p_t)
    return torch.stack(tgts, 1), torch.stack(confs, 1).double(), torch.stack(raws, 1).double(), pts


def codon_ids_from_continuous(cont, n_slots, torch):
    """[B, n_slots*3, 4] probabilities -> [B, n_slots] codon id = 16*n0 + 4*n1 + n2 of the per-nucleotide argmax."""
    nt = cont.argmax(dim=-1).reshape(cont.shape[0], n_slots, 3)
    return (16 * nt[..., 0] + 4 * nt[..., 1] + nt[..., 2]).long()


def keep_restricted(judged, keep_q, keep_g):
    return judged & keep_q[:, None] & keep_g[None, :]


def check_ckpt_identity(got, runtime):
    """Checkpoint bytes, the run's runtime record and the SR extraction record must all name CKPT_SHA, at epoch 44."""
    if got != CKPT_SHA or runtime.get("checkpoint_sha256") != CKPT_SHA or int(runtime.get("checkpoint_epoch_zero_based", -1)) != 44:
        raise B0Error(f"checkpoint identity: bytes {got}, runtime {runtime.get('checkpoint_sha256')}, "
                      f"epoch {runtime.get('checkpoint_epoch_zero_based')}")


def check_aligned(a, b, what):
    if list(a) != list(b):
        n = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
        raise B0Error(f"{what}: {n} positions differ (row alignment)")


def deterministic(first, again, torch):
    if set(first) != set(again) or not all(torch.equal(first[k], again[k]) for k in first):
        raise B0Error("text stages are not deterministic on the same rows")
    return True


def check_state_invariant(h0, h1):
    if h0 != h1:
        raise B0Error("model state changed during B0 (buffers / parameters)")


def equivalence_verdict(max_abs, same_targets):
    if not (max_abs <= TOL_EQ and same_targets):
        raise B0Error(f"real-path equivalence failed: max |diff| {max_abs}, same targets {same_targets}")


# --------------------------------------------------------------------------------------------- model side
def text_stages(model, raw, torch, F, tau_t, conf_thr):
    """Stages T2-T5 on float32 raw [B, N_PARTS, P] (model in eval, no grad)."""
    w = model._whiten_slots(raw, 0).to(raw.dtype)
    toks = torch.stack([model.text_adapter[m](w[:, m, :]) for m in range(w.shape[1])], dim=1)
    q = model.quantizer
    cb, act = q.get_effective_codebooks(), q.get_effective_active_mask()
    tgt, conf, conf_raw, _ = target_from_tokens(toks, cb, act, tau_t, conf_thr, torch, F)
    dna = model._encode_text_tokens_to_dna(toks, allow_mm_ema=False, deterministic_codon=True, local_global_context=None)
    vq = dna["codebook_indices"]
    codon = codon_ids_from_continuous(dna["continuous_code"], toks.shape[1], torch)
    for name, t in (("tokens", toks), ("conf", conf_raw), ("continuous", dna["continuous_code"])):
        if not bool(torch.isfinite(t).all()):
            raise B0Error(f"non-finite {name}")
    return {"tokens": toks, "target": tgt, "conf": conf, "conf_raw": conf_raw, "vq": vq, "codon": codon}


def build(threads):
    sys.path.insert(0, WT)
    sys.path.insert(0, os.path.join(WT, "scripts"))
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(int(threads))
    import model_siglip2 as MS
    import dataloaders as DL
    import train_siglip2 as TR
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    for mod in (MS, DL, TR):
        if not os.path.realpath(mod.__file__).startswith(WT + "/"):
            raise B0Error(f"{mod.__name__} not imported from {WT}: {mod.__file__}")
    ckpt = os.path.join(E044, "model_state_dict.pth")
    with open(ckpt, "rb") as f:
        raw_ckpt = f.read()
    got = hashlib.sha256(raw_ckpt).hexdigest()
    rt = json.load(open(ckpt + ".runtime.json"))
    check_ckpt_identity(got, rt)
    araw = args_raw(os.path.join(E044, "args.txt"))
    flags = check_enabled_args(araw)
    args = parse_args_txt(os.path.join(E044, "args.txt"))
    args.device = "cpu"
    args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    res = model.load_state_dict(torch.load(io.BytesIO(raw_ckpt), map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys if "backbone." not in k]
    if bad or res.unexpected_keys:
        raise B0Error(f"state dict load: missing {bad[:5]} unexpected {res.unexpected_keys[:5]}")
    resolved = apply_inference_epoch(model, ckpt, args)
    model.eval()
    mchecks = check_model_path(model, nn)
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
        return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    return {"torch": torch, "nn": nn, "F": F, "MS": MS, "model": model, "args": args, "trainset": trainset, "flags": flags,
            "model_checks": mchecks, "ckpt": {"path": ckpt, "sha256": got, "runtime_record": rt.get("checkpoint_sha256"),
                                               "epoch": getattr(resolved, "epoch", None)},
            "imported": imported_sources()}


def imported_sources():
    """sha256 of every imported module file under the shared tree or the main tree (analysis folders excluded: the SR /
    diag modules are recorded by diag_d1d2.production_modules and this tool by its own sha)."""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not (isinstance(f, str) and os.path.isabs(f) and os.path.isfile(f)):
            continue
        p = os.path.realpath(f)
        if (p.startswith(WT + "/") or p.startswith("/home/yschoi/GroundedDNA/")) and "/result/" not in p:
            out[p] = sha_file(p)
    return dict(sorted(out.items()))


def real_path_equivalence(env, g_idx, raw_rows, stages_eq):
    """One train-mode forward of a DEEP COPY (buffers of the copy may move; the copy is discarded) on the first N_EQ gallery
    rows, fed exactly like the trainer's view-1 call; its text_part_tokens must equal the reconstruction."""
    torch = env["torch"]
    from torch.utils.data import DataLoader, Subset
    dl = DataLoader(Subset(env["trainset"], [int(i) for i in g_idx[:N_EQ]]), batch_size=N_EQ, shuffle=False, num_workers=0)
    batch = next(iter(dl))
    tp = batch["cached_text_part_raw"]
    root = __import__("sr_data").DS_ROOT["coco"]
    SC = __import__("sr_score")
    check_aligned(SC.canonical_paths(list(batch["image_path"]), root),
                  SC.canonical_paths([env["trainset"].img_paths[int(i)] for i in g_idx[:N_EQ]], root), "equivalence batch paths")
    if not torch.equal(tp, raw_rows[:N_EQ]):
        raise B0Error("dataset text rows differ from the direct cache rows")
    m2 = copy.deepcopy(env["model"]).train()
    with torch.no_grad():
        out = m2(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                 cached_visual_tokens_raw=batch["cached_visual_tokens_raw"], cached_visual_global=batch["cached_visual_global"],
                 cached_text_part_raw=tp, cached_has_text=batch["has_text"])
    ref = out.get("text_part_tokens")
    if ref is None or tuple(ref.shape) != tuple(stages_eq["tokens"].shape):
        raise B0Error(f"forward text_part_tokens missing or shaped {None if ref is None else tuple(ref.shape)}")
    d = float((ref.float() - stages_eq["tokens"].float()).abs().max())
    del m2
    from torch.nn import functional as F
    q = env["model"].quantizer
    tgt_fwd, _, _, _ = target_from_tokens(ref, q.get_effective_codebooks(), q.get_effective_active_mask(),
                                          float(env["args"].text_code_kl_tau_t), float(env["args"].text_code_kl_conf_threshold), torch, F)
    same_tgt = bool(torch.equal(tgt_fwd, stages_eq["target"]))
    equivalence_verdict(d, same_tgt)
    return {"rows": N_EQ, "max_abs_diff_text_part_tokens": d, "tolerance": TOL_EQ, "targets_identical": same_tgt}


def score(axes, z, codes, keep, AX, SC, pair_block):
    root = __import__("sr_data").DS_ROOT["coco"]
    q, g = SC.check_internal(z, axes["_paths"], root, "codes")
    out, cov = {}, {}
    for ax in AXES:
        share, judged = AX.share_judged(axes[ax], q, g)
        out[ax] = {}
        for m in range(1, 5):
            row = {}
            for name, (a, b) in codes.items():
                equal = a[:, m - 1][:, None] == b[:, m - 1][None, :]
                row[name] = pair_block(equal, share, judged)
            kq, kg = keep[0][:, m - 1], keep[1][:, m - 1]
            jk = keep_restricted(judged, kq, kg)
            a, b = codes["target_codeword"]
            row["target_codeword_conf_kept"] = pair_block(a[:, m - 1][:, None] == b[:, m - 1][None, :], share, jk)
            cov.setdefault(f"slot{m}", {})[ax] = {"judged_pairs": int(judged.sum()), "judged_pairs_both_kept": int(jk.sum()),
                                                  "pair_coverage": float(jk.sum() / judged.sum()) if judged.sum() else None}
            out[ax][f"slot{m}"] = row
    return out, cov


def run(out_path, threads=8):
    if os.path.exists(out_path):
        raise B0Error(f"{out_path} exists; B0 runs once")
    t0 = time.time()
    sys.path.insert(0, PROD_SR)
    sys.path.insert(0, os.path.join(PROD_SR, "diag"))
    import sr_axes as AX
    import sr_score as SC
    import diag_d1d2 as DG
    deps = DG.production_modules()
    z, codes_meta = DG.load_fixed_codes(f"{DG.CURRENT_NAME}={DG.CURRENT_PATH}")
    env = build(threads)
    torch, F, model, args = env["torch"], env["F"], env["model"], env["args"]
    tau_t, thr = float(args.text_code_kl_tau_t), float(args.text_code_kl_conf_threshold)
    ts = env["trainset"]
    q_idx, g_idx = np.asarray(z["q_rows"], np.int64), np.asarray(z["g_rows"], np.int64)
    rows = np.asarray(ts._feat_cache_rows, np.int64)
    q_cache, g_cache = rows[q_idx], rows[g_idx]
    cache = ts._feat_cache
    root = __import__("sr_data").DS_ROOT["coco"]
    for side, idx, zp in (("query", q_idx, z["q_paths"]), ("gallery", g_idx, z["g_paths"])):
        check_aligned(SC.canonical_paths([ts.img_paths[int(i)] for i in idx], root), SC.canonical_paths(list(zp), root),
                      f"dataset vs code-file {side} paths")
    n_parts = int(model.quantizer.codebooks.shape[0])
    text_part = cache.text_part
    raw_q = torch.from_numpy(np.asarray(text_part[q_cache], dtype=np.float32))[:, :n_parts]
    raw_g = torch.from_numpy(np.asarray(text_part[g_cache], dtype=np.float32))[:, :n_parts]
    has_q, has_g = np.asarray(cache.has_text[q_cache], bool), np.asarray(cache.has_text[g_cache], bool)
    h0 = state_hash(model)
    with torch.no_grad():
        first = text_stages(model, raw_g[:512], torch, F, tau_t, thr)
        again = text_stages(model, raw_g[:512], torch, F, tau_t, thr)
        det = deterministic(first, again, torch)
        eqv = real_path_equivalence(env, g_idx, raw_g, {k: v[:N_EQ] for k, v in first.items()})
        sq = text_stages(model, raw_q, torch, F, tau_t, thr)
        sg = text_stages(model, raw_g, torch, F, tau_t, thr)
    h1 = state_hash(model)
    check_state_invariant(h0, h1)
    img_q, img_g = SC.codon_id(z["q_slot"])[:, 1:5], SC.codon_id(z["g_slot"])[:, 1:5]
    codes = {"target_codeword": (sq["target"].numpy(), sg["target"].numpy()),
             "text_vq_codeword": (sq["vq"][:, 1:5].numpy(), sg["vq"][:, 1:5].numpy()),
             "text_raw_codon": (sq["codon"][:, 1:5].numpy(), sg["codon"][:, 1:5].numpy()),
             "image_final_codon_BIOG": (np.asarray(img_q), np.asarray(img_g))}
    keep = ((sq["conf"] > 0).numpy(), (sg["conf"] > 0).numpy())
    axes = AX.build_axes("coco", with_captions=True)
    scores, cov = score(axes, z, codes, keep, AX, SC, DG.pair_block)
    desc = {}
    for m in range(1, 5):
        tg = sg["target"][:, m - 1].numpy()
        desc[f"slot{m}"] = {
            "kept_fraction_query": float(keep[0][:, m - 1].mean()), "kept_fraction_gallery": float(keep[1][:, m - 1].mean()),
            "conf_raw_mean_gallery": float(sg["conf_raw"][:, m - 1].mean()),
            "distinct_targets_gallery": int(len(np.unique(tg))),
            "target_vs_text_vq_agreement_gallery": float((tg == sg["vq"][:, m].numpy()).mean()),
            "has_text_fraction_gallery": float(has_g.mean()), "has_text_fraction_query": float(has_q.mean())}
    res = {"label": LABEL, "tool_sha256": sha_file(os.path.abspath(__file__)), "seconds": None,
           "provenance": {"status": "unknown", "basis": "run records carry no source hash; earliest commit of the "
                          "loss/model source 84a7acc8 (2026-10-31 20:43) is after the run start (2026-10-31 01:27); no pin "
                          "from that window hashes them", "text_code_kl_target": "absent from args.txt; the current "
                          "parser default is own_text; the caption_centroid option carries a 2026-11-13 date (after the run)",
                          "validation_loss_reproduction": "NA: val_loss_text_code_kl is 0.0 at every epoch (the text path "
                          "runs only in training mode); the eval-mode text-DNA path feeds UNWHITENED captions, so the logged "
                          "val text_hash_ntxent is not the training-time path"},
           "enabled_path": {"args": env["flags"], "model": env["model_checks"]},
           "checkpoint": env["ckpt"], "codes": codes_meta, "dependencies": deps, "imported_tree_sources": imported_sources(),
           "checks": {"determinism_512_rows": det, "real_path_equivalence": eqv, "state_hash_before": h0, "state_hash_after": h1,
                      "state_invariant": h0 == h1},
           "params": {"tau_t": tau_t, "conf_threshold": thr, "codebook_size": int(model.quantizer.codebooks.shape[1]),
                      "n_parts": n_parts, "axes": list(AXES), "n_query": int(len(q_idx)), "n_gallery": int(len(g_idx))},
           "coverage": cov, "descriptive": desc, "scores": scores}
    res["seconds"] = round(time.time() - t0, 1)
    with open(out_path + ".tmp", "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    os.replace(out_path + ".tmp", out_path)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    try:
        res = run(a.out, a.threads)
    except (B0Error, OSError, ValueError, RuntimeError, AssertionError) as e:
        print(f"[b0] refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[b0] done in {res['seconds']} s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
