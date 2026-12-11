"""Stage BB D-b (2026-11-25): CLIP TEXT layer-10 input cache ("text prefix").

Design: stageBB/DB_TEXT_CONSUMERS.md v3 section 2; supervision audit audit_BB_Db_design_builderprep_20261125 (B1 causal mask and
negative control, B2 mask delivery and the L=16 storage contract).

Source = a stage-BB visual prefix cache (<dataset>_pfx10: setting1 train-split rows 0..n-1; its text files are its donor's first n
rows). For the slot 1-4 caption fields (SLOT_MAP order) of every row, store in a NEW directory:
  text_prefix_l10.f16.npy   [n, 4, 16, 512]  the FIRST 16 positions of HF CLIPTextModel hidden_states[10] computed on the ORIGINAL
                                              64-token input (tokenizer contract unchanged: padding="max_length", truncation=True,
                                              max_length=64, attention mask) = the input of text block 10 (position embeddings in)
  text_prefix_mask.bool.npy [n, 4, 16]       attention_mask[:, :16]; equal to arange(16) <= eos (contiguous), checked for every row
  text_prefix_eos.i16.npy   [n, 4]           EOS position = first <|endoftext|> = argmax(input_ids) = attention_mask.sum - 1; < 16
  text_prefix_ids.i32.npy   [n, 4, 16]       input_ids[:, :16] (checks only)
L_STORE = 16 is a STORAGE length, not a tokenizer change: under the causal mask no position after the EOS can reach the EOS row, so
the pooled feature from the first 16 positions equals the full-64 one whenever every eos < 16 (checked for all rows before anything
is kept, and measured by P0b on every batch).

Suffix (the computation the model will run, `text_suffix(mode="causal")`): h10 -> text layers 10 and 11, each called with
attention_mask = transformers.masking_utils.create_causal_mask(text_config, h, mask2d, past_key_values=None) and is_causal=True,
exactly as CLIPTextTransformer.forward of the installed transformers -> final_layer_norm -> row at eos -> text_projection.
CLIPAttention.is_causal is False, so layer(h, None) (the vision-suffix call) runs BIDIRECTIONALLY; the bidirectional NEGATIVE
CONTROL is defined as attention_mask=None AND is_causal=False (mode "bidirectional"). Two documentation-only modes show why weaker
"negative controls" are not ones: "mask_none_is_causal_true" (SDPA restores causal attention) and "causal_no_padding" (with a
contiguous prefix the EOS row never sees a padded key, so dropping only the padding mask leaves the pooled value unchanged).

Checks (thresholds fixed in advance; the gate reads UNROUNDED values; a failure is reported, never relaxed):
  T0 source + tokens, ALL rows, before any model weight is loaded: source cache meta (visual prefix passed, text_encoder contract
     64 / max_length / get_text_features), SLOT_MAP = meta text_part_slot_map with slot 0 = PLACEHOLDER_ZEROS, caption file sha =
     meta, donor meta sha = meta, image_ids = donor ids[:n], text_part = donor text_part[:n] bit for bit with column 0 all zero,
     has_text = donor[:n] = the build_v6_cache rule; tokens: BOS first, token at eos is <|endoftext|>, eos = argmax(ids) = first
     <|endoftext|>, mask contiguous, no caption longer than 64 tokens, every eos < 16.
  P0 every batch, fp32: (a) suffix(full-64 h10) vs the same forward's text_projection(pooler_output), max |d| < 1e-4; (b) suffix(first
     16 positions) vs suffix(full 64), max |d| < 1e-4; (c) first batch: get_text_features (how text_part was built) vs that reference,
     finite and max |d| < 1e-4 -- part of the gate; a missing value fails (audit G1).
  P1 every row and slot: suffix(fp16-stored 16-position prefix) vs the source cache's text_part[:, 1:5] (fp16) min cos >= .999.
  P2 every tensor finite, every batch (a non-finite value is recorded and fails; it never enters a running minimum or maximum).
  P3 rows written = rows requested, in order.
  PC causal sentinel, first batch, on real prefixes: for sequences with eos >= 2 and q = eos - 1, replacing positions > q with
     noise leaves the layer-11 outputs at positions <= q unchanged on the causal path (max |d| < 1e-5) and CHANGES them on the
     bidirectional control (max |d| > 1e-3). Both must hold, and both readings must be present and finite: a missing, NaN or +-inf
     reading fails PC and is recorded as a P2 non-finite value (audit G2).
Order (audit 11:0x): T0 (source, snapshot path from metadata, tokenizer identity, token checks) completes BEFORE any CLIP weight is
read; load_pinned_clip runs only afterwards and must return the same snapshot directory.
Modes:
  --pc_rows K  K rows evenly spaced over 0..n-1 (np.unique(np.linspace(0, n-1, K).astype(int64))); T0 still covers ALL rows; writes
               only <report_dir>/pc_text_<dataset>.json.
  --full       every row into a NEW, empty --out_dir on the source's filesystem. Arrays are written as .partial; ONLY when every check
               passes are they renamed, every source file except meta.json hard-linked, and meta.json written (= source meta + a text
               section + text_positive_controls_pass true). On failure: .partial arrays + FAILED_REPORT.json, no meta.json.
Model identity: CLIP and the tokenizer load ONLY from the revision snapshot that the source meta's hf_provenance names
(load_pinned_clip of stageBB/build_prefix_cache.py, imported by path; load_pinned_tokenizer below), local_files_only=True.
Usage: build_text_prefix.py --dataset {flickr25k,nuswide,mscoco} (--pc_rows K --report_dir DIR | --full --out_dir DIR) [--batch 64]
"""
import argparse, hashlib, importlib.util, json, math, os, shutil, sys, time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); BB = os.path.dirname(HERE)
VISUAL_BUILDER = os.path.join(BB, "build_prefix_cache.py")
SOURCE = {"mscoco": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f_pfx10",
          "nuswide": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f_pfx10",
          "flickr25k": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f_pfx10"}
BOS_ID, EOS_ID = 49406, 49407
MAX_LEN = 64; L_STORE = 16; N_SLOTS = 4; PREFIX_LAYER = 10
H_TXT = 512                                                  # text hidden width (the prefix)
D_TXT = 512                                                  # projected feature width (text_part); equal to H_TXT for ViT-B/16, kept apart
COS_MIN = 0.999; P0_MAXABS = 1e-4; SENT_SAME = 1e-5; SENT_DIFF = 1e-3
EXPECT_TEXT_ENCODER = {"max_length": 64, "padding": "max_length", "features": "get_text_features"}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json")
ARRAYS = {"text_prefix_l10.f16.npy": (np.float16, (N_SLOTS, L_STORE, H_TXT)), "text_prefix_mask.bool.npy": (np.bool_, (N_SLOTS, L_STORE)),
          "text_prefix_eos.i16.npy": (np.int16, (N_SLOTS,)), "text_prefix_ids.i32.npy": (np.int32, (N_SLOTS, L_STORE))}
MODES = ("causal", "bidirectional", "mask_none_is_causal_true", "causal_no_padding")


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ captions and source cache (T0, no model)

def read_captions(path):
    cap, prob = {}, set()
    for line in open(path):
        r = json.loads(line); cap[r["image_id"]] = r.get("codebook_texts") or {}
        if r.get("_problems"):
            prob.add(r["image_id"])
    return cap, prob


def caption_strings(ids, cap, fields):
    """Exactly stageV6/build_v6_cache.py line 95: row-major (row, field), unstripped, missing -> ''."""
    return [str(cap.get(i, {}).get(k, "") or "") for i in ids for k in fields]


def has_text_rule(ids, cap, prob, fields):
    """Exactly stageV6/build_v6_cache.py line 98."""
    return np.array([i in cap and i not in prob and all(str(cap[i].get(k, "")).strip() for k in fields) for i in ids], bool)


def check_source(src):
    """T0 source part. Returns (info, problems); any problem fails T0 (nothing is loaded or written)."""
    P = []; info = {"source": src}
    meta = json.load(open(os.path.join(src, "meta.json")))
    if meta.get("visual_input") != "clip_prefix_l10" or meta.get("positive_controls_pass") is not True:
        P.append("source is not a passed visual prefix cache (visual_input / positive_controls_pass)")
    te = meta.get("text_encoder") or {}
    for k, v in EXPECT_TEXT_ENCODER.items():
        if te.get(k) != v:
            P.append(f"text_encoder.{k} = {te.get(k)!r}, expected {v!r}")
    if meta.get("text_max_length") != MAX_LEN:
        P.append(f"text_max_length {meta.get('text_max_length')!r} != {MAX_LEN}")
    slots = json.load(open(os.path.join(src, "SLOT_MAP.json")))["slots"]
    if slots != meta.get("text_part_slot_map"):
        P.append(f"SLOT_MAP {slots} != meta text_part_slot_map {meta.get('text_part_slot_map')}")
    if len(slots) != 1 + N_SLOTS or slots[0] != "PLACEHOLDER_ZEROS":
        P.append(f"SLOT_MAP must be PLACEHOLDER_ZEROS + {N_SLOTS} fields: {slots}")
    fields = list(slots[1:])
    capf = os.path.join(src, os.path.basename(str(meta.get("captions_file", ""))))
    if not os.path.isfile(capf) or sha256_file(capf) != meta.get("captions_sha256"):
        P.append(f"caption file {capf} missing or sha256 != meta captions_sha256")
    donor = str(meta.get("donor_cache", ""))
    if not os.path.isfile(os.path.join(donor, "meta.json")) or sha256_file(os.path.join(donor, "meta.json")) != meta.get("donor_meta_sha256"):
        P.append("donor meta.json missing or sha256 != meta donor_meta_sha256")
        return dict(info, fields=fields, captions=capf, meta=meta), P
    ids = json.load(open(os.path.join(src, "image_ids.json"))); n = len(ids)
    if n != meta.get("N"):
        P.append(f"image_ids {n} != meta N {meta.get('N')}")
    dids = json.load(open(os.path.join(donor, "image_ids.json")))
    if ids != dids[:n]:
        P.append("source image_ids != donor image_ids[:n] (row order / alignment)")
    tp = np.load(os.path.join(src, "text_part.f16.npy"), mmap_mode="r"); dtp = np.load(os.path.join(donor, "text_part.f16.npy"), mmap_mode="r")
    if tp.dtype != np.float16 or tp.shape != (n, 1 + N_SLOTS, D_TXT):
        P.append(f"text_part {tp.dtype} {tp.shape} != float16 {(n, 1 + N_SLOTS, D_TXT)}")
    elif dtp.shape[0] < n or not np.array_equal(np.asarray(tp), np.asarray(dtp[:n])):
        P.append("source text_part != donor text_part[:n] bit for bit")
    elif np.any(np.asarray(tp[:, 0]) != 0):
        P.append("text_part column 0 is not all zeros")
    has = np.load(os.path.join(src, "has_text.bool.npy")); dhas = np.load(os.path.join(donor, "has_text.bool.npy"))
    if has.shape != (n,) or not np.array_equal(has, dhas[:n]):
        P.append("has_text != donor has_text[:n]")
    cap, prob = read_captions(capf) if os.path.isfile(capf) else ({}, set())
    rule = has_text_rule(ids, cap, prob, fields)
    if has.shape == (n,) and not np.array_equal(rule, has.astype(bool)):
        P.append(f"has_text != the build_v6_cache rule on {int((rule != has.astype(bool)).sum())} rows")
    info.update(n=n, fields=fields, ids=ids, captions=capf, cap=cap, meta=meta, donor=donor, text_part=tp, has_text_true=int(has.sum()))
    return info, P


def token_checks(ids, att, raw_len, L=L_STORE):
    """T0 token part on [S, 64] input_ids / attention_mask and untruncated lengths [S]. Every check is reported separately."""
    ids = np.asarray(ids); att = np.asarray(att); raw_len = np.asarray(raw_len)
    S = ids.shape[0]; ar = np.arange(S)
    eos = att.sum(-1).astype(np.int64) - 1
    has_eos = (ids == EOS_ID).any(-1)
    first_eos = np.where(has_eos, np.argmax(ids == EOS_ID, axis=-1), -1)
    c = {"shape": bool(ids.shape == att.shape and ids.ndim == 2 and ids.shape[1] == MAX_LEN and raw_len.shape == (S,)),
         "bos_first": bool(np.all(ids[:, 0] == BOS_ID)),
         "token_at_eos_is_eos": bool(np.all((eos >= 0) & (eos < ids.shape[1])) and np.all(ids[ar, np.clip(eos, 0, ids.shape[1] - 1)] == EOS_ID)),
         "eos_eq_argmax_ids": bool(np.all(eos == ids.argmax(-1))),
         "eos_eq_first_eos": bool(np.all(has_eos) and np.all(eos == first_eos)),
         "mask_contiguous": bool(np.array_equal(att.astype(bool), np.arange(ids.shape[1])[None, :] <= eos[:, None])),
         "not_truncated": bool(np.all(raw_len <= MAX_LEN)),
         "eos_lt_store": bool(np.all(eos < L))}
    stats = {"sequences": int(S), "eos_max": int(eos.max()) if S else None, "n_eos_ge_store": int((eos >= L).sum()),
             "n_truncated": int((raw_len > MAX_LEN).sum())}
    return c, bool(all(c.values())), eos, stats


def reconstruct_mask(eos, L=L_STORE):
    """The stored mask must equal this (the model / loader refuses any other mask)."""
    return np.arange(L)[None, :] <= np.asarray(eos)[..., None]


# ------------------------------------------------------------------ suffix (P0 / P1 / PC)

def text_suffix(text_model, text_projection, h10, mask2d, eos, mode="causal", return_hidden=False):
    """h10 [S, L, 512] (input of text block 10), mask2d [S, L] (1 = real token), eos [S] -> projected pooled [S, P].
    mode "causal" is the production computation; the others exist only as controls (see the module docstring)."""
    from transformers.masking_utils import create_causal_mask
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "causal":
        am, kw = create_causal_mask(config=text_model.config, inputs_embeds=h10, attention_mask=mask2d, past_key_values=None), {"is_causal": True}
    elif mode == "causal_no_padding":
        am, kw = create_causal_mask(config=text_model.config, inputs_embeds=h10, attention_mask=torch.ones_like(mask2d), past_key_values=None), {"is_causal": True}
    elif mode == "mask_none_is_causal_true":
        am, kw = None, {"is_causal": True}
    else:                                                    # "bidirectional": the negative control
        am, kw = None, {"is_causal": False}
    h = h10
    for li in (PREFIX_LAYER, PREFIX_LAYER + 1):
        h = text_model.encoder.layers[li](h, am, **kw)
    hn = text_model.final_layer_norm(h)
    pooled = hn[torch.arange(hn.shape[0], device=hn.device), eos.to(hn.device).long()]
    out = text_projection(pooled)
    return (out, h) if return_hidden else out


def mask_info(text_model, h10, mask2d):
    from transformers.masking_utils import create_causal_mask
    am = create_causal_mask(config=text_model.config, inputs_embeds=h10, attention_mask=mask2d, past_key_values=None)
    return {"attn_implementation": str(text_model.config._attn_implementation),
            "block_is_causal_attribute": bool(text_model.encoder.layers[PREFIX_LAYER].self_attn.is_causal),
            "call_is_causal": True, "mask_type": type(am).__name__ if am is not None else None,
            "mask_dtype": str(am.dtype) if isinstance(am, torch.Tensor) else None,
            "mask_shape": list(am.shape) if isinstance(am, torch.Tensor) else None,
            "mask_semantics": "create_causal_mask(text_config, h, attention_mask[:, :L], past_key_values=None): causal AND key-padding"}


@torch.no_grad()
def causal_sentinel(text_model, text_projection, h10, mask2d, eos, gen):
    """PC on real prefixes: perturb positions > q = eos - 1 (sequences with eos >= 2); compare the layer-11 outputs at positions <= q."""
    sel = eos >= 2
    if int(sel.sum()) == 0:
        return {"sequences": 0}
    h, m, e = h10[sel], mask2d[sel], eos[sel]
    future = torch.arange(h.shape[1], device=h.device)[None, :] > (e - 1).to(h.device)[:, None]
    noise = torch.randn(h.shape, generator=gen).to(h.device) * h.float().std()
    hp = torch.where(future[..., None], h + noise, h)
    keep = ~future
    r = {"sequences": int(sel.sum())}
    for mode in MODES:
        p0, a = text_suffix(text_model, text_projection, h, m, e, mode=mode, return_hidden=True)
        p1, b = text_suffix(text_model, text_projection, hp, m, e, mode=mode, return_hidden=True)
        r[f"{mode}_prefix_maxabs"] = float((b - a).abs()[keep].max())
    ref = text_suffix(text_model, text_projection, h, m, e, mode="causal")
    r["causal_no_padding_pooled_vs_causal_maxabs"] = float((text_suffix(text_model, text_projection, h, m, e, mode="causal_no_padding") - ref).abs().max())
    return r


@torch.no_grad()
def forward_full(model, ids_t, att_t):
    out = model.text_model(input_ids=ids_t, attention_mask=att_t, output_hidden_states=True)
    return out.hidden_states[PREFIX_LAYER], model.text_projection(out.pooler_output)


def text_suffix_reference(model):
    """Hash of the frozen pieces the model's clip_text_suffix must equal at initialisation (blocks 10-11, final LN, projection)."""
    sd = {}
    for li in (PREFIX_LAYER, PREFIX_LAYER + 1):
        sd.update({f"text_model.encoder.layers.{li}.{k}": v for k, v in model.text_model.encoder.layers[li].state_dict().items()})
    sd.update({f"text_model.final_layer_norm.{k}": v for k, v in model.text_model.final_layer_norm.state_dict().items()})
    sd.update({f"text_projection.{k}": v for k, v in model.text_projection.state_dict().items()})
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().float().cpu().contiguous().numpy().tobytes())
    blocks = sum(v.numel() for k, v in sd.items() if ".encoder.layers." in k)
    return {"sha256_fp32": h.hexdigest(), "tensors": len(sd), "block_params": int(blocks), "all_params": int(sum(v.numel() for v in sd.values()))}


# ------------------------------------------------------------------ tokenizer identity

def snapshot_dir_from_provenance(hf):
    """The revision snapshot directory that hf_provenance names, from METADATA only (no weight file is read): the same derivation as
    load_pinned_clip (weight blob -> repo -> snapshots/<revision>). load_pinned_clip later verifies the weight / config / revision and
    must return this same directory."""
    need = ("checkpoint", "model_revision", "model_weight_file")
    if not isinstance(hf, dict) or any(k not in hf or hf[k] in (None, "") for k in need):
        raise RuntimeError(f"hf_provenance incomplete: needs {need}")
    rev = str(hf["model_revision"])
    if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
        raise RuntimeError(f"model_revision is not an immutable 40-hex revision: {rev!r}")
    wfile = os.path.realpath(str(hf["model_weight_file"])); blobs = os.path.dirname(wfile); repo = os.path.dirname(blobs)
    if os.path.basename(blobs) != "blobs" or os.path.basename(repo) != "models--" + str(hf["checkpoint"]).replace("/", "--"):
        raise RuntimeError(f"model_weight_file is not a blob of {hf['checkpoint']}: {wfile}")
    snap = os.path.join(repo, "snapshots", rev)
    if not os.path.isdir(snap):
        raise RuntimeError(f"revision snapshot directory missing: {snap}")
    return snap


def load_pinned_tokenizer(snap, hf):
    """The tokenizer ONLY from the revision snapshot, after every tokenizer file resolves to a donor-recorded blob with its hash."""
    from transformers import AutoTokenizer
    rec = hf.get("tokenizer_files_sha256")
    if not isinstance(rec, dict) or not rec:
        raise RuntimeError("hf_provenance tokenizer_files_sha256 missing")
    resolved = {}
    for f in TOKENIZER_FILES:
        p = os.path.join(snap, f)
        if not os.path.exists(p):
            raise RuntimeError(f"tokenizer file {f} missing in {snap}")
        rp = os.path.realpath(p)
        if rp not in rec:
            raise RuntimeError(f"tokenizer file {f} resolves to {rp}, which is not a donor-recorded tokenizer blob")
        if sha256_file(rp) != rec[rp]:
            raise RuntimeError(f"tokenizer blob {rp} hash differs from the donor record")
        resolved[f] = rp
    if set(resolved.values()) != set(rec):
        raise RuntimeError("the donor-recorded tokenizer blobs and the snapshot tokenizer files differ")
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    if tok.bos_token_id != BOS_ID or tok.eos_token_id != EOS_ID:
        raise RuntimeError(f"tokenizer BOS / EOS ids {tok.bos_token_id} / {tok.eos_token_id} != {BOS_ID} / {EOS_ID}")
    return tok, {"snapshot_dir": snap, "files": resolved, "class": type(tok).__name__, "pad_token_id": tok.pad_token_id,
                 "loaded_with": "AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)"}


def tokenize(tok, texts):
    enc = tok(texts, padding="max_length", truncation=True, max_length=MAX_LEN, return_attention_mask=True)
    raw = np.asarray([len(x) for x in tok(texts, truncation=False)["input_ids"]], np.int64)
    return np.asarray(enc["input_ids"], np.int64), np.asarray(enc["attention_mask"], np.int64), raw


# ------------------------------------------------------------------ gate (pure)

def new_stats():
    return {"t0_pass": False, "p0a_max": None, "p0b_max": None, "p0_gtf_max": None, "p1_min": math.inf, "p1_sum": 0.0, "p1_n": 0, "p1_maxabs": 0.0,
            "p1_vs_fp32_min": math.inf, "nonfinite": [], "rows_done": 0, "order_ok": True, "sentinel": None}


def note_finite(st, batch, name, t):
    if not bool(torch.isfinite(t).all()):
        st["nonfinite"].append(f"batch {batch}: {name}")
        return False
    return True


def update_max(st, key, batch, name, d):
    """Running max of |d| over FINITE values only (a non-finite d fails P2 and is never absorbed)."""
    if note_finite(st, batch, name, d):
        v = float(d.abs().max())
        st[key] = v if st[key] is None else max(st[key], v)


def update_p1(st, batch, cos, maxabs, cos_fp32):
    ok = note_finite(st, batch, "P1 cos", cos) & note_finite(st, batch, "P1 |d|", maxabs) & note_finite(st, batch, "P1 cos vs fp32", cos_fp32)
    if ok:
        st["p1_min"] = min(st["p1_min"], float(cos.min())); st["p1_sum"] += float(cos.sum()); st["p1_n"] += int(cos.numel())
        st["p1_maxabs"] = max(st["p1_maxabs"], float(maxabs.max())); st["p1_vs_fp32_min"] = min(st["p1_vs_fp32_min"], float(cos_fp32.min()))


def is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def note_sentinel(st, s):
    """G2: keep the sentinel and record every non-finite (or missing / non-numeric) reading as a P2 failure."""
    st["sentinel"] = s
    for k in ("causal_prefix_maxabs", "bidirectional_prefix_maxabs"):
        if not is_finite_number(s.get(k)):
            st["nonfinite"].append(f"sentinel {k}: {s.get(k)!r}")
    for k, v in s.items():
        if k not in ("sequences", "causal_prefix_maxabs", "bidirectional_prefix_maxabs") and not is_finite_number(v):
            st["nonfinite"].append(f"sentinel {k}: {v!r}")


def gate(st, n_expected):
    """Decision on the UNROUNDED values."""
    t0 = bool(st["t0_pass"])
    p0 = (st["p0a_max"] is not None and st["p0a_max"] < P0_MAXABS and st["p0b_max"] is not None and st["p0b_max"] < P0_MAXABS
          and st["p0_gtf_max"] is not None and st["p0_gtf_max"] < P0_MAXABS)
    p1 = st["p1_n"] == n_expected * N_SLOTS and st["p1_min"] >= COS_MIN
    p2 = not st["nonfinite"]
    p3 = st["rows_done"] == n_expected and bool(st["order_ok"])
    s = st["sentinel"] or {}
    c_, b_ = s.get("causal_prefix_maxabs"), s.get("bidirectional_prefix_maxabs")
    pc = (isinstance(s.get("sequences"), int) and s.get("sequences") > 0 and is_finite_number(c_) and is_finite_number(b_)
          and c_ < SENT_SAME and b_ > SENT_DIFF)
    v = {"T0_pass": t0, "P0_pass": bool(p0), "P1_pass": bool(p1), "P2_pass": bool(p2), "P3_pass": bool(p3), "PC_pass": bool(pc)}
    v["pass"] = bool(all(v.values()))
    return v


def report_stats(st):
    """Rounded copy for display only (the gate never reads it)."""
    r = lambda x: None if x is None or not math.isfinite(x) else round(x, 7)
    return {"P0a_maxabs": st["p0a_max"], "P0b_maxabs": st["p0b_max"], "P0c_get_text_features_maxabs": st["p0_gtf_max"], "P1_min_cos": r(st["p1_min"]), "P1_min_cos_unrounded_repr": repr(st["p1_min"]),
            "P1_mean_cos": r(st["p1_sum"] / st["p1_n"]) if st["p1_n"] else None, "P1_n": st["p1_n"], "P1_maxabs": st["p1_maxabs"],
            "P1_min_cos_vs_fp32_reference": r(st["p1_vs_fp32_min"]), "P2_nonfinite": st["nonfinite"][:50], "rows_done": st["rows_done"],
            "order_ok": st["order_ok"], "PC_sentinel": st["sentinel"]}


# ------------------------------------------------------------------ output directory (full mode)

def prepare_out_dir(out_dir, src, need_bytes, margin=22e9):
    if not out_dir:
        raise SystemExit("refusing: --out_dir is required")
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise SystemExit(f"refusing: --out_dir is not empty: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    if os.stat(out_dir).st_dev != os.stat(src).st_dev:
        raise SystemExit("refusing: --out_dir is on another filesystem than the source cache (hard links impossible)")
    if shutil.disk_usage(out_dir).free < need_bytes + margin:
        raise SystemExit(f"not enough free disk: need {need_bytes / 1e9:.2f} GB + {margin / 1e9:.0f} GB margin")


def source_files(src):
    """Every regular file of the source cache except meta.json; anything unexpected (a directory, a partial or failure file) refuses."""
    out = []
    for f in sorted(os.listdir(src)):
        p = os.path.join(src, f)
        if f == "meta.json":
            continue
        if not os.path.isfile(p) or os.path.islink(p) or f.endswith(".partial") or f == "FAILED_REPORT.json" or f in ARRAYS:
            raise RuntimeError(f"unexpected entry in the source cache: {f}")
        out.append(f)
    return out


def open_partials(out_dir, n):
    return {f: np.lib.format.open_memmap(os.path.join(out_dir, f + ".partial"), mode="w+", dtype=dt, shape=(n,) + shp) for f, (dt, shp) in ARRAYS.items()}


def finalize_or_fail(out_dir, verdict, report, finish):
    """Rename the .partial arrays and write meta.json ONLY if every check passed; else keep them + FAILED_REPORT.json, no meta.json."""
    if not verdict["pass"]:
        json.dump(dict(report, verdict=verdict, status="FAILED"), open(os.path.join(out_dir, "FAILED_REPORT.json"), "w"), indent=1)
        return False
    for f in ARRAYS:
        os.replace(os.path.join(out_dir, f + ".partial"), os.path.join(out_dir, f))
    finish()
    return True


def finish_full(out_dir, src, src_meta, report, builder_sha):
    linked = []
    for f in source_files(src):
        os.link(os.path.join(src, f), os.path.join(out_dir, f)); linked.append(f)
    meta = dict(src_meta)
    meta.update({"text_input": "clip_text_prefix_l10",
                 "text_prefix": {"files": {f: {"dtype": np.dtype(dt).name, "shape_per_row": list(shp)} for f, (dt, shp) in ARRAYS.items()},
                                 "definition": f"first {L_STORE} positions of HF CLIPTextModel hidden_states[{PREFIX_LAYER}] (input of text block "
                                               f"{PREFIX_LAYER}) computed on the original {MAX_LEN}-token input; slots = SLOT_MAP 1..4",
                                 "storage_length": L_STORE, "tokenizer_contract": dict(EXPECT_TEXT_ENCODER, truncation=True),
                                 "mask": "text_prefix_mask = attention_mask[:, :16] = arange(16) <= eos (contiguous; anything else is refused)",
                                 "suffix": "layers 10-11 with create_causal_mask(text_config, h, mask, past_key_values=None) and is_causal=True "
                                           "-> final_layer_norm -> row at eos -> text_projection",
                                 "consumer": "model_siglip2 --clip_text_suffix (not yet implemented)"},
                 "text_prefix_source_cache": src, "text_prefix_source_meta_sha256": sha256_file(os.path.join(src, "meta.json")),
                 "text_prefix_hard_links_from_source": linked, "text_built_by": os.path.abspath(__file__), "text_built_by_sha256": builder_sha,
                 "text_positive_controls": report, "text_positive_controls_pass": True})
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)


# ------------------------------------------------------------------ main (real weights; not run by the tests)

def _visual_builder():
    spec = importlib.util.spec_from_file_location("bb_visual_builder", VISUAL_BUILDER); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SOURCE))
    ap.add_argument("--pc_rows", type=int, default=0); ap.add_argument("--report_dir", default=None)
    ap.add_argument("--full", action="store_true"); ap.add_argument("--out_dir", default=None)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(); t0 = time.time()
    if a.full == (a.pc_rows > 0):
        raise SystemExit("choose exactly one of --pc_rows K or --full")
    if not a.full and not a.report_dir:
        raise SystemExit("--pc_rows needs --report_dir")
    os.environ["HF_HUB_OFFLINE"] = "1"
    builder_sha = sha256_file(os.path.abspath(__file__)); src = SOURCE[a.dataset]
    st = new_stats(); rep = {"dataset": a.dataset, "source": src, "builder_sha256": builder_sha,
                             "visual_builder": VISUAL_BUILDER, "visual_builder_sha256": sha256_file(VISUAL_BUILDER),
                             "thresholds": {"cos_min": COS_MIN, "p0_maxabs": P0_MAXABS, "sentinel_same": SENT_SAME, "sentinel_diff": SENT_DIFF},
                             "storage_length": L_STORE, "tokenizer_max_length": MAX_LEN}
    info, problems = check_source(src)
    rep["T0_source_problems"] = problems
    n = info.get("n", 0)
    rows = np.arange(n, dtype=np.int64) if a.full else np.unique(np.linspace(0, n - 1, a.pc_rows).astype(np.int64))
    rep["rows"] = int(len(rows)); rep["rows_rule"] = "all rows 0..n-1" if a.full else f"np.unique(np.linspace(0, {n - 1}, {a.pc_rows}).astype(int64))"
    out_dir = None
    if a.full:
        out_dir = a.out_dir
        need = sum(n * int(np.prod(shp)) * np.dtype(dt).itemsize for dt, shp in ARRAYS.values())
        prepare_out_dir(out_dir, src, need)
        if not problems:
            source_files(src)                                          # refuses an unexpected source entry before any work
    def stop(msg):
        st["t0_pass"] = False; rep["T0_source_problems"] = problems; rep["verdict"] = gate(st, len(rows))
        if a.full:
            json.dump(dict(rep, status="FAILED"), open(os.path.join(out_dir, "FAILED_REPORT.json"), "w"), indent=1, default=str)
        else:
            os.makedirs(a.report_dir, exist_ok=True)
            json.dump(rep, open(os.path.join(a.report_dir, f"pc_text_{a.dataset}.json"), "w"), indent=1, default=str)
        print(json.dumps(rep, indent=1, default=str), flush=True)
        raise SystemExit(msg)

    # T0 completes BEFORE any CLIP weight is read (audit 11:0x): the snapshot path comes from metadata only, then the tokenizer identity
    # and the token checks; load_pinned_clip (weight / config / revision verification and loading) runs only after T0 passed.
    if problems:
        stop("T0 FAILED (source): no weight loaded, nothing kept")
    hf = info["meta"]["hf_provenance"]; snap = snapshot_dir_from_provenance(hf)
    tok, tident = load_pinned_tokenizer(snap, hf); rep["tokenizer_identity"] = tident
    texts = caption_strings(info["ids"], info["cap"], info["fields"])
    ids_all, att_all, raw_all = tokenize(tok, texts)
    c, ok_tok, eos_all, tstats = token_checks(ids_all, att_all, raw_all)
    rep["T0_tokens"] = {"checks": c, "pass": ok_tok, **tstats}
    if not ok_tok:
        stop("T0 FAILED (tokens): no weight loaded, nothing kept")
    VB = _visual_builder()
    bb, ident = VB.load_pinned_clip(info["meta"], "cpu"); rep["model_identity"] = ident
    vis_ident = (info["meta"].get("positive_controls") or {}).get("model_identity") or {}
    if ident.get("snapshot_dir") != snap:
        problems.append(f"load_pinned_clip snapshot {ident.get('snapshot_dir')} != the metadata snapshot {snap} used for the tokenizer")
    if vis_ident.get("revision") != ident["revision"] or vis_ident.get("weight_sha256") != ident["weight_sha256"]:
        problems.append("CLIP identity differs from the visual prefix build's model_identity")
    if problems:
        stop("T0 FAILED (identity): weights read for verification only, no forward, nothing kept")
    st["t0_pass"] = True; rep["T0_source_problems"] = problems
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = bb.model.to(dev).eval()
    rep["text_eos_token_id_config"] = int(model.text_model.eos_token_id); rep["text_suffix_reference"] = text_suffix_reference(model)
    ids3 = ids_all.reshape(n, N_SLOTS, MAX_LEN); att3 = att_all.reshape(n, N_SLOTS, MAX_LEN); eos3 = eos_all.reshape(n, N_SLOTS)
    tp = info["text_part"]; out = open_partials(out_dir, n) if a.full else None
    gen = torch.Generator().manual_seed(20261125)
    for bi, s in enumerate(range(0, len(rows), a.batch)):
        rr = rows[s:s + a.batch]; Bn = len(rr)
        ids_t = torch.from_numpy(ids3[rr].reshape(-1, MAX_LEN)).to(dev); att_t = torch.from_numpy(att3[rr].reshape(-1, MAX_LEN)).to(dev)
        eos_t = torch.from_numpy(eos3[rr].reshape(-1)).to(dev)
        with torch.no_grad():
            h10, ref = forward_full(model, ids_t, att_t)
            note_finite(st, bi, "h10 full", h10); note_finite(st, bi, "reference pooled", ref)
            if bi == 0:
                g = model.get_text_features(input_ids=ids_t, attention_mask=att_t)
                g = g if isinstance(g, torch.Tensor) else g.pooler_output
                gdiff = g - ref                                         # G1: the independent reference enters the P0 gate
                if note_finite(st, bi, "get_text_features", g) and note_finite(st, bi, "get_text_features - reference", gdiff):
                    st["p0_gtf_max"] = float(gdiff.abs().max())
                rep["get_text_features_vs_reference_maxabs"] = st["p0_gtf_max"]; rep["mask_info"] = mask_info(model.text_model, h10[:, :L_STORE], att_t[:, :L_STORE])
            full = text_suffix(model.text_model, model.text_projection, h10, att_t, eos_t)
            update_max(st, "p0a_max", bi, "P0a", full - ref)
            cut = text_suffix(model.text_model, model.text_projection, h10[:, :L_STORE].contiguous(), att_t[:, :L_STORE].contiguous(), eos_t)
            update_max(st, "p0b_max", bi, "P0b", cut - full)
            h16 = h10[:, :L_STORE].half(); note_finite(st, bi, "stored prefix fp16", h16)
            rec = text_suffix(model.text_model, model.text_projection, h16.float(), att_t[:, :L_STORE].contiguous(), eos_t)
            stored = torch.from_numpy(np.asarray(tp[rr, 1:], np.float32).reshape(-1, D_TXT)).to(dev); note_finite(st, bi, "stored text_part", stored)
            update_p1(st, bi, F.cosine_similarity(rec, stored, dim=-1), (rec - stored).abs().max(-1).values, F.cosine_similarity(rec, ref, dim=-1))
            if bi == 0:
                note_sentinel(st, causal_sentinel(model.text_model, model.text_projection, h16.float(), att_t[:, :L_STORE].contiguous(), eos_t, gen))
        if out is not None:
            pos = np.searchsorted(rows, rr); st["order_ok"] &= bool(np.array_equal(rows[pos], rr))
            out["text_prefix_l10.f16.npy"][pos] = h16.reshape(Bn, N_SLOTS, L_STORE, h16.shape[-1]).cpu().numpy()
            out["text_prefix_mask.bool.npy"][pos] = att3[rr][:, :, :L_STORE].astype(bool)
            out["text_prefix_eos.i16.npy"][pos] = eos3[rr].astype(np.int16)
            out["text_prefix_ids.i32.npy"][pos] = ids3[rr][:, :, :L_STORE].astype(np.int32)
        st["rows_done"] += Bn
        if bi % 20 == 0:
            print(f"  batch {bi}  rows {st['rows_done']}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    verdict = gate(st, len(rows)); rep.update(report_stats(st)); rep["verdict"] = verdict; rep["seconds"] = round(time.time() - t0, 1)
    rep["device"] = dev; rep["torch_version"] = torch.__version__
    if a.full:
        for m in out.values():
            m.flush()
        del out
        done = finalize_or_fail(out_dir, verdict, rep, lambda: finish_full(out_dir, src, info["meta"], rep, builder_sha))
        print(json.dumps(rep, indent=1, default=str), flush=True)
        if not done:
            raise SystemExit("text prefix checks FAILED: .partial arrays and FAILED_REPORT.json kept; no meta.json written")
    else:
        os.makedirs(a.report_dir, exist_ok=True)
        json.dump(rep, open(os.path.join(a.report_dir, f"pc_text_{a.dataset}.json"), "w"), indent=1, default=str)
        print(json.dumps(rep, indent=1, default=str), flush=True)
        if not verdict["pass"]:
            raise SystemExit("text prefix checks FAILED")


if __name__ == "__main__":
    main()
