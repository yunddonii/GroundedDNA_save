"""(2026-11-25, stage BB; supervision audit_prefix_SR_WD_BB_followup B1) Model identity of the CLIP vision suffix (blocks 10-11).

The suffix arms read a layer-10 prefix cache whose builder recorded the exact CLIP snapshot it loaded (meta.json:
positive_controls.model_identity) next to the donor's hf_provenance. This module binds the suffix's INITIAL weights (and any
pretrained comparison) to that identity, without the Phase-3 seal arguments:
  suffix_identity_from_cache(cache_dir) -> verified identity (reuses models.pretrained_backbone_clip.verify_local_clip_snapshot:
      the snapshot directory must name the revision of the cached identity, and the weight, config and the five tokenizer files must
      hash to the recorded values; the weight hash must also equal the donor's hf_provenance; any gap raises)
  load_vision_blocks(identity, (10, 11)) -> {block: state dict}, read from the verified snapshot's pytorch_model.bin.
Only the --clip_vision_suffix path calls this; the default path is untouched."""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable

import torch

TOKENIZER_NAMES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json")


def suffix_identity_from_cache(cache_dir: str) -> dict:
    from models.pretrained_backbone_clip import verify_local_clip_snapshot
    if not cache_dir or not os.path.isdir(cache_dir):
        raise RuntimeError(f"[clip-suffix] the prefix cache directory is missing: {cache_dir!r}")
    meta_p = os.path.join(cache_dir, "meta.json")
    if not os.path.isfile(meta_p):
        raise RuntimeError(f"[clip-suffix] no meta.json in {cache_dir}")
    meta = json.load(open(meta_p))
    if meta.get("visual_input") != "clip_prefix_l10" or meta.get("positive_controls_pass") is not True:
        raise RuntimeError("[clip-suffix] the cache is not a finished clip_prefix_l10 cache (visual_input / positive_controls_pass)")
    hf = meta.get("hf_provenance") or {}
    mi = ((meta.get("positive_controls") or {}).get("model_identity")) or {}
    need_hf = ("checkpoint", "model_revision", "model_weight_sha256", "tokenizer_files_sha256")
    need_mi = ("snapshot_dir", "revision", "weight_sha256", "config_sha256_recorded_not_in_donor")
    if any(k not in hf or hf[k] in (None, "", {}) for k in need_hf) or any(k not in mi or mi[k] in (None, "") for k in need_mi):
        raise RuntimeError(f"[clip-suffix] identity fields missing in {meta_p}: needs hf_provenance {need_hf} and model_identity {need_mi}")
    if mi["revision"] != hf["model_revision"] or mi["weight_sha256"] != hf["model_weight_sha256"]:
        raise RuntimeError("[clip-suffix] the builder's loaded identity differs from the donor provenance (revision / weight)")
    snap = os.path.realpath(str(mi["snapshot_dir"]))
    blob_sha = {os.path.realpath(p): s for p, s in dict(hf["tokenizer_files_sha256"]).items()}
    tok = {}
    for name in TOKENIZER_NAMES:
        p = os.path.realpath(os.path.join(snap, name))
        if p not in blob_sha:
            raise RuntimeError(f"[clip-suffix] snapshot {name} does not resolve to a donor-recorded tokenizer blob")
        tok[name] = blob_sha[p]
    ident = verify_local_clip_snapshot(snap, checkpoint=str(hf["checkpoint"]), revision=str(mi["revision"]), weight_file="pytorch_model.bin",
                                       weight_sha256=str(mi["weight_sha256"]), config_sha256=str(mi["config_sha256_recorded_not_in_donor"]),
                                       tokenizer_files_sha256=tok)
    ident["prefix_cache"] = os.path.realpath(cache_dir)
    return ident


def verified_vision_config(identity: dict):
    """(supervision B3) the vision config of the verified snapshot (config.json hash checked by suffix_identity_from_cache)."""
    from transformers import CLIPConfig
    return CLIPConfig.from_pretrained(identity["snapshot_dir"], local_files_only=True).vision_config


def layer_signature(layer) -> dict:
    """Behaviour-relevant attributes of one CLIP encoder layer beyond its weights (heads, scale, dropout, causal flag, attention
    implementation, LayerNorm eps / shape, activation, linear sizes)."""
    a, m = layer.self_attn, layer.mlp
    return {"embed_dim": int(a.embed_dim), "num_heads": int(a.num_heads), "head_dim": int(a.head_dim), "scale": float(a.scale),
            "attention_dropout": float(a.dropout), "is_causal": bool(a.is_causal),
            "attn_implementation": str(getattr(a.config, "_attn_implementation", None)),
            "ln1_eps": float(layer.layer_norm1.eps), "ln2_eps": float(layer.layer_norm2.eps),
            "ln1_shape": tuple(layer.layer_norm1.normalized_shape), "ln2_shape": tuple(layer.layer_norm2.normalized_shape),
            "activation": type(m.activation_fn).__name__, "hidden_act": str(getattr(m.config, "hidden_act", None)),
            "fc1": (int(m.fc1.in_features), int(m.fc1.out_features)), "fc2": (int(m.fc2.in_features), int(m.fc2.out_features))}


def load_vision_blocks(identity: dict, blocks: Iterable[int] = (10, 11)) -> Dict[int, Dict[str, torch.Tensor]]:
    path = os.path.join(identity["snapshot_dir"], identity["weight_file"])
    sd = torch.load(path, map_location="cpu", weights_only=True)
    out = {}
    for b in blocks:
        pre = f"vision_model.encoder.layers.{int(b)}."
        part = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        if not part:
            raise RuntimeError(f"[clip-suffix] no {pre}* tensors in {path}")
        out[int(b)] = part
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# (2026-11-25, stage BB D-b; DB_TEXT_CONSUMERS v3.1 sections 3 and 5) identity of the CLIP TEXT suffix (blocks 10-11) and of the
# frozen text head (final_layer_norm, text_projection). The text prefix cache (<pfx10>t) carries the visual meta (so the
# verified snapshot identity above applies) plus a text section written by stageBB/text_prefix/build_text_prefix.py.

def text_suffix_identity_from_cache(cache_dir: str) -> dict:
    ident = suffix_identity_from_cache(cache_dir)
    meta = json.load(open(os.path.join(cache_dir, "meta.json")))
    if meta.get("text_input") != "clip_text_prefix_l10" or meta.get("text_positive_controls_pass") is not True:
        raise RuntimeError("[clip-text-suffix] the cache is not a finished clip_text_prefix_l10 cache (text_input / text_positive_controls_pass)")
    tpc = meta.get("text_positive_controls") or {}
    tmi = tpc.get("model_identity") or {}
    if tmi.get("revision") != ident["revision"] or tmi.get("weight_sha256") != ident["weight_sha256"]:
        raise RuntimeError("[clip-text-suffix] the text prefix build's model identity differs from the verified snapshot (revision / weight)")
    ref = (tpc.get("text_suffix_reference") or {}).get("sha256_fp32")
    if not isinstance(ref, str) or len(ref) != 64:
        raise RuntimeError("[clip-text-suffix] text_positive_controls.text_suffix_reference.sha256_fp32 missing")
    L = (meta.get("text_prefix") or {}).get("storage_length")
    if not isinstance(L, int) or isinstance(L, bool) or L < 2:
        raise RuntimeError(f"[clip-text-suffix] text_prefix.storage_length missing or invalid: {L!r}")
    return dict(ident, text_suffix_reference_sha256=ref, text_storage_length=L,
                text_eos_token_id_config=tpc.get("text_eos_token_id_config"))


def verified_text_config(identity: dict):
    from transformers import CLIPConfig
    return CLIPConfig.from_pretrained(identity["snapshot_dir"], local_files_only=True).text_config


def _snapshot_state(identity: dict) -> Dict[str, torch.Tensor]:
    return torch.load(os.path.join(identity["snapshot_dir"], identity["weight_file"]), map_location="cpu", weights_only=True)


def load_text_blocks(identity: dict, blocks: Iterable[int] = (10, 11)) -> Dict[int, Dict[str, torch.Tensor]]:
    sd = _snapshot_state(identity); out = {}
    for b in blocks:
        pre = f"text_model.encoder.layers.{int(b)}."
        part = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        if not part:
            raise RuntimeError(f"[clip-text-suffix] no {pre}* tensors in the verified snapshot")
        out[int(b)] = part
    return out


def load_text_head(identity: dict) -> Dict[str, Dict[str, torch.Tensor]]:
    sd = _snapshot_state(identity)
    ln = {k[len("text_model.final_layer_norm."):]: v for k, v in sd.items() if k.startswith("text_model.final_layer_norm.")}
    pj = {k[len("text_projection."):]: v for k, v in sd.items() if k.startswith("text_projection.")}
    if not ln or not pj:
        raise RuntimeError("[clip-text-suffix] the verified snapshot lacks text_model.final_layer_norm.* or text_projection.*")
    return {"final_layer_norm": ln, "text_projection": pj}


def text_reference_sha(blocks: Dict[int, Dict[str, torch.Tensor]], final_ln: Dict[str, torch.Tensor], proj: Dict[str, torch.Tensor]) -> str:
    """The same hash as build_text_prefix.text_suffix_reference: sorted keys text_model.encoder.layers.<b>.<k>,
    text_model.final_layer_norm.<k>, text_projection.<k>; each key then its fp32 bytes."""
    import hashlib
    sd = {}
    for b, part in blocks.items():
        sd.update({f"text_model.encoder.layers.{int(b)}.{k}": v for k, v in part.items()})
    sd.update({f"text_model.final_layer_norm.{k}": v for k, v in final_ln.items()})
    sd.update({f"text_projection.{k}": v for k, v in proj.items()})
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
