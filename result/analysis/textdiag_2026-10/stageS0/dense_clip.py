"""Frozen CLIP ViT-B/16 patch features in the joint space (Stage S0, plan v2.1).

One forward gives three 512-d patch features per image (see PREREGISTRATION.md):
  current : visual_projection(post_layernorm(last_hidden_state[:, 1:]))   (what the cache stores, projected)
  clear   : last layer replaced by out_proj(softmax(q q^T * scale) v)(ln_1(h_{L-1})), no residual, no FFN
            (ClearCLIP, ECCV 2024 style), then post_layernorm + visual_projection
  value   : out_proj(v(ln_1(h_{L-1}))), no residual, no FFN (MaskCLIP-style value path), same heads
plus the raw 768-d `clear` tokens (for a later dense cache) and the global image feature.
Images use exactly the cache transform (`extract_clip_features._default_transform`).
"""
from __future__ import annotations

import os, sys
from typing import Dict

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from extract_clip_features import _default_transform          # noqa: E402  (the cache's transform)
from models.pretrained_backbone_clip import CLIPBackbone, DEFAULT_CLIP_BACKBONE  # noqa: E402
from models.pretrained_backbone import coerce_pooled_to_tensor  # noqa: E402  (transformers 5 returns ModelOutput)

DATASET_ROOTS = {
    "flickr25k": "/home/yschoi/GroundedDNA/dataset/Flickr25k",
    "nuswide": "/home/yschoi/GroundedDNA/dataset/NUSWIDE",
    "mscoco": "/home/yschoi/GroundedDNA/dataset/MSCOCO",
}
CACHES = {
    "flickr25k": "/data/yschoi/groundeddna_cache_v6prov/flickr25k_clip_tokens",
    "nuswide": "/data/yschoi/groundeddna_cache_v6prov/nuswide_clip_tokens",
    "mscoco": "/data/yschoi/groundeddna_cache_v6prov/mscoco_clip_tokens",
}


def load_backbone(device) -> CLIPBackbone:
    bb = CLIPBackbone(DEFAULT_CLIP_BACKBONE).to(device).eval()
    for p in bb.parameters():
        p.requires_grad_(False)
    return bb


def transform():
    return _default_transform(224)


@torch.no_grad()
def patch_features(bb: CLIPBackbone, pix: torch.Tensor) -> Dict[str, torch.Tensor]:
    vm = bb.model.vision_model
    out = vm(pixel_values=pix, output_hidden_states=True)
    h_last = out.last_hidden_state                       # [B, 197, 768]
    h_prev = out.hidden_states[-2]                       # input to the last encoder layer
    layer = vm.encoder.layers[-1]
    attn = layer.self_attn
    x = layer.layer_norm1(h_prev)
    B, T, C = x.shape
    H = int(attn.num_heads); d = int(attn.head_dim)
    q = attn.q_proj(x).view(B, T, H, d).transpose(1, 2)  # [B, H, T, d]
    v = attn.v_proj(x).view(B, T, H, d).transpose(1, 2)
    A = torch.softmax((q @ q.transpose(-1, -2)) * float(attn.scale), dim=-1)
    clear768 = attn.out_proj((A @ v).transpose(1, 2).reshape(B, T, C))
    value768 = attn.out_proj(v.transpose(1, 2).reshape(B, T, C))
    post, proj = vm.post_layernorm, bb.model.visual_projection
    head = lambda z: proj(post(z))
    return {
        "h_last_patch": h_last[:, 1:],                    # [B,196,768]  == cached visual_tokens
        "current": head(h_last[:, 1:]),                    # [B,196,512]
        "clear": head(clear768[:, 1:]),
        "value": head(value768[:, 1:]),
        "clear768": clear768[:, 1:],
        "global": head(h_last[:, 0]),                      # [B,512]      == cached visual_global
    }


@torch.no_grad()
def text_features(bb: CLIPBackbone, texts, device) -> torch.Tensor:
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(DEFAULT_CLIP_BACKBONE)
    enc = tok(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
    t = coerce_pooled_to_tensor(bb.model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]))
    return F.normalize(t.float(), dim=-1)
