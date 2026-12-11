"""(2026-11-25, stage BB D-b) Shared synthetic fixtures for the text-prefix builder tests: the builder module (BUILDER_PATH, so the
mutation battery can run the same tests on mutated copies), a fake donor + source cache tree, synthetic token arrays and a tiny random
CLIP (CPU, no real weights, no real data)."""
import hashlib, importlib.util, json, os

import numpy as np
import torch

REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build_text_prefix.py")
PATH = os.environ.get("BUILDER_PATH", REAL)
FIELDS = ["C_primary_object", "C_condition", "C_action", "C_scene_type"]


def builder():
    spec = importlib.util.spec_from_file_location("btp_under_test", PATH); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def captions(n):
    return [{"image_id": f"images/im{i:03d}.jpg", "codebook_texts": {f: f"{f.split('_')[1]} word{i}" for f in FIELDS}} for i in range(n)]


def fake_tree(tmp_path, n_donor=6, n=4):
    """donor (n_donor rows) + source (first n rows), laid out like a pfx10 cache and its donor. Returns (src, donor) paths."""
    donor = tmp_path / "donor"; src = tmp_path / "src"; donor.mkdir(); src.mkdir()
    caps = captions(n_donor); ids = [c["image_id"] for c in caps]
    capf = donor / "captions_axes_v6r1.jsonl"; capf.write_text("".join(json.dumps(c) + "\n" for c in caps))
    rng = np.random.default_rng(0); tp = rng.standard_normal((n_donor, 5, 512)).astype(np.float16); tp[:, 0] = 0
    np.save(donor / "text_part.f16.npy", tp); np.save(donor / "has_text.bool.npy", np.ones(n_donor, bool))
    json.dump(ids, open(donor / "image_ids.json", "w")); json.dump({"donor": True}, open(donor / "meta.json", "w"))
    os.link(capf, src / capf.name)
    np.save(src / "text_part.f16.npy", tp[:n]); np.save(src / "has_text.bool.npy", np.ones(n, bool))
    json.dump(ids[:n], open(src / "image_ids.json", "w"))
    slots = ["PLACEHOLDER_ZEROS"] + FIELDS
    json.dump({"slots": slots}, open(src / "SLOT_MAP.json", "w"))
    np.save(src / "visual_prefix_l10.f16.npy", np.zeros((n, 3, 4), np.float16))
    meta = {"visual_input": "clip_prefix_l10", "positive_controls_pass": True, "N": n, "text_max_length": 64,
            "text_encoder": {"backbone": "openai/clip-vit-base-patch16", "tokenizer": "openai/clip-vit-base-patch16", "max_length": 64,
                             "padding": "max_length", "features": "get_text_features"},
            "text_part_slot_map": slots, "captions_file": str(capf), "captions_sha256": sha(capf),
            "donor_cache": str(donor), "donor_meta_sha256": sha(donor / "meta.json")}
    json.dump(meta, open(src / "meta.json", "w"))
    return str(src), str(donor)


def set_meta(src, **kv):
    p = os.path.join(src, "meta.json"); m = json.load(open(p)); m.update(kv); json.dump(m, open(p, "w"))


def tokens(lengths, L=64, bos=49406, eos=49407):
    """Synthetic CLIP-like token rows: BOS, k content tokens, EOS, then EOS padding (CLIP pads with <|endoftext|>)."""
    S = len(lengths); ids = np.full((S, L), eos, np.int64); att = np.zeros((S, L), np.int64)
    rng = np.random.default_rng(1)
    for s, k in enumerate(lengths):
        ids[s, 0] = bos; ids[s, 1:1 + k] = rng.integers(1000, 40000, k); ids[s, 1 + k] = eos; att[s, :2 + k] = 1
    return ids, att, np.asarray([k + 2 for k in lengths], np.int64)


def tiny_clip(impl=None, seed=0):
    from transformers import CLIPConfig, CLIPModel
    cfg = CLIPConfig(text_config=dict(vocab_size=49408, hidden_size=32, intermediate_size=64, num_hidden_layers=12, num_attention_heads=4,
                                      max_position_embeddings=77, eos_token_id=2, bos_token_id=0, pad_token_id=1, hidden_act="quick_gelu"),
                     vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, image_size=32, patch_size=16),
                     projection_dim=16)
    if impl:
        cfg._attn_implementation = impl
    torch.manual_seed(seed)
    return CLIPModel(cfg).eval()
