"""axes_v6 caption caches (stageV6/PREREGISTRATION.md; plan section 0.9 step 4). No training. Copied from stageS2/build_s2cap_cache.py.

Differences from the S2 builder: there is no global caption — text_part column 0 is a placeholder of ZEROS (the recipe consumes no slot-0
text: every text term skips the global slot, route_global_text is off, whitening is fitted on the local fields; the zero-column gate checks
this on a real cell) and has_text is decided by the four LOCAL fields only. --fields names the four local fields in slot order 1..4
(slot 4 must be C_scene_type). Everything else as the S2 builder: the local fields encoded with EXACTLY the caches' CLIP text settings,
visual files hard-linked to the S1 cache, rows copied, caption file copied, SLOT_MAP.json, meta.json, a new leakage-free partial-whitening
matrix on the opt-train rows' local fields; positive controls PC1-PC5, plus PC6: column 0 is all zeros.
Usage: build_v6_cache.py --dataset {flickr25k,nuswide,mscoco} --captions JSONL --fields F1,F2,F3,F4 [--version axes_v6r1] [--suffix _v6]
"""
import argparse, hashlib, json, os, shutil, subprocess, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TD, "..", "..", ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
from models.pretrained_backbone import coerce_pooled_to_tensor          # noqa: E402
from models.pretrained_backbone_clip import CLIPBackbone, DEFAULT_CLIP_BACKBONE  # noqa: E402
from dna_utils import build_clip_text_tokenizer, DEFAULT_CLIP_TOKENIZER_NAME     # noqa: E402

S1C = "/home/yschoi/gdna_cache_dense/{}_clip_tokens_s1"
ORIG = "/data/yschoi/groundeddna_cache_v6prov/{}_clip_tokens"
OLDCAP = {"flickr25k": "/data/yschoi/dataset/deephashing/cache/flickr25k_qwen3_v4_trainset.jsonl",
          "nuswide": "/data/yschoi/dataset/deephashing/cache/nuswide_qwen3_v4_trainset.jsonl",
          "mscoco": "/data/yschoi/dataset/deephashing/cache/mscoco_qwen3_v5b_trainset.jsonl"}
NAME = {"flickr25k": "Flickr25k", "nuswide": "NUSWIDE", "mscoco": "MSCOCO"}
FIELDS = ["C_global", "C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
OLD6 = ["C_global", "C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_color_texture", "C_scene_type"]
VISUAL = ["visual_tokens.f16.npy", "visual_tokens_aug0.f16.npy", "visual_tokens_aug1.f16.npy",
          "visual_global.f16.npy", "visual_global_aug0.f16.npy", "visual_global_aug1.f16.npy"]
SMALL = ["image_ids.json", "train_all_rows.npy", "opt_train_rows.npy", "source_rows.npy"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class Encoder:
    def __init__(self, device):
        self.dev = device
        self.bb = CLIPBackbone(DEFAULT_CLIP_BACKBONE).to(device).eval()
        for p in self.bb.parameters():
            p.requires_grad = False
        self.tok = build_clip_text_tokenizer(DEFAULT_CLIP_TOKENIZER_NAME)

    @torch.no_grad()
    def __call__(self, texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], padding="max_length", truncation=True, max_length=64, return_tensors="pt",
                           return_attention_mask=True).to(self.dev)
            ids = enc["input_ids"]; attn = enc.get("attention_mask")
            if attn is None:
                pad = getattr(self.tok, "pad_token_id", None)
                attn = (ids != pad).long() if pad is not None else torch.ones_like(ids)
            out.append(coerce_pooled_to_tensor(self.bb.model.get_text_features(input_ids=ids, attention_mask=attn)).float().cpu().numpy())
        return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(NAME)); ap.add_argument("--captions", required=True)
    ap.add_argument("--version", default="axes_v6r1"); ap.add_argument("--suffix", default="_v6")
    ap.add_argument("--fields", required=True, help="the four local fields in slot order 1..4")
    a = ap.parse_args(); fields = a.fields.split(",")
    if len(fields) != 4 or fields[3] != "C_scene_type" or "C_global" in fields:
        raise SystemExit(f"--fields must be four local fields with C_scene_type last and no C_global: {fields}")
    src = S1C.format(a.dataset); dst = src + a.suffix
    if os.path.exists(dst):
        raise SystemExit(f"refusing to overwrite {dst}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = Encoder(dev); pc = {}
    # PC1: the original captions re-encoded reproduce the original cache
    orig = ORIG.format(a.dataset); oids = json.load(open(os.path.join(orig, "image_ids.json"))); opos = {v: i for i, v in enumerate(oids)}
    tp_o = np.load(os.path.join(orig, "text_part.f16.npy"), mmap_mode="r")
    old = [json.loads(l) for _, l in zip(range(64), open(OLDCAP[a.dataset]))]
    feats = E([str((r.get("codebook_texts") or {}).get(k, "") or "") for r in old for k in OLD6]).reshape(len(old), 6, -1)
    ref = np.stack([np.asarray(tp_o[opos[r["image_id"]]], np.float32) for r in old])
    f16 = feats.astype(np.float16).astype(np.float32)
    cosr = (f16 * ref).sum(-1) / (np.linalg.norm(f16, axis=-1) * np.linalg.norm(ref, axis=-1)).clip(1e-9)
    pc["PC1_reencode"] = {"max_abs": float(np.abs(f16 - ref).max()), "min_cos": float(cosr.min())}
    # captions for every row of the S1 cache
    ids = json.load(open(os.path.join(src, "image_ids.json"))); N = len(ids)
    cap, prob = {}, set()
    for l in open(a.captions):
        r = json.loads(l); cap[r["image_id"]] = r.get("codebook_texts") or {}
        if r.get("_problems"):
            prob.add(r["image_id"])
    missing = [i for i in ids if i not in cap]
    pc["PC2_coverage"] = {"rows": N, "captioned": N - len(missing), "with_problems": len(prob)}
    texts = [str(cap.get(i, {}).get(k, "") or "") for i in ids for k in fields]
    TL = E(texts).reshape(N, len(fields), -1).astype(np.float16)
    T = np.concatenate([np.zeros((N, 1, TL.shape[-1]), np.float16), TL], axis=1)         # [N, 5, 512], column 0 = placeholder zeros
    has = np.array([i in cap and i not in prob and all(str(cap[i].get(k, "")).strip() for k in fields) for i in ids], bool)
    os.makedirs(dst)
    for f in VISUAL:
        os.link(os.path.join(src, f), os.path.join(dst, f))
    for f in SMALL:
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    np.save(os.path.join(dst, "text_part.f16.npy"), T); np.save(os.path.join(dst, "has_text.bool.npy"), has)
    shutil.copy2(a.captions, os.path.join(dst, f"captions_{a.version}.jsonl"))
    json.dump({"slots": ["PLACEHOLDER_ZEROS"] + fields, "note": "text_part column order; column 0 = zeros (no global caption, axes_v6)"}, open(os.path.join(dst, "SLOT_MAP.json"), "w"), indent=1)
    meta = json.load(open(os.path.join(src, "meta.json")))
    meta["source_positive_controls"] = meta.pop("positive_controls", None); meta.pop("positive_controls_pass", None)
    meta.update({"derived_from": src, "text_part_slot_map": ["PLACEHOLDER_ZEROS"] + fields, "text_part_source": "clip (axes_v6 captions; column 0 zeros)",
                 "captions_file": os.path.join(dst, f"captions_{a.version}.jsonl"), "captions_sha256": sha(a.captions),
                 "prompt_version": a.version, "text_encoder": {"backbone": DEFAULT_CLIP_BACKBONE, "tokenizer": DEFAULT_CLIP_TOKENIZER_NAME,
                                                                     "max_length": 64, "padding": "max_length", "features": "get_text_features"},
                 "text_max_length": 64, "has_text_rows": int(has.sum()),
                 "derivation": "axes_v6 local captions encoded like extract_clip_text_features.py; column 0 zeros; visual files hard-linked to the S1 cache",
                 "built_by_v6": os.path.abspath(__file__), "built_by_v6_sha256": sha(os.path.abspath(__file__))})
    json.dump(meta, open(os.path.join(dst, "meta.json"), "w"), indent=1)
    # whitening (leakage-free, local fields only)
    wout = os.path.join(dst, f"text_whiten{a.suffix}_optTrain_localOnly.npz")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_text_whiten_matrix.py"), "--cache_dir", dst, "--out", wout,
                    "--row_index_npy", os.path.join(dst, "opt_train_rows.npy"), "--local_slots_only"], check=True, cwd=ROOT)
    wm = json.load(open(wout + ".meta.json"))
    pc["PC5_whitening"] = {"leakage_free_fit": wm.get("leakage_free_fit"), "rows_used": wm.get("rows_used")}
    # PC3/PC4: the real loader and the split
    from dataloaders import _SigLIP2FeatureCache, load_dataset
    c = _SigLIP2FeatureCache(dst); r0 = int(np.flatnonzero(has)[0])
    pc["PC3_loader_slot4_scene"] = bool(np.array_equal(c.get(r0)["cached_text_part_raw"].numpy(), T[r0].astype(np.float32)))
    pc["PC6_slot0_zeros"] = bool(not np.load(os.path.join(dst, "text_part.f16.npy"), mmap_mode="r")[:, 0].any())
    def _tr(cd):
        tr, _, _ = load_dataset("/home/yschoi/GroundedDNA/dataset", NAME[a.dataset], setting="setting1", train_transform=None,
                                test_transform=None, load_train=True, load_database=False, load_test=False, return_index=True,
                                siglip2_feature_cache_dir=cd)
        return tr
    ids_s = json.load(open(os.path.join(src, "image_ids.json")))
    pc["PC4_split_same_ids"] = [ids[int(r)] for r in _tr(dst)._feat_cache_rows] == [ids_s[int(r)] for r in _tr(src)._feat_cache_rows]
    ok = (pc["PC1_reencode"]["min_cos"] > .9999 and not missing and pc["PC3_loader_slot4_scene"] and pc["PC4_split_same_ids"]
          and pc["PC5_whitening"]["leakage_free_fit"] is True and pc["PC6_slot0_zeros"])
    meta["positive_controls_v6"] = pc; meta["positive_controls_v6_pass"] = bool(ok)
    json.dump(meta, open(os.path.join(dst, "meta.json"), "w"), indent=1)
    print(json.dumps({"dataset": a.dataset, "cache": dst, "has_text": int(has.sum()), "rows": N, "positive_controls": pc, "pass": bool(ok)}, indent=1))
    if not ok:
        raise SystemExit("positive controls FAILED")


if __name__ == "__main__":
    main()
