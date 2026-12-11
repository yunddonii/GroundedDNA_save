"""Stage CS (pre-registration PREREGISTRATION_CS.md): embed every COCO human caption of the 10,000 setting1 TRAIN-split
images (1000 validation + 9000 opt_train, the rows of the stored code files) with all-mpnet-base-v2 (fixed local
snapshot; mean pooling over the attention mask, L2 per caption). No model of ours is imported.
Usage: cs_embed.py OUT.npz   (refuses to overwrite)"""
import hashlib, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageSR"))
import sr_data as D  # noqa: E402

SNAP = ("/home/yschoi/.cache/huggingface/hub/models--sentence-transformers--all-mpnet-base-v2/snapshots/"
        "e8c3b32edf5434bc2275fc9bab85f82640a19130")
REF = os.path.join(TD, "stageSR/out/codes_attempt2_20261125/CURRENT_coco_s42.npz")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return p[p.index("images/"):]


def main(out):
    assert not os.path.exists(out), out
    t0 = time.time()
    z = np.load(REF)
    paths = [rel(p) for p in z["q_paths"]] + [rel(p) for p in z["g_paths"]]
    assert len(paths) == 10000 and len(set(paths)) == 10000
    caps = D.coco_captions(paths)                         # asserts no image without captions
    n_caps = np.array([len(caps[p]) for p in paths])
    assert n_caps.min() >= 1, "G2"
    flat, owner = [], []
    for i, p in enumerate(paths):
        for c in caps[p]:
            flat.append(c.strip()); owner.append(i)
    owner = np.array(owner)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = AutoTokenizer.from_pretrained(SNAP); mdl = AutoModel.from_pretrained(SNAP).eval().to("cuda:0")
    E = np.zeros((len(flat), mdl.config.hidden_size), np.float32)
    with torch.no_grad():
        for s in range(0, len(flat), 256):
            b = tok(flat[s:s + 256], padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda:0")
            h = mdl(**b).last_hidden_state.float()
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            E[s:s + 256] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
    M = np.zeros((10000, E.shape[1]), np.float64)
    np.add.at(M, owner, E.astype(np.float64)); M /= n_caps[:, None]
    np.savez(out, paths=np.array(paths), caption_emb=E, owner=owner, n_caps=n_caps, mean_emb=M.astype(np.float32))
    side = {"out": out, "sha256": sha(out), "snapshot": SNAP, "safetensors_sha256": sha(os.path.join(SNAP, "model.safetensors")),
            "pooling": "mean over attention mask, then L2 per caption", "max_length": 384, "dtype": "fp32", "device": "cuda:0",
            "n_images": 10000, "n_captions": int(len(flat)), "n_caps_hist": {int(k): int(v) for k, v in zip(*np.unique(n_caps, return_counts=True))},
            "caption_files": {f: sha(os.path.join(D.CAPTION_DIR, f)) for f in ("captions_train2014.json", "captions_val2014.json")},
            "ref_codes": REF, "seconds": round(time.time() - t0, 1)}
    json.dump(side, open(out + ".json", "x"), indent=1); print(json.dumps(side))


if __name__ == "__main__":
    main(sys.argv[1])
