"""(2026-11-25, stage BB D-b read-only survey) Token lengths of the slot 1-4 caption strings, built exactly as
stageV6/build_v6_cache.py:89-98 builds them, tokenized with the exact call of build_v6_cache.py:55-56
(padding max_length, truncation, max_length 64). Tokenizer only: no model, no GPU, no file written except the JSON report.
Rows = the pfx10 cache's image_ids (train-split rows only; Flickr 5,000), fields = its SLOT_MAP slots 1-4.
Reports per dataset and field: EOS index (first <|endoftext|>) max / p99 / counts above 15, 23, 31; rows truncated at 64;
the BOS / EOS / argmax / contiguous-mask identities; and the has_text rule (build_v6_cache.py:98) against the stored has_text.
Usage: HF_HUB_OFFLINE=1 python -I text_token_lengths.py OUT.json"""
import json, os, sys

import numpy as np
from transformers import AutoTokenizer

C = "/home/yschoi/gdna_cache_dense"
CACHES = {"coco": ("mscoco_clip_tokens_s1_v6c1f_pfx10", "captions_axes_v6r3a.jsonl"),
          "nus": ("nuswide_clip_tokens_s1_v6f_pfx10", "captions_axes_v6r1.jsonl"),
          "flickr": ("flickr25k_clip_tokens_s1_v6f_pfx10", "captions_axes_v6r1.jsonl")}
BOS, EOS, L = 49406, 49407, 64


def main(out):
    tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    rep = {"tokenizer_class": type(tok).__name__, "max_length": L, "datasets": {}}
    for ds, (cdir, capf) in CACHES.items():
        d = os.path.join(C, cdir)
        ids = json.load(open(os.path.join(d, "image_ids.json")))
        fields = json.load(open(os.path.join(d, "SLOT_MAP.json")))["slots"][1:]
        cap, prob = {}, set()
        for line in open(os.path.join(d, capf)):
            r = json.loads(line); cap[r["image_id"]] = r.get("codebook_texts") or {}
            if r.get("_problems"):
                prob.add(r["image_id"])
        texts = [str(cap.get(i, {}).get(k, "") or "") for i in ids for k in fields]
        enc = tok(texts, padding="max_length", truncation=True, max_length=L, return_attention_mask=True)
        X = np.asarray(enc["input_ids"], np.int64).reshape(len(ids), len(fields), L)
        A = np.asarray(enc["attention_mask"], np.int64).reshape(len(ids), len(fields), L)
        raw_len = np.asarray([len(t) for t in tok(texts, truncation=False)["input_ids"]]).reshape(len(ids), len(fields))
        eos = A.sum(-1) - 1
        first_eos = np.argmax(X == EOS, axis=-1)
        contiguous = bool(np.all(A == (np.arange(L)[None, None, :] <= eos[..., None])))
        has_rule = np.array([i in cap and i not in prob and all(str(cap[i].get(k, "")).strip() for k in fields) for i in ids], bool)
        hp = os.path.join(d, "has_text.bool.npy")          # v1 of this script looked for has_text.npy (absent) and reported None
        if not os.path.exists(hp):
            raise SystemExit(f"{hp} missing")
        has_store = np.load(hp)
        per = {}
        for j, f in enumerate(fields):
            e = eos[:, j]
            per[f] = {"eos_max": int(e.max()), "eos_p99": float(np.percentile(e, 99)), "eos_median": float(np.median(e)),
                      "n_eos_gt_15": int((e > 15).sum()), "n_eos_gt_23": int((e > 23).sum()), "n_eos_gt_31": int((e > 31).sum()),
                      "n_truncated": int((raw_len[:, j] > L).sum()), "n_empty_string": int(sum(1 for i in ids if not str(cap.get(i, {}).get(f, "") or "")))}
        rep["datasets"][ds] = {
            "cache": d, "caption_file": capf, "rows": len(ids), "fields": fields, "per_field": per,
            "eos_max_all": int(eos.max()), "suggested_L": int(eos.max()) + 1,
            "check_bos_first": bool(np.all(X[..., 0] == BOS)),
            "check_token_at_eos_is_eos": bool(np.all(np.take_along_axis(X, eos[..., None], -1)[..., 0] == EOS)),
            "check_eos_eq_argmax_ids": bool(np.all(eos == X.argmax(-1))),
            "check_eos_eq_first_eos": bool(np.all(eos == first_eos)),
            "check_mask_contiguous": contiguous,
            "has_text_rule_true": int(has_rule.sum()),
            "has_text_stored": None if has_store is None else {"file": "has_text.bool.npy", "true": int(np.asarray(has_store).astype(bool).sum()),
                                                               "equal_rule": bool(np.array_equal(np.asarray(has_store).astype(bool), has_rule))},
        }
    json.dump(rep, open(out, "w"), indent=1)
    for ds, r in rep["datasets"].items():
        print(ds, r["rows"], "eos_max", r["eos_max_all"], "checks", r["check_bos_first"], r["check_token_at_eos_is_eos"],
              r["check_eos_eq_argmax_ids"], r["check_eos_eq_first_eos"], r["check_mask_contiguous"],
              "trunc", {f: v["n_truncated"] for f, v in r["per_field"].items()}, "has", r["has_text_rule_true"], r["has_text_stored"])


if __name__ == "__main__":
    main(sys.argv[1])
