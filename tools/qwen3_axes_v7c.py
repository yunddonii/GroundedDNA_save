"""(2026-12-03, user order "v7c pilot을 돌린 후 결과를 보고 다시 논의하자") axes_v7c = tools/qwen3_axes_v7b.py with prompt_v7c.txt,
VERSION axes_v7c and --rows_file (a fixed JSON list of cache rows, e.g. the fresh500 list); without --rows_file the v7 pilot draw is used.
(v7b docstring follows) (2026-12-02 night, user order "v7b로 세 데이터셋 pilot 다시 진행하자") axes_v7b = tools/qwen3_axes_v7.py with prompt_v7b.txt and
VERSION axes_v7b; a reply that keeps a template placeholder ("<...>") counts as a bad field. Everything else unchanged.
(v7 docstring follows) (2026-12-02 night, user order: COCO-scheme pilot on three datasets) axes_v7 = copy of tools/qwen3_axes_v6.py with: one prompt
(stageAX7/prompt_v7.txt) and one field set for every dataset (C_main_entity / C_partner / C_activity_state / C_setting); pilot rows drawn
from the opt_train rows of the v6 caches (seed 20261202); COCO images from remote_data_ailab (/data EIO); the "not identifiable" phrases
are valid answers (only none / n/a / null / nothing / empty trigger the retry). Original docstring of v6 follows.
Unified per-dataset axis captions, version axes_v6 (text-path line; user approval 2026-10-21; plan section 0.9).

One prompt version for every dataset, with the dataset's own field set (approved table): no global caption;
  NUS-WIDE   C_primary_object / C_condition    / C_action (state or motion, noun-free) / C_scene_type
  Flickr25K  C_primary_object / C_condition    / C_action (action or pose, noun-free)  / C_scene_type
  MS-COCO    C_primary_object / C_other_things / C_action (noun-free)                  / C_scene_type
Prompts: result/analysis/textdiag_2026-10/stageV6/prompt_v6_{nus,flickr,coco}.txt (read from THIS worktree; sha256 recorded per row).
Copied from tools/qwen3_s2_axes.py (image rows, pilot sampling, batching, retry and record format unchanged); that file stays as it is.
Image list = the rows of the Stage-S1 compact cache of the dataset (train_all rows; on Flickr25K also the 1,500 evaluation-DB rows), read
from its image_ids.json. --split pilot draws --pilot_n train rows with a fixed seed (the S2 pilots used 500 rows, seed 20261009).
Rows whose output fails to parse, misses a field, or contains "none" are retried once with sampling (seeded per row); the retry is
recorded. Imports nothing from the trainer code.
Usage (one shard per GPU):
  CUDA_VISIBLE_DEVICES=4 python tools/qwen3_axes_v6.py --dataset nuswide --split pilot --shard_id 0 --n_shards 1 --out_dir DIR
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORKTREE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROMPT_DIR = os.path.join(WORKTREE, "result/analysis/textdiag_2026-10/stageAX7")
VERSION = "axes_v7c"
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
BATCH = 8
MAX_NEW_TOKENS = 256
CACHE = {"flickr25k": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f",
         "nuswide": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f",
         "mscoco": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"}
ROOT = {"flickr25k": "/home/yschoi/GroundedDNA/dataset/Flickr25k", "nuswide": "/home/yschoi/GroundedDNA/dataset/NUSWIDE",
        "mscoco": "/home/yschoi/remote_data_ailab/MSCOCO"}
PROMPT_FILE = {"nuswide": "prompt_v7c.txt", "flickr25k": "prompt_v7c.txt", "mscoco": "prompt_v7c.txt"}
SLOT2_BY_REVISION = {"r3a": "C_other_object", "r3b": "C_used_object"}   # amendment S-3 (COCO)
V7 = ["C_main_entity", "C_partner", "C_activity_state", "C_setting"]
FIELDS_BY_DATASET = {"nuswide": V7, "flickr25k": V7, "mscoco": V7}
NONE = re.compile(r"^\s*(none|n/?a|null|nothing|not applicable)\s*\.?\s*$", re.I)


def strip_fences(s):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s); s = re.sub(r"\s*```\s*$", "", s)
    i, j = s.find("{"), s.rfind("}")
    return s[i:j + 1] if i >= 0 and j > i else s


def close_braces(s):
    """(2026-10-22) append the closing braces the VLM sometimes drops (it wrote all fields but not the final '}'); strings are skipped."""
    depth, inq, esc = 0, False, False
    for ch in s:
        if inq:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                inq = False
        elif ch == '"':
            inq = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    return s + "}" * max(0, depth)


def parse(raw, fields):
    s = strip_fences(raw)
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        d = json.loads(close_braces(s))                                   # rows lost to a missing final brace (NUS 8 / 10,500)
    d = d.get("codebook_texts", d)
    out = {k: str(d.get(k, "") or "").strip() for k in fields}
    bad = [k for k in fields if not out[k] or NONE.match(out[k]) or ("<" in out[k] and ">" in out[k])]
    return out, bad


def image_rows(ds, split, n, seed):
    c = CACHE[ds]; ids = json.load(open(os.path.join(c, "image_ids.json")))
    if split == "full":
        rows = list(range(len(ids)))
    else:
        ta = np.sort(np.load(os.path.join(c, "opt_train_rows.npy")))                 # v7: opt_train rows only
        rows = sorted(np.random.default_rng(seed).choice(ta, size=n, replace=False).tolist())
    return [(ids[r], os.path.join(ROOT[ds], ids[r])) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(CACHE)); ap.add_argument("--split", required=True, choices=["pilot", "full"])
    ap.add_argument("--shard_id", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--pilot_n", type=int, default=500); ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--rows_file", default=None, help="JSON {\"rows\": [cache rows]} fixed before generation")
    ap.add_argument("--rows_tag", default="", help="suffix for the output name (e.g. fresh500)")
    ap.add_argument("--revision", default="", choices=["", "r1", "r2", "r3a", "r3b"],
                    help="prompt revision (S-1: r1 -> prompt_v6r1_*.txt; S-2: r2, COCO only; S-3: r3a / r3b, COCO only)")
    ap.add_argument("--sample_seed", type=int, default=None, help="sampled first pass (self-consistency runs); default greedy")
    a = ap.parse_args()
    fields = list(FIELDS_BY_DATASET[a.dataset]); version = VERSION + a.revision
    if a.revision in SLOT2_BY_REVISION:                                  # S-3: COCO slot 2 = one object
        assert a.dataset == "mscoco", "r3a / r3b are COCO prompts"; fields[1] = SLOT2_BY_REVISION[a.revision]
    assert a.revision == "", "v7 has no revisions"; pfile = PROMPT_FILE[a.dataset]
    prompt = open(os.path.join(PROMPT_DIR, pfile)).read(); psha = hashlib.sha256(prompt.encode()).hexdigest()
    for f in fields:
        assert f'"{f}"' in prompt, f"prompt does not name field {f}"
    if a.rows_file:
        c = CACHE[a.dataset]; ids = json.load(open(os.path.join(c, "image_ids.json"))); rr = json.load(open(a.rows_file))["rows"]
        ot = set(np.load(os.path.join(c, "opt_train_rows.npy")).tolist()); assert set(rr) <= ot and len(set(rr)) == len(rr), "rows must be distinct opt_train rows"
        items = [(ids[r], os.path.join(ROOT[a.dataset], ids[r])) for r in sorted(rr)]
    else:
        items = image_rows(a.dataset, a.split, a.pilot_n, a.seed)
    shard = [x for i, x in enumerate(items) if i % a.n_shards == a.shard_id]
    tag = "" if a.sample_seed is None else f"_samp{a.sample_seed}"
    out = Path(a.out_dir) / f"{a.dataset}_{version}_{a.split}{('_' + a.rows_tag) if a.rows_tag else ''}{tag}.shard{a.shard_id}of{a.n_shards}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            try:
                done.add(json.loads(line)["image_id"])
            except Exception:
                pass
    todo = [x for x in shard if x[0] not in done]
    print(f"{a.dataset} {a.split}: {len(items)} images, shard {a.shard_id}/{a.n_shards} {len(shard)}, remaining {len(todo)}, prompt {psha[:12]}", flush=True)
    if not todo:
        print("nothing to do"); return
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    if hasattr(proc, "tokenizer"):
        proc.tokenizer.padding_side = "left"
    mdl = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).cuda().eval()
    chat = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": None}, {"type": "text", "text": prompt}]}],
                                    tokenize=False, add_generation_prompt=True)

    def generate(imgs, sample=False, seeds=None):
        inp = proc(text=[chat] * len(imgs), images=imgs, return_tensors="pt", padding=True).to(mdl.device)
        kw = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        if sample:
            torch.manual_seed(int(seeds[0])); kw.update(do_sample=True, temperature=0.7, top_p=0.9)
        with torch.no_grad():
            o = mdl.generate(**inp, **kw)
        return proc.batch_decode(o[:, inp.input_ids.shape[1]:], skip_special_tokens=True)

    fp = open(out, "a"); t0 = time.time(); n_fail = n_retry = 0
    for s in range(0, len(todo), BATCH):
        b = todo[s:s + BATCH]; imgs = [Image.open(p).convert("RGB") for _, p in b]
        raws = generate(imgs) if a.sample_seed is None else generate(imgs, sample=True, seeds=[a.sample_seed * 100003 + s])
        for (iid, p), img, raw in zip(b, imgs, raws):
            rec = {"image_id": iid, "image_path": p, "prompt_version": version, "prompt_file": pfile, "prompt_sha256": psha, "vlm": MODEL_ID, "split": a.split,
                   "sample_seed": a.sample_seed}
            try:
                txt, bad = parse(raw, fields)
            except Exception as e:
                txt, bad = {}, ["parse:" + str(e)[:80]]
            if bad:
                n_retry += 1
                seed = int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16)
                raw2 = generate([img], sample=True, seeds=[seed])[0]
                try:
                    txt2, bad2 = parse(raw2, fields)
                except Exception as e:
                    txt2, bad2 = {}, ["parse:" + str(e)[:80]]
                rec["retry"] = {"first_problems": bad, "first_raw": raw[:400], "seed": seed}
                txt, bad = (txt2, bad2) if len(bad2) < len(bad) or not bad2 else (txt, bad)
            if bad:
                n_fail += 1; rec["_problems"] = bad
            rec["codebook_texts"] = txt
            fp.write(json.dumps(rec) + "\n")
        fp.flush()
        n = s + len(b)
        if n % 200 < BATCH or n == len(todo):
            el = time.time() - t0; print(f"  [{n}/{len(todo)}] {el:.0f}s {n / el:.2f} img/s retried={n_retry} still_bad={n_fail}", flush=True)
    fp.close(); print(f"DONE -> {out}")


if __name__ == "__main__":
    main()
