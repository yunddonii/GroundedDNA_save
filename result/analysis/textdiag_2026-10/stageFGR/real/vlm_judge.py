"""(2026-12-01) Blind visual judge for FGR atoms: Qwen2.5-VL-7B-Instruct (NOT the model that wrote the training captions,
Qwen3-VL-8B), local weights, greedy, full image (resized to <= 448x448 pixels by the processor), the frozen question + a fixed answer
instruction; no model name, rank, query or caption is shown. Unique (image_id, question) pairs of TASKS.jsonl, shard i of n.
Output: OUT.jsonl lines {image_id, question, raw, answer in yes/no/unknown}. Usage: vlm_judge.py TASKS.jsonl OUT.jsonl SHARD NSHARD"""
import json, os, sys, time
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"; ROOT = "/home/yschoi/remote_data_ailab/MSCOCO/images/"
SUFFIX = " Reply with exactly one word: yes, no, or unclear."
tasks, out, sh, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); assert not os.path.exists(out)
pairs = sorted({(t["image_id"], t["question"]) for t in map(json.loads, open(tasks))})
pairs = [p for k, p in enumerate(pairs) if k % ns == sh]
proc = AutoProcessor.from_pretrained(MODEL, min_pixels=64 * 28 * 28, max_pixels=448 * 448); proc.tokenizer.padding_side = "left"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
BS = 16; t0 = time.time(); n = 0
with open(out, "x") as f:
    for b in range(0, len(pairs), BS):
        chunk = pairs[b:b + BS]; ims, texts = [], []
        for img_id, q in chunk:
            ims.append(Image.open(ROOT + img_id).convert("RGB"))
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
            texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        inp = proc(text=texts, images=ims, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=4, do_sample=False)
        dec = proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for (img_id, q), raw in zip(chunk, dec):
            w = raw.strip().lower().strip(".,!:;\"' ").split()
            a = w[0].strip(".,!:;\"'") if w else ""
            f.write(json.dumps({"image_id": img_id, "question": q, "raw": raw, "answer": a if a in ("yes", "no") else "unknown"}) + "\n")
        n += len(chunk)
        if (b // BS) % 50 == 0:
            print(f"shard {sh}: {n}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
print(f"shard {sh} done {n} pairs {time.time() - t0:.0f}s", flush=True)
