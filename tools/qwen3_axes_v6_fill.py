"""Fill the rows that tools/qwen3_axes_v6.py left without captions (2026-10-22, user: "비어있는 행이 없도록").

Causes found in the full files: (1) the VLM wrote all four fields but dropped the final closing brace, so json.loads failed on the first
attempt and on the sampled retry alike (NUS 8 / 8, Flickr 2 / 3, COCO C1 1 / 1); (2) a field left empty or "none" (Flickr 1, COCO C2 45).
Order of repair for every row with "_problems" in a merged full file (all other rows are copied unchanged):
  A. brace repair of the stored first raw output: strip fences, append the missing closing braces, parse, check the fields (same rule as the
     generator: non-empty, not "none");
  B. up to --tries sampled generations with the SAME prompt (T .7, top-p .9, seeds from the image id and the attempt), brace-repaired parsing;
  C. the same prompt plus one sentence naming the missing field(s) ("must not be empty or none; follow its rule above"), greedy, then sampled.
Each filled row records {"fill": {"method": A|B|C, "attempt": k, "previous_problems": [...]}}; a row still bad after C keeps "_problems".
The input file is not modified. Usage:
  CUDA_VISIBLE_DEVICES=0 python tools/qwen3_axes_v6_fill.py --dataset nuswide --revision r1 --inp FULL.jsonl --out FILLED.jsonl
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen3_axes_v6 as G   # noqa: E402  (prompt files, field sets, parse rule; its main() is not run)


def brace_parse(raw, fields):
    s = G.strip_fences(raw) if raw.strip().startswith("```") else raw.strip()
    i = s.find("{"); s = s[i:] if i >= 0 else s
    depth, inq, esc = 0, False, False
    for ch in s:
        if inq:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                inq = False
            continue
        if ch == '"':
            inq = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    return G.parse(s + "}" * max(0, depth), fields)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(G.CACHE)); ap.add_argument("--revision", default="r1", choices=["", "r1", "r2", "r3a", "r3b"])
    ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tries", type=int, default=6)
    a = ap.parse_args()
    fields = list(G.FIELDS_BY_DATASET[a.dataset])
    if a.revision in G.SLOT2_BY_REVISION:
        fields[1] = G.SLOT2_BY_REVISION[a.revision]
    pfile = G.PROMPT_FILE[a.dataset].replace("prompt_v6_", f"prompt_v6{a.revision}_")
    prompt = open(os.path.join(G.PROMPT_DIR, pfile)).read(); psha = hashlib.sha256(prompt.encode()).hexdigest()
    rows = [json.loads(l) for l in open(a.inp)]
    bad = [k for k, r in enumerate(rows) if "_problems" in r]
    assert all(r.get("prompt_sha256") == psha for r in rows), "input rows were generated with a different prompt"
    print(f"{a.inp}: {len(rows)} rows, {len(bad)} to fill, prompt {psha[:12]}", flush=True)
    need_model = []
    for k in bad:                                                           # A: brace repair of the stored raw output
        r = rows[k]; raw = (r.get("retry") or {}).get("first_raw", "")
        try:
            txt, pb = brace_parse(raw, fields)
        except Exception as e:
            txt, pb = {}, ["parse:" + str(e)[:60]]
        if not pb:
            r["fill"] = {"method": "A", "attempt": 0, "previous_problems": r.pop("_problems")}; r["codebook_texts"] = txt
        else:
            need_model.append(k)
    print(f"A brace repair: {len(bad) - len(need_model)} filled, {len(need_model)} left", flush=True)
    if need_model:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(G.MODEL_ID)
        mdl = Qwen3VLForConditionalGeneration.from_pretrained(G.MODEL_ID, torch_dtype=torch.bfloat16).cuda().eval()

        def gen(img, text, seed=None):
            chat = proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": None}, {"type": "text", "text": text}]}],
                                            tokenize=False, add_generation_prompt=True)
            inp = proc(text=[chat], images=[img], return_tensors="pt", padding=True).to(mdl.device)
            kw = dict(max_new_tokens=G.MAX_NEW_TOKENS, do_sample=False)
            if seed is not None:
                torch.manual_seed(int(seed)); kw.update(do_sample=True, temperature=0.7, top_p=0.9)
            with torch.no_grad():
                o = mdl.generate(**inp, **kw)
            return proc.batch_decode(o[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]

        def attempt(img, text, seed):
            raw = gen(img, text, seed)
            try:
                return (*brace_parse(raw, fields), raw)
            except Exception as e:
                return {}, ["parse:" + str(e)[:60]], raw

        for k in need_model:
            r = rows[k]; img = Image.open(r["image_path"]).convert("RGB"); base = int(hashlib.sha256(r["image_id"].encode()).hexdigest()[:8], 16)
            done = False
            for t in range(1, a.tries + 1):                                 # B: sampled retries, same prompt
                txt, pb, raw = attempt(img, prompt, base * 31 + t)
                if not pb:
                    r["fill"] = {"method": "B", "attempt": t, "previous_problems": r.pop("_problems")}; r["codebook_texts"] = txt; done = True; break
            if not done:                                                    # C: the same prompt + one sentence naming the field(s)
                miss = [f for f in fields if f in str(r.get("_problems")) or not (r.get("codebook_texts") or {}).get(f)] or fields
                text = prompt.rstrip("\n") + "\n\nImportant: " + ", ".join(miss) + " must not be empty and must not be \"none\"; follow its rule above.\n"
                for t, seed in enumerate([None] + [base * 37 + j for j in range(1, a.tries + 1)]):
                    txt, pb, raw = attempt(img, text, seed)
                    if not pb:
                        r["fill"] = {"method": "C", "attempt": t, "previous_problems": r.pop("_problems"), "reminder_fields": miss,
                                     "prompt_sha256_with_reminder": hashlib.sha256(text.encode()).hexdigest()}
                        r["codebook_texts"] = txt; done = True; break
            print(f"  {r['image_id']}: {r.get('fill', {}).get('method', 'STILL BAD')} {r['codebook_texts'] if done else r.get('_problems')}", flush=True)
    with open(a.out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    left = sum("_problems" in r for r in rows)
    meth = {m: sum(1 for r in rows if (r.get("fill") or {}).get("method") == m) for m in "ABC"}
    print(f"DONE -> {a.out}: filled A {meth['A']} / B {meth['B']} / C {meth['C']}; still bad {left}")
    sys.exit(0 if left == 0 else 3)


if __name__ == "__main__":
    main()
