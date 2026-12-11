"""(2026-12-01, user order 4) From the frozen manifest: rank every model per condition (fgr_core.load_inputs + hamming_rank, fixed
tie permutation), take each model's top-K, and write (a) topk.json (model -> condition -> gallery ids; kept by the evaluator) and
(b) judge_tasks.jsonl: the UNION over models of the top-K images per condition, one task per model_visual atom, in a fixed shuffled
order, with NO model name or rank (blind). Object atoms are not tasks (coco_instances). Usage: rank_union.py MANIFEST OUTDIR"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fgr_core as C  # noqa: E402
man = json.load(open(sys.argv[1])); od = sys.argv[2]; os.makedirs(od, exist_ok=False)
spec, codes, _ = C.load_inputs(man); K = int(spec["K"]); seed = int(spec["tie_policy"]["seed"])
topk = {}; union = {}
for name, z in codes.items():
    perm = C.tie_permutation(len(z["g"]), seed); topk[name] = {}
    for cid, cond in spec["conditions"].items():
        qi = z["q"].index(cond["query_image"]); order, _ = C.hamming_rank(z["q_dna"][qi], z["g_dna"], perm)
        ids = [z["g"][i] for i in order[:K]]; topk[name][cid] = ids; union.setdefault(cid, set()).update(ids)
tasks = []
for cid, cond in spec["conditions"].items():
    for at in cond["atoms"]:
        if at["evidence"] != "model_visual_judgement":
            continue
        for g in sorted(union[cid]):
            tasks.append({"image_id": g, "condition_id": cid, "atom_id": at["id"], "question": at["question"]})
r = np.random.default_rng(0); tasks = [tasks[i] for i in r.permutation(len(tasks))]
json.dump({"manifest_sha256": C.sha256_file(sys.argv[1]), "K": K, "topk": topk}, open(os.path.join(od, "topk.json"), "x"))
with open(os.path.join(od, "judge_tasks.jsonl"), "x") as f:
    for t in tasks:
        f.write(json.dumps(t) + "\n")
uq = {(t["image_id"], t["question"]) for t in tasks}
print(f"conditions {len(spec['conditions'])}; union images per condition mean {np.mean([len(v) for v in union.values()]):.1f}; tasks {len(tasks)}; unique (image, question) {len(uq)}")
