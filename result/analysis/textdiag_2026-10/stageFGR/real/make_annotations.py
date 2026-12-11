"""(2026-12-01) FGR annotation records (annotations.schema.json) for every (condition, image in the union top-K) atom:
  object atoms   -> coco_instances evidence from the setting1 labels of the gallery image (yes / no), annotator 'coco_instances'
  action / scene -> the blind judge answer of that (image, question) (vlm_judge.py), evidence model_visual_judgement,
                    annotator 'Qwen2.5-VL-7B-Instruct judge (model, not human-verified)'; action yes -> binding_ok true (the
                    question names the actor), no -> binding_ok null, unknown -> unknown.
Usage: make_annotations.py SPEC TOPK.json ANSWERS.jsonl[,..] OUT.jsonl"""
import json, os, sys
import numpy as np
spec = json.load(open(sys.argv[1])); topk = json.load(open(sys.argv[2]))["topk"]; out = sys.argv[4]; assert not os.path.exists(out)
ans = {}
for p in sys.argv[3].split(","):
    for l in open(p):
        r = json.loads(l); k = (r["image_id"], r["question"]); assert k not in ans, k; ans[k] = r["answer"]
z = np.load(spec["E2"]["reference_labels"]); rel = lambda x: str(x).split("/images/", 1)[-1]
lab = {rel(p): z["g_labels"][i].astype(bool) for i, p in enumerate(z["g_paths"])}
recs = []; miss = 0
for cid, cond in spec["conditions"].items():
    imgs = sorted({g for m in topk for g in topk[m][cid]})
    for g in imgs:
        for at in cond["atoms"]:
            if at["evidence"] == "coco_instances":
                recs.append({"image_id": g, "condition_id": cid, "atom_id": at["id"], "value": "yes" if lab[g][at["label_index"]] else "no",
                             "binding_ok": None, "evidence_source": "coco_instances", "annotator": "coco_instances", "annotator_kind": "human",
                             "adjudication": "single", "blind": True})
            else:
                a = ans.get((g, at["question"]))
                if a is None:
                    miss += 1; continue
                recs.append({"image_id": g, "condition_id": cid, "atom_id": at["id"], "value": a,
                             "binding_ok": (True if (a == "yes" and at.get("needs_binding")) else None),
                             "evidence_source": "model_visual_judgement", "annotator": "Qwen2.5-VL-7B-Instruct judge (model, not human-verified)",
                             "annotator_kind": "model", "adjudication": "single", "blind": True})
assert miss == 0, f"{miss} judge answers missing"
with open(out, "x") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
print(len(recs), "records")
