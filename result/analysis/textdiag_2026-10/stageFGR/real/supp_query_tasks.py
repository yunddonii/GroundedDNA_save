"""(2026-12-01, supervision 4a item 1; SUPPLEMENTAL, not the primary evaluation) Does each frozen condition hold on its own QUERY
image? One task per condition: the query image + the condition's model_visual atom question (OA: actor + verb; OS: scene), same
judge protocol (vlm_judge.py, blind, frozen question). The object atom of the query is already true by construction (query labels).
Exact (image, question) pairs already judged in run1 are reused. Frozen spec / manifest / run1 untouched.
Usage: supp_query_tasks.py SPEC RUN1_ANSWERS_GLOB OUTDIR"""
import glob, json, os, sys
spec = json.load(open(sys.argv[1])); od = sys.argv[3]; os.makedirs(od, exist_ok=True)
prev = {}
for p in sorted(glob.glob(sys.argv[2])):
    for l in open(p):
        r = json.loads(l); prev[(r["image_id"], r["question"])] = r["answer"]
tasks, reused = [], []
for cid, c in spec["conditions"].items():
    at = [a for a in c["atoms"] if a["evidence"] == "model_visual_judgement"]; assert len(at) == 1
    t = {"condition_id": cid, "type": c["type"], "image_id": c["query_image"], "atom_id": at[0]["id"], "question": at[0]["question"]}
    (reused if (t["image_id"], t["question"]) in prev else tasks).append(t)
for name, rows in (("query_tasks.jsonl", tasks), ("query_reused.jsonl", [dict(r, answer=prev[(r["image_id"], r["question"])]) for r in reused])):
    with open(os.path.join(od, name), "x") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
print(f"{len(tasks)} new tasks, {len(reused)} reused")
