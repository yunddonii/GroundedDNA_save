"""(2026-12-01) Atom-level split of the FGR E1 result: per model and condition type, the share of the top-10 that satisfies the OBJECT
atom alone, the action / scene atom alone (judge yes), and both; plus P(action/scene yes | object yes). Same annotations, same
top-10 (topk.json). Usage: fgr_atoms.py SPEC TOPK ANN OUT.json"""
import json, os, sys
import numpy as np
spec = json.load(open(sys.argv[1])); topk = json.load(open(sys.argv[2]))["topk"]; out = sys.argv[4]; assert not os.path.exists(out)
A = {}
for l in open(sys.argv[3]):
    r = json.loads(l); A[(r["condition_id"], r["image_id"], r["atom_id"])] = r["value"]
res = {}
for m, d in topk.items():
    for t in ("OA", "OS"):
        o = v = b = 0; n = 0
        for cid, cond in spec["conditions"].items():
            if cond["type"] != t:
                continue
            ao, av = cond["atoms"][0]["id"], cond["atoms"][1]["id"]
            for g in d[cid]:
                yo = A[(cid, g, ao)] == "yes"; yv = A[(cid, g, av)] == "yes"; o += yo; v += yv; b += yo and yv; n += 1
        res.setdefault(m, {})[t] = {"object": o / n, "second_atom": v / n, "both": b / n, "second_given_object": b / o if o else None}
json.dump(res, open(out, "x"), indent=1)
print(f"{'model':18s} | OA: obj  act  both  act|obj | OS: obj  scene both scene|obj")
for m, r in res.items():
    a, s = r["OA"], r["OS"]
    print(f"{m:18s} | {a['object']:.3f} {a['second_atom']:.3f} {a['both']:.3f} {a['second_given_object']:.3f} | {s['object']:.3f} {s['second_atom']:.3f} {s['both']:.3f} {s['second_given_object']:.3f}")
