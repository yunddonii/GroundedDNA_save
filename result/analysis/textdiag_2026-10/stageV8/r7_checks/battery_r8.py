import json, os, re, subprocess, sys
TREE, OUT = sys.argv[1], sys.argv[2]; assert "/scratchpad/r7_mut/tree" in os.path.realpath(TREE)
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; MS, TR = "model_siglip2.py", "train_siglip2.py"
MUT = {"C1 reconstruction reads the soft plan under hard pooling": [(MS, "_slot_pool_w = torch.where(_empty.unsqueeze(1), _P_pool.detach(), _H)", "_slot_pool_w = _P_pool.detach()")],
       "C2 hard / fallback weights swapped": [(MS, "_slot_pool_w = torch.where(_empty.unsqueeze(1), _P_pool.detach(), _H)", "_slot_pool_w = torch.where(_empty.unsqueeze(1), _H, _P_pool.detach())")],
       "C3 fallback slots get zero reconstruction weight": [(MS, "_slot_pool_w = torch.where(_empty.unsqueeze(1), _P_pool.detach(), _H)", "_slot_pool_w = _H")],
       "C4 validator lets Plan Detach join the arm": [(TR, '("--routing_plan_detach_pool", bool(getattr(args, "routing_plan_detach_pool", False))),\n                         ("--routing_dustbin_kappa", getattr(args, "routing_dustbin_kappa", None) is not None)):', '("--routing_dustbin_kappa", getattr(args, "routing_dustbin_kappa", None) is not None),):')],
       "C5 decoder terms computed from the tokens before hard pooling is applied (global slot shift)": [(MS, 'slot_recon_terms(self.slot_decoder, semantic_visual_tokens[:, 1:, :], feats', 'slot_recon_terms(self.slot_decoder, semantic_visual_tokens[:, 1:, :].roll(1, dims=1), feats')]}
env = dict(os.environ, GDNA_NUM_SEMANTIC_PARTS="5", OMP_NUM_THREADS="8", CUDA_VISIBLE_DEVICES=""); env.pop("PYTHONPATH", None)
def run():
    r = subprocess.run([PY, "-m", "pytest", "tests/test_pool_hard_slot_recon.py", "-q", "-p", "no:cacheprovider", f"--basetemp={os.path.dirname(TREE)}/pt8"], cwd=TREE, env=env, capture_output=True, text=True, timeout=900)
    return r.returncode, sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", r.stdout, re.M))), ([l for l in r.stdout.strip().splitlines() if l.strip()] or [""])[-1]
res = {"baseline": run()}; assert res["baseline"][0] == 0, res["baseline"]
for name, edits in MUT.items():
    orig = {}
    try:
        for f, a, b in edits:
            p = os.path.join(TREE, f); cur = open(p).read(); orig.setdefault(f, cur); assert cur.count(a) == 1, (name, cur.count(a)); open(p, "w").write(cur.replace(a, b))
        res[name] = run()
    finally:
        for f, s in orig.items(): open(os.path.join(TREE, f), "w").write(s)
    print(f"{'DETECTED' if res[name][0] == 1 and res[name][1] else 'SURVIVED'} | {name} | rc {res[name][0]} | {[x.split('::')[-1] for x in res[name][1]]}", flush=True)
res["after"] = run(); print("baseline:", res["baseline"][2], "| after restore:", res["after"][2])
json.dump(res, open(OUT, "w"), indent=1)
