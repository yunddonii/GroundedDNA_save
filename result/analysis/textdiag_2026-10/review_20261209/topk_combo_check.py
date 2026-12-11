import numpy as np, importlib.util, sys
spec = importlib.util.spec_from_file_location("s", "topk_combo_sim.py")
src = open("topk_combo_sim.py").read().split("rng = np.random.default_rng")[0]
ns = {}; exec(src, ns)
rng = np.random.default_rng(7)
for alpha in (.1, .3, 1.0, 3.0):
    q = rng.dirichlet([alpha] * 4, 1_000_000)
    for name, (tmin, tmax) in (("COCO", (.6, .95)), ("NUS", (.4, .8))):
        kp = ns["k_topp"](q, tmin, tmax); ka = ns["k_A"](q)
        print(f"alpha {alpha} {name}: rows with top-p k > A k: {(kp > ka).sum()} / {len(q)}; top-p k < A k: {(kp < ka).sum()} / {len(q)}")
