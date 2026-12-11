"""Terminal storage-route entry (prepared 2026-11-05; AMENDMENT_TERMINAL_STORAGE_20261105.md; NOT ACTIVE until supervision review and approval lines).
Runs the pinned train_siglip2.py as __main__ with its __file__ naming a path under --route, so the run-directory root (train_siglip2.py:269-271) is on /data.
Same source file, argv, cwd and save format as `python train_siglip2.py` (no compact_save). The other __file__ uses (2539-2563) are behind post_eval_compositional,
which every terminal command turns off; the entry refuses otherwise.
  entry_route.py --route /data/... -- train_siglip2.py <args...>"""
import os, sys, types
WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, WT)
argv = sys.argv[1:]
assert argv[:1] == ["--route"] and argv[2:3] == ["--"] and os.path.basename(argv[3]) == "train_siglip2.py", "usage: entry_route.py --route DIR -- train_siglip2.py <args>"
route = argv[1]; assert os.path.isabs(route) and route.startswith("/data/"), route
assert "--no-post_eval_compositional" in argv, "the 2539-2563 __file__ uses must stay off"
os.makedirs(os.path.join(route, "result"), exist_ok=True)
os.chdir(WT); sys.argv = argv[3:]
TR = os.path.join(WT, "train_siglip2.py")
m = types.ModuleType("__main__"); m.__dict__.update(__file__=os.path.join(route, "train_siglip2.py"), __cached__=None, __loader__=None, __package__="", __spec__=None)
sys.modules["__main__"] = m
print(f"[entry_route] route={route}; result_root={os.path.join(os.path.dirname(os.path.realpath(m.__file__)), 'result')}", flush=True)
exec(compile(open(TR).read(), TR, "exec"), m.__dict__)
