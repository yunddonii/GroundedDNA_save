"""(2026-11-23, stage V8 R7) stageV6/fixed_sgp_lr05/storage_entry.py with ONE difference: the only accepted route is /home/yschoi/GroundedDNA, so the run
directories go to /home/yschoi/GroundedDNA/result (the main result layout, which run_step.sh and the readers already search). Reason: /data refuses
writes since 2026-11-23 (ext4 errors, read-only). The file at <route>/train_siglip2.py is never executed: the trainer source is the worktree file below.
Original docstring: Storage-only entry (2026-11-05; PREREGISTRATION.md here; needs supervision review). stageFNE/pinned_entry.py with ONE difference: the trainer module's
__file__ names a path under --route, so its run-directory root (train_siglip2.py:269-271: dirname(realpath(__file__)) + "/result") is on /data.
Same pinned source file, same compact_save, same argv, same working directory. The other __file__ uses (2539-2563) are behind post_eval_compositional;
the entry refuses to run without --no-post_eval_compositional.
  storage_entry.py --route /data/... -- train_siglip2.py <args...>"""
import os, sys, types
WT = "/home/yschoi/gdna_textdiag"; CK = os.path.join(WT, "result/analysis/textdiag_2026-10/stageCK")
for p in (os.path.join(WT, "scripts"), WT, CK):
    sys.path.insert(0, p)
import compact_save  # noqa: E402
argv = sys.argv[1:]
assert argv[:1] == ["--route"] and argv[2:3] == ["--"] and os.path.basename(argv[3]) == "train_siglip2.py", "usage: storage_entry.py --route DIR -- train_siglip2.py <args>"
route = argv[1]; assert route == "/home/yschoi/GroundedDNA", route      # (2026-11-23, R7) /data is read-only (ext4 errors): the main result/ layout
assert "--no-post_eval_compositional" in argv, "the 2539-2563 __file__ uses must stay off"
os.makedirs(os.path.join(route, "result"), exist_ok=True)
compact_save.install(); os.chdir(WT); sys.argv = argv[3:]
TR = os.path.join(WT, "train_siglip2.py")
m = types.ModuleType("__main__"); m.__dict__.update(__file__=os.path.join(route, "train_siglip2.py"), __cached__=None, __loader__=None, __package__="", __spec__=None)
sys.modules["__main__"] = m
print(f"[storage_entry] route={route}; result_root={os.path.join(os.path.dirname(os.path.realpath(m.__file__)), 'result')}", flush=True)
exec(compile(open(TR).read(), TR, "exec"), m.__dict__)
