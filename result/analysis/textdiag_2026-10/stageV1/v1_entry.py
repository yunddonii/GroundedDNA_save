"""T2-V1 entry (2026-11-05; decision_d1_completed_v1_conditional_20261105). stageV6/fixed_sgp_lr05/storage_entry.py with ONE difference: before the trainer source
is compiled, two strings are replaced in memory so the first training forward reads the clean cache (cached_visual_tokens_raw / cached_visual_global) instead of aug0.
The file on disk is not edited; each string must occur exactly once or the entry refuses to run; line numbers do not move. All other lines are generated from storage_entry.py.
  v1_entry.py --route /data/... -- train_siglip2.py <args...>"""
import os, sys, types
WT = "/home/yschoi/gdna_textdiag"; CK = os.path.join(WT, "result/analysis/textdiag_2026-10/stageCK")
REPL = (("cached_vt = batch['cached_visual_tokens_aug0']", "cached_vt = batch['cached_visual_tokens_raw']"),
        ("cached_vg = batch['cached_visual_global_aug0']", "cached_vg = batch['cached_visual_global']"))


def patched(src):
    for a, b in REPL:
        assert src.count(a) == 1, (a, src.count(a))
        src = src.replace(a, b)
    return src


if __name__ == "__main__":
    for p in (os.path.join(WT, "scripts"), WT, CK):
        sys.path.insert(0, p)
    import compact_save  # noqa: E402
    argv = sys.argv[1:]
    assert argv[:1] == ["--route"] and argv[2:3] == ["--"] and os.path.basename(argv[3]) == "train_siglip2.py", "usage: storage_entry.py --route DIR -- train_siglip2.py <args>"
    route = argv[1]; assert os.path.isabs(route) and route.startswith("/data/"), route
    assert "--no-post_eval_compositional" in argv, "the 2539-2563 __file__ uses must stay off"
    os.makedirs(os.path.join(route, "result"), exist_ok=True)
    compact_save.install(); os.chdir(WT); sys.argv = argv[3:]
    TR = os.path.join(WT, "train_siglip2.py")
    m = types.ModuleType("__main__"); m.__dict__.update(__file__=os.path.join(route, "train_siglip2.py"), __cached__=None, __loader__=None, __package__="", __spec__=None)
    sys.modules["__main__"] = m
    print(f"[v1_entry] first forward = clean; route={route}; result_root={os.path.join(os.path.dirname(os.path.realpath(m.__file__)), 'result')}", flush=True)
    exec(compile(patched(open(TR).read()), TR, "exec"), m.__dict__)
