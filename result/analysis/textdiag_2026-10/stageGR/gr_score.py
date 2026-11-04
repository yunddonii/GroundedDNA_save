"""Run an UNCHANGED scorer with the GR deployment patch (gr.install, one arm on) on the worktree model_siglip2 module (same object the scorer imports).
  gr_score.py --H_dir DIR --arm G|GR -- <scorer.py or stageRA/postbio_score.py ...> <args...>
Prints the patch counters (calls, rows, local mismatches vs the parent final BIOG, BIOG re-apply changes); exits 1 if the patch never ran."""
import os, runpy, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gr as GRM                                            # noqa: E402

argv = sys.argv[1:]
assert argv[:1] == ["--H_dir"] and argv[2:3] == ["--arm"] and argv[3] in GRM.ARMS and argv[4:5] == ["--"], \
    "usage: gr_score.py --H_dir DIR --arm G|GR -- <scorer> <args>"
arm = argv[3]
GRM.install(argv[1]); GRM.STATE["arm"] = arm; sys.argv = argv[5:]
try:
    g = runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
assert sys.modules["model_siglip2"] is GRM.MS
st = GRM.STATE
print(f"[gr_score] arm {arm} patch calls {st['calls'][arm]}, rows {st['rows'][arm]}, local mismatches {st['local_mismatch']}, "
      f"biog re-apply changes {st['biog_reapply_changed']}", flush=True)
sys.exit(0 if st["calls"][arm] > 0 and st["local_mismatch"] == 0 and st["biog_reapply_changed"] == 0 else 1)
