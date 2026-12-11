"""Run an UNCHANGED scorer with the DGH deployment patch (dgh.install) on the worktree model_siglip2 module (same object the scorer imports).
  dgh_score.py --H DGH_H.pt -- <scorer.py or stageRA/postbio_score.py ...> <args...>
Prints the patch counters (calls, rows, local mismatches vs the parent final BIOG, BIOG re-apply changes); exits 1 if the patch never ran."""
import os, runpy, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgh as D                                             # noqa: E402

argv = sys.argv[1:]
assert argv[:1] == ["--H"] and argv[2:3] == ["--"], "usage: dgh_score.py --H H.pt -- <scorer> <args>"
D.install(argv[1]); sys.argv = argv[3:]
try:
    g = runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
assert sys.modules["model_siglip2"] is D.MS
st = {k: v for k, v in D.STATE.items() if k != "H"}
print(f"[dgh_score] patch calls {st['calls']}, rows {st['rows']}, local mismatches {st['local_mismatch']}, biog re-apply changes {st['biog_reapply_changed']}", flush=True)
sys.exit(0 if st["calls"] > 0 and st["local_mismatch"] == 0 and st["biog_reapply_changed"] == 0 else 1)
