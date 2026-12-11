"""P4 reference entry (2026-11-03): installs stageCK/compact_save (slim final / best only) and runs the PINNED worktree train_siglip2.py as
__main__, so the flag-off overlay run can be compared with the pinned trainer under the same save format.
  pinned_entry.py -- train_siglip2.py <args...>"""
import os, runpy, sys
WT = "/home/yschoi/gdna_textdiag"; CK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stageCK")
for p in (os.path.join(WT, "scripts"), WT, CK):
    sys.path.insert(0, p)
import compact_save  # noqa: E402
argv = sys.argv[1:]; assert argv[:1] == ["--"] and os.path.basename(argv[1]) == "train_siglip2.py"
compact_save.install(); os.chdir(WT); sys.argv = argv[1:]
runpy.run_path(os.path.join(WT, "train_siglip2.py"), run_name="__main__")
