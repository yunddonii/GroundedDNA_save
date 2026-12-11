"""Build stageNDB/SCORING_MANIFEST.json: path + sha256 of ndb_score.py and every module it imports from
/home/yschoi/gdna_textdiag (stageSR / stageCS / stageCOL / stageRA / dna_utils ...), traced in a fresh interpreter
(runpy with a non-main name executes the module-level imports; srb_common's one lazy import is triggered explicitly).
site-packages are not listed (environment). Refuses to overwrite."""
import hashlib, json, os, subprocess, sys, time

ND = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNDB"
REPO = "/home/yschoi/gdna_textdiag"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
OUT = os.path.join(ND, "SCORING_MANIFEST.json")
TRACE = r'''
import json, os, runpy, sys
runpy.run_path(%r, run_name="ndb_trace")
import sr_axes, sr_metrics, sr_text  # srb_common's lazy import
print(json.dumps(sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values())
      if isinstance(getattr(m, "__file__", None), str) and os.path.isabs(m.__file__)})))
''' % os.path.join(ND, "ndb_score.py")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if os.path.exists(OUT):
    raise SystemExit(f"{OUT} exists; not overwritten")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
proc = subprocess.run([PY, "-W", "ignore", "-c", TRACE], cwd="/tmp", env=env, capture_output=True, text=True, timeout=600)
if proc.returncode:
    raise SystemExit(proc.stderr[-3000:])
loaded = [p for p in json.loads(proc.stdout.strip().splitlines()[-1]) if p.startswith(REPO + "/")]
files = sorted(set(loaded) | {os.path.join(ND, "ndb_score.py")})
man = {"created": time.strftime("%F %T %Z"), "rule": "ndb_score.py + every module it imports from " + REPO + " (traced)",
       "n_files": len(files), "files": [{"path": p, "sha256": sha(p)} for p in files]}
json.dump(man, open(OUT, "x"), indent=1)
print(OUT, len(files))
for p in files:
    print("  ", p.replace(REPO + "/", ""))
