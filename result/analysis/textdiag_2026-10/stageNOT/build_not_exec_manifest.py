"""(2026-12-03, NOT package) Build stageNOT/NOT_EXEC_MANIFEST.json: path + SHA-256 of every file the NOT lane executes or reads as a pinned
input (adapted from gdna_native_dev/native/build_exec_manifest.py). Import sets are TRACED, one fresh interpreter per entry process as the
lane runs it (a union in one process would hide a module that only a separate process resolves to the other tree):
  T1 cwd gdna_native_dev: the dev trainer (stage 1), the dev driver, native_select_audit.py + its load_driver, the lazy imports.
  T2 cwd gdna_native_off_dev: the off_dev trainer (refit, --stop_before_test), the off_dev driver, the same lazy imports.
  T3 not_argv.py: stage1_argv (dev driver) and refit_argv (off_dev driver) for one cell (no file is written).
  T4 not_reuse_check.py: module + the dev driver load of `verify`.
  T5 not_bind_endpoint.py: module + the off_dev driver load + torch + the off_dev trainer spec load of `bind`.
Each must load nothing from GroundedDNA or gdna_ndb_dev, and no test file. Explicit files: the lane script, the tracer, the import
checker, the dev manifest verifier, the NOT tools, the seed-42 reuse record, the PRIMO predictor, the off_dev edit record / copy
manifest (hashed into every endpoint), the pinned cache inputs the trainer reads (meta.json / image_ids.json / visual_global.f16.npy,
also R6 of the reuse record), and the tmux wrapper. Refuses to overwrite.
  python -B -I build_not_exec_manifest.py [OUT]
"""
import hashlib
import json
import os
import subprocess
import sys
import time

NOT = os.path.dirname(os.path.abspath(__file__))
DEV, OFF = "/home/yschoi/gdna_native_dev", "/home/yschoi/gdna_native_off_dev"
TD = "/home/yschoi/gdna_textdiag"
FOREIGN = ("/home/yschoi/GroundedDNA/", "/home/yschoi/gdna_ndb_dev/")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
WRAPPER = TD + "/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh"
CACHES = ("/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f", "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f",
          "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f")

_FILES = r'''
files = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values())
                if isinstance(getattr(m, '__file__', None), str) and os.path.isabs(m.__file__)})
print(json.dumps(files))
'''
_TREE = r'''
import json, os, runpy, sys
T = %r
sys.path[:0] = [os.path.join(T, 'scripts')]
runpy.run_path(os.path.join(T, 'scripts', 'train_native_dna_baseline.py'), run_name='not_trace')
runpy.run_path(os.path.join(T, 'scripts', 'run_native_dna_p0.py'), run_name='not_trace')
%s
from baseline.base_model import CachedFeatureDataset, _ap_at_r, _multi_hot_relevance
from baseline.native_dna import evaluate_base_retrieval, extract_native_codes
from val_split import carve_val_indices
from dna_utils.bio_constraints import is_valid_batch, project_to_valid
''' + _FILES
T1 = _TREE % (DEV, "audit = runpy.run_path(os.path.join(T, 'native', 'native_select_audit.py'), run_name='not_trace'); audit['load_driver']()")
T2 = _TREE % (OFF, "")
T3 = r'''
import json, os, runpy, sys
sys.path.insert(0, %r)
ns = runpy.run_path(os.path.join(%r, 'not_argv.py'), run_name='not_trace')
ns['stage1_argv']('bee2021', 'Flickr25k', 43, '/nonexistent/stage1')
ns['refit_argv']('bee2021', 'Flickr25k', 43, 9, '/nonexistent/refit')
''' % (NOT, NOT) + _FILES
T4 = r'''
import json, os, runpy, sys
sys.path.insert(0, %r)
ns = runpy.run_path(os.path.join(%r, 'not_reuse_check.py'), run_name='not_trace')
ns['not_argv'].load_driver(ns['DEV'], 'not_reuse_driver_dev')
''' % (NOT, NOT) + _FILES
T5 = r'''
import json, os, runpy, sys, importlib.util
sys.path.insert(0, %r)
ns = runpy.run_path(os.path.join(%r, 'not_bind_endpoint.py'), run_name='not_trace')
ns['not_argv'].load_driver(ns['OFF'], 'not_bind_driver_off')
import torch
spec = importlib.util.spec_from_file_location('not_bind_trainer_off', ns['TRAINER'])
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
''' % (NOT, NOT) + _FILES


def _trace(code, cwd):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", GDNA_NATIVE_DNA_BASES="15")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, "-B", "-W", "ignore", "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-3000:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def _sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            d.update(c)
    return d.hexdigest()


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(NOT, "NOT_EXEC_MANIFEST.json")
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; not overwritten")
    traces = {"T1 dev stage-1 trainer / driver / audit": (T1, DEV), "T2 off_dev refit trainer / driver": (T2, OFF),
              "T3 not_argv": (T3, NOT), "T4 not_reuse_check": (T4, NOT), "T5 not_bind_endpoint": (T5, NOT)}
    roles = {}
    for label, (code, cwd) in traces.items():
        loaded = _trace(code, cwd)
        bad = [p for p in loaded if p.startswith(FOREIGN)]
        if bad:
            raise RuntimeError(f"{label} loaded foreign modules: {bad}")
        mine = [p for p in loaded if p.startswith((DEV + "/", OFF + "/", TD + "/"))]
        if any("/tests/" in p for p in mine):
            raise RuntimeError(f"{label} imported a test file")
        for p in mine:
            roles.setdefault(p, f"imported: {label}")
    explicit = {
        os.path.join(NOT, "run_not_lanes.sh"): "lane script",
        os.path.join(NOT, "not_run_traced.py"): "entry wrapper of every Python step (loaded modules + official-list / /data opens)",
        os.path.join(NOT, "not_check_imports.py"): "import-record checker (run by the lane)",
        os.path.join(NOT, "not_argv.py"): "argv builder (the sealed driver's _training_command)",
        os.path.join(NOT, "not_reuse_check.py"): "entry script (seed-42 reuse verify)",
        os.path.join(NOT, "not_bind_endpoint.py"): "entry script (endpoint binding)",
        os.path.join(NOT, "S42_REUSE_20261203.json"): "input: seed-42 reuse record",
        os.path.join(DEV, "native", "verify_exec_manifest.py"): "manifest verifier (run by the lane)",
        os.path.join(DEV, "native", "native_select_audit.py"): "entry script (selection audit, seeds 43/44)",
        os.path.join(DEV, "scripts", "train_native_dna_baseline.py"): "entry script (trainer, stage 1)",
        os.path.join(DEV, "scripts", "run_native_dna_p0.py"): "driver module (dev)",
        os.path.join(OFF, "scripts", "train_native_dna_baseline.py"): "entry script (trainer, refit, --stop_before_test)",
        os.path.join(OFF, "scripts", "run_native_dna_p0.py"): "driver module (off_dev)",
        os.path.join(OFF, "EDIT_RECORD.json"): "input: off_dev edit record (hashed into every endpoint)",
        os.path.join(OFF, "COPY_MANIFEST.json"): "input: off_dev copy manifest (hashed into every endpoint)",
        os.path.join(DEV, "artifacts", "primo_yield_predictor.npz"): "input: frozen PRIMO predictor (bee2021)",
        WRAPPER: "tmux wrapper used by the launch command",
    }
    for c in CACHES:
        for n in ("meta.json", "image_ids.json", "visual_global.f16.npy"):
            explicit[os.path.join(c, n)] = "input: cache file read by the trainer"
    for p, role in explicit.items():
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        roles[p] = role
    files = [{"path": p, "sha256": _sha(p), "role": roles[p]} for p in sorted(roles)]
    import importlib.metadata as md
    man = {"created": time.strftime("%F %T %Z"),
           "rule": "every file the NOT lane executes or reads as a pinned input; import sets traced per entry process "
                   "(stageNOT/build_not_exec_manifest.py); run_not_lanes.sh verifies at lane start and end",
           "builder_sha256": _sha(os.path.abspath(__file__)), "interpreter": PY,
           "runtime_versions_recorded_not_verified": {n: md.version(n) for n in ("torch", "numpy", "pandas")},
           "n_files": len(files), "files": files}
    with open(out, "x") as f:
        json.dump(man, f, indent=1)
    print(f"wrote {out} files={len(files)} sha256={_sha(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
