"""S4 (audit_WD_results_SR_identity_BB_control_20261125 section 3): build PINS_SR.json, the frozen file set the SR
extraction runs on. Loads no model and no checkpoint.

sources (absolute real paths -> sha256):
  wd_shared   the worktree shared-source list of stageWD/PINS_WD.json (current hash must equal the WD pin; a mismatch
              aborts the build -- it would mean the shared tree changed since the W diagnosis was pinned)
  traced      every module file outside the Python environment imported when sr_codes.py's import statements run
              under the REAL stageRA/postbio_score.py --mode BIOG wrapper (dummy scorer, no checkpoint). This includes
              MAIN-tree files: scripts/slot_role_probe.py prepends /home/yschoi/GroundedDNA, so evaluation_siglip2 and
              val_split resolve there (as they did for the stored offline_mideval references).
  runtime     files loaded only while running: the MAIN-tree scripts/regen_viz_routing.py (parse_args_txt imports it
              at call time) and the worktree dna_utils/args_txt_sign.py (loaded by file path, never in sys.modules).
              Any other lazily imported module is caught after extraction: sr_codes records every imported module
              file with its hash and v4_check.py fails on one that is not pinned with the same hash.
  sr_tools    stageSR tools, lexicons, this builder, the helper sr_preflight.py and the launcher run_sr_extract.sh
data: the small cache files and setting1 train.txt the 21 runs read (meta.json, image_ids.json, opt_train_rows.npy,
      train_all_rows.npy, has_text.bool.npy of every cache named in the runs' args.txt).
launcher_sha256 / helper_sha256: the launcher and the helper verify their own running file against these.
Usage: build_sr_pins.py --out PINS_SR.json
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.dirname(HERE)
WT = "/home/yschoi/gdna_textdiag"
MAIN = "/home/yschoi/GroundedDNA"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
POSTBIO = os.path.join(TD, "stageRA", "postbio_score.py")
SR_TOOLS = ["sr_codes.py", "sr_score.py", "sr_metrics.py", "sr_axes.py", "sr_data.py", "sr_text.py", "v4_check.py",
            "sr_preflight.py", "build_extract_manifest.py", "build_sr_pins.py", "run_sr_extract.sh",
            "lexicon_action.txt", "lexicon_place.txt"]
RUNTIME = [os.path.join(MAIN, "scripts", "regen_viz_routing.py"), os.path.join(WT, "dna_utils", "args_txt_sign.py")]
TRACE_SCORER = '''import json, os, sys
sys.path.insert(0, os.environ["SR_HERE"])
import sr_codes  # noqa: F401
WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np  # noqa: F401
import torch  # noqa: F401
import model_siglip2 as MS  # noqa: F401
import dataloaders as DL  # noqa: F401
import train_siglip2 as TR  # noqa: F401
import extraction_siglip2 as EX  # noqa: F401
from dna_utils.runtime_state import apply_inference_epoch  # noqa: F401
from slot_role_probe import parse_args_txt  # noqa: F401
from evaluation_siglip2 import resolve_map_at_r, evaluate_retrieval  # noqa: F401
from torch.utils.data import Subset  # noqa: F401
from val_split import carve_val_indices, get_train_labels  # noqa: F401
out = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)})
print("TRACE " + json.dumps(out))
'''
DATA_FILES = ["meta.json", "image_ids.json", "opt_train_rows.npy", "train_all_rows.npy", "has_text.bool.npy"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def keep(path):
    return os.path.isfile(path) and not path.startswith(("/home/yschoi/.conda/", "/usr/", "/tmp/"))


def trace():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as t:
        p = os.path.join(t, "trace_scorer.py")
        open(p, "w").write(TRACE_SCORER)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(SR_HERE=HERE, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", GDNA_NUM_SEMANTIC_PARTS="5")
        r = subprocess.run([PY, POSTBIO, "--mode", "BIOG", "--", p], capture_output=True, text=True, env=env, cwd=t,
                           timeout=900)
    lines = [x for x in r.stdout.splitlines() if x.startswith("TRACE ")]
    assert r.returncode == 3 and lines, (r.returncode, r.stdout[-1500:], r.stderr[-1500:])   # 3 = no deployment forward
    return sorted(f for f in json.loads(lines[0][6:]) if keep(f))


def run_caches():
    sys.path.insert(0, HERE)
    import build_extract_manifest as BM
    caches, splits = set(), set()
    for arm, per in BM.TAGS.items():
        for ds, tag in per.items():
            for s in BM.SEEDS[arm]:
                m = BM.rdir(tag.format(s=s))
                assert len(m) == 1, (arm, ds, s, m)
                txt = open(os.path.join(m[0], "epoch_ckpt", BM.EPOCH[ds], "args.txt")).read()
                c = re.search(r"^siglip2_feature_cache_dir-+(\S+)$", txt, flags=re.M)
                d = re.search(r"^dataset_dir-+(\S+)$", txt, flags=re.M)
                assert c, (arm, ds, s)
                caches.add(c.group(1))
                splits.add((d.group(1) if d else "dataset", BM.DSNAME[ds]))
    return sorted(caches), sorted(splits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    wd = json.load(open(os.path.join(TD, "stageWD", "PINS_WD.json")))["sources"]
    groups, sources, mism = {}, {}, []
    groups["wd_shared"] = []
    for k, h in sorted(wd.items()):
        if not k.startswith("WT/"):
            continue
        p = os.path.realpath(os.path.join(WT, k[3:]))
        cur = sha(p)
        if cur != h:
            mism.append(p)
        sources[p] = cur
        groups["wd_shared"].append(p)
    if mism:
        sys.exit(f"shared source differs from PINS_WD: {mism}")
    groups["traced"] = trace()
    groups["runtime"] = [os.path.realpath(p) for p in RUNTIME]
    groups["sr_tools"] = [os.path.join(HERE, f) for f in SR_TOOLS]
    for g in ("traced", "runtime", "sr_tools"):
        for p in groups[g]:
            sources[p] = sha(p)
    caches, splits = run_caches()
    data = {}
    for c in caches:
        for f in DATA_FILES:
            p = os.path.join(c, f)
            if os.path.exists(p):
                data[os.path.realpath(p)] = sha(p)
    for ddir, dname in splits:
        root = ddir if os.path.isabs(ddir) else os.path.join(MAIN, ddir)
        p = os.path.join(root, dname, "setting1", "train.txt")
        data[os.path.realpath(p)] = sha(p)
    pins = {"sources": dict(sorted(sources.items())), "data": dict(sorted(data.items())), "groups": groups,
            "launcher_sha256": sources[os.path.join(HERE, "run_sr_extract.sh")],
            "helper_sha256": sources[os.path.join(HERE, "sr_preflight.py")],
            "pins_wd_sha256": sha(os.path.join(TD, "stageWD", "PINS_WD.json")),
            "n_sources": len(sources), "n_data": len(data), "caches": caches}
    json.dump(pins, open(a.out, "w"), indent=1)
    print(json.dumps({"n_sources": len(sources), "n_data": len(data),
                      "groups": {g: len(v) for g, v in groups.items()},
                      "main_tree_files": [p for p in sources if p.startswith(MAIN + "/")]}))


if __name__ == "__main__":
    main()
