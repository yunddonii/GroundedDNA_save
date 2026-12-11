"""stageWD/make_pins_wd.py -- write the pin file the production launcher verifies before it starts.

  python make_pins_wd.py --manifest manifest.json --batches_dir batches --out PINS_WD.json

Pinned: the stageWD tools (wdiag.py, fidelity_harness.py, run_harness.sh, run_production.py), the shared-tree source files the
measurement imports, the manifest, the three batch files, the two fidelity comparison outputs (which must say pass and name the
pinned wdiag.py), and the expected checkpoint set (arm, dataset, epoch) taken from the manifest. Refuses to overwrite.
"""
import argparse
import glob
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WT = "/home/yschoi/gdna_textdiag"
TOOLS = ["wdiag.py", "fidelity_harness.py", "run_harness.sh", "run_production.py"]
CORE = ["model_siglip2.py", "loss_siglip2.py", "train_siglip2.py", "config.py", "dataloaders.py", "val_split.py",
        "scripts/regen_viz_routing.py"]
CORE_GLOBS = ["models/*.py", "dna_utils/*.py"]
FIDELITY = ["out/fidelity_cpd_flickr_e004_followup.json", "out/fidelity_cpd_coco_e044_followup.json"]   # re-checks with the follow-up wdiag.py


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--batches_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fidelity_dir", default=HERE)
    a = ap.parse_args()
    if os.path.lexists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    src = {f"stageWD/{t}": sha256(os.path.join(HERE, t)) for t in TOOLS}
    core = list(CORE) + sorted(os.path.relpath(p, WT) for g in CORE_GLOBS for p in glob.glob(os.path.join(WT, g)))
    src.update({f"WT/{c}": sha256(os.path.join(WT, c)) for c in core})
    man = json.load(open(a.manifest))
    expected = [[it["arm"], it["dataset"], int(it["epoch"])] for it in man["items"]]
    fid = {}
    for f in FIDELITY:
        p = os.path.join(a.fidelity_dir, f)
        r = json.load(open(p))
        assert r["pass"] is True and r["tool_sha256"] == src["stageWD/wdiag.py"], f"{f}: pass {r['pass']}, tool {r['tool_sha256'][:16]}"
        fid[os.path.abspath(p)] = sha256(p)
    pins = {"sources": {k: v for k, v in sorted(src.items())},
            "source_paths": {"stageWD/": HERE + "/", "WT/": WT + "/"},
            "manifest": {"path": os.path.abspath(a.manifest), "sha256": sha256(a.manifest)},
            "batches": {os.path.basename(p)[:-5]: {"path": os.path.abspath(p), "sha256": sha256(p)}
                        for p in sorted(glob.glob(os.path.join(a.batches_dir, "*.json")))},
            "fidelity_outputs": fid,
            "expected_items": expected}
    with open(a.out, "w") as f:
        json.dump(pins, f, indent=1, allow_nan=False)
    print(f"pins: {len(pins['sources'])} sources, manifest {pins['manifest']['sha256'][:16]}, {len(expected)} expected items -> {a.out}")


if __name__ == "__main__":
    main()
