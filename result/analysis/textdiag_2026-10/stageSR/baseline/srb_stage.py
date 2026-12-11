"""SRB-s42 stage completion records (supervision 22:51 §5). A TECHNICAL completion check only -- not a scientific gate
(no requirement that OH bit differences be 0 or that any comparison be won).

  record --stage anchor|regress|extract14 --dir D --pins PINS [--features_sha SHA]
      Written only after every step and output cap of the stage passed (the runner calls it last). Verifies the stage's
      outputs and links them: each npz to its sidecar's npz_sha256, the anchor json to the npz it compared, every
      extraction's method / role to the exact roster and its features_sha256 to the pilot's; regress must be PASS; no
      unexpected npz. Writes D/COMPLETE.json = {stage, pins_sha256, outputs {file: sha256}, roster, features_sha256}.
  check --need anchor,regress[,extract14] --out-root OUT --pins PINS [--print features|roster]
      Every needed COMPLETE.json must exist, carry the CURRENT pins sha256 (an older record is stale), and every output
      it lists must still hash to the recorded value; extract14's roster must be exact and its directory must hold no
      other npz; regress must be PASS. Prints the pilot feature sha256 or the 15-row score roster on request.
Exit codes: 0 ok, 1 refused (message on stderr).
"""
import argparse
import hashlib
import json
import os
import sys

ROSTER14 = ["cibhash_estar", "cibhash_final", "cimon_estar", "cimon_final", "mls3rduh_estar", "greedyhash_estar",
            "bihalf_estar", "bihalf_final", "oh_estar", "sdc_paper_estar", "sdc_paper_final", "hhch_estar", "hhch_final",
            "crovca_estar"]
PILOT = "oh_final"
REQUIRED_OUTPUTS = {
    "anchor": {PILOT + ".npz", PILOT + ".json", "anchor_oh_e199.json"},
    "regress": {"regress_current_s42.json"},
    "extract14": {f"{n}.{x}" for n in ROSTER14 for x in ("npz", "json")},
}


class StageError(RuntimeError):
    pass


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(path):
    with open(path) as f:
        return json.load(f)


def linked_extraction(d, name, features_sha=None):
    npz, side = os.path.join(d, name + ".npz"), os.path.join(d, name + ".json")
    if not (os.path.isfile(npz) and os.path.isfile(side)):
        raise StageError(f"{name}: npz or sidecar missing")
    s = jload(side)
    h = sha(npz)
    if s.get("npz_sha256") != h:
        raise StageError(f"{name}: npz sha256 != sidecar npz_sha256")
    m, r = name.rsplit("_", 1)
    if s.get("method") != m or s.get("role") != r:
        raise StageError(f"{name}: sidecar method/role {s.get('method')}/{s.get('role')} != {m}/{r}")
    if features_sha is not None and s.get("features_sha256") != features_sha:
        raise StageError(f"{name}: features_sha256 differs from the pilot's")
    return {name + ".npz": h, name + ".json": sha(side)}, s


def record(stage, d, pins, features_sha=None):
    outs, extra = {}, {}
    if stage == "anchor":
        o, s = linked_extraction(d, PILOT)
        a = os.path.join(d, "anchor_oh_e199.json")
        if not os.path.isfile(a):
            raise StageError("anchor json missing")
        if (jload(a).get("inputs", {}).get("new") or {}).get("sha256") != o[PILOT + ".npz"]:
            raise StageError("anchor json did not compare this oh_final.npz")
        if not s.get("features_sha256"):
            raise StageError("pilot sidecar lacks features_sha256")
        outs = {**o, "anchor_oh_e199.json": sha(a)}
        extra["features_sha256"] = s["features_sha256"]
    elif stage == "regress":
        r = os.path.join(d, "regress_current_s42.json")
        if not os.path.isfile(r) or jload(r).get("pass") is not True:
            raise StageError("regress output missing or not PASS")
        outs = {"regress_current_s42.json": sha(r)}
        extra["pass"] = True
    elif stage == "extract14":
        if not features_sha:
            raise StageError("extract14 record needs the pilot features_sha256")
        present = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npz"))
        if present != sorted(ROSTER14):
            raise StageError(f"extract14 directory holds {present}, expected exactly the 14-row roster")
        for name in ROSTER14:
            o, _ = linked_extraction(d, name, features_sha)
            outs.update(o)
        extra["roster"] = list(ROSTER14)
        extra["features_sha256"] = features_sha
    else:
        raise StageError(f"unknown stage {stage}")
    if set(outs) != REQUIRED_OUTPUTS[stage]:
        raise StageError(f"{stage}: recorded outputs {sorted(outs)} != the required set")
    rec = {"stage": stage, "pins_sha256": sha(pins), "outputs": outs, **extra,
           "note": "technical completion record; not a scientific gate"}
    tmp = os.path.join(d, "COMPLETE.json.tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, os.path.join(d, "COMPLETE.json"))
    return rec


def check(need, out_root, pins):
    cur = sha(pins)
    recs = {}
    for stage in need:
        d = os.path.join(out_root, stage)
        p = os.path.join(d, "COMPLETE.json")
        if not os.path.isfile(p):
            raise StageError(f"{stage}: no completion record")
        rec = jload(p)
        if rec.get("stage") != stage:
            raise StageError(f"{stage}: record names stage {rec.get('stage')}")
        if rec.get("pins_sha256") != cur:
            raise StageError(f"{stage}: stale completion record (pins changed since)")
        outs = rec.get("outputs")
        if not isinstance(outs, dict) or set(outs) != REQUIRED_OUTPUTS[stage]:
            raise StageError(f"{stage}: record outputs are missing / empty / not exactly the required set")
        for f, h in outs.items():
            fp = os.path.join(d, f)
            if not os.path.isfile(fp) or sha(fp) != h:
                raise StageError(f"{stage}: output {f} missing or changed since the record")
        if stage == "regress" and rec.get("pass") is not True:
            raise StageError("regress record is not PASS")
        if stage == "extract14":
            present = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npz"))
            if rec.get("roster") != ROSTER14 or present != sorted(ROSTER14):
                raise StageError("extract14 roster / directory is not exactly the 14-row roster")
        recs[stage] = rec
    if "anchor" in recs and "extract14" in recs and recs["anchor"]["features_sha256"] != recs["extract14"]["features_sha256"]:
        raise StageError("extract14 used another feature identity than the pilot")
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("record")
    r.add_argument("--stage", required=True)
    r.add_argument("--dir", required=True)
    r.add_argument("--pins", required=True)
    r.add_argument("--features_sha", default=None)
    c = sp.add_parser("check")
    c.add_argument("--need", required=True)
    c.add_argument("--out-root", required=True)
    c.add_argument("--pins", required=True)
    c.add_argument("--print", dest="what", default=None, choices=("features", "roster"))
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record":
            record(a.stage, a.dir, a.pins, a.features_sha)
        else:
            recs = check(a.need.split(","), a.out_root, a.pins)
            if a.what == "features":
                print(recs["anchor"]["features_sha256"])
            elif a.what == "roster":
                print(" ".join([PILOT] + recs["extract14"]["roster"]))
    except (StageError, OSError, ValueError) as e:
        print(f"[srb-stage] refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
