"""(2026-11-29, T2CT T2 cells; PREREGISTRATION_T2CT 74d5679a §2-§3) base manifests for the two T2 arms. Files only; reads the base runs'
args.txt / log.csv / P and L checkpoints (+ runtime sidecars) and hashes them. No model, no data, no official split file.

  CURT2 (CUR-T2 = CUR-B + --codon_input_mix top2_weighted): base = the 9 CUR-B runs of 11-29, taken from out/curb/CURB_OK.json run_dirs
        (CURB_OK bytes fixed; pass true; all 9 G-nest entries PASS). Expected args difference: codon_input_mix top1 -> top2_weighted only.
  CPDT2 (CPD-T2 = TCX BASE XB + the flag): base = the 9 TCX BASE N59 runs of 11-28 = CPD-B, taken from manifests/GREUSE_MANIFEST.json
        (bytes fixed). Expected args difference: the new key codon_input_mix = top2_weighted only (the XB args predate the flag).
  The two bases are never mixed: each manifest names one arm and one base record.

  build_t2_base_manifest.py --arm CURT2|CPDT2 --out manifests/T2_BASE_MANIFEST_<ARM>.json     (refuses an existing OUT)"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = {"coco": 44, "nus": 9, "flickr": 9}
L = 59
SEEDS = (42, 43, 44)
CKPT_EPOCHS = list(range(4, L + 1, 5))
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
CURB_OK = os.path.join(HERE, "out", "curb", "CURB_OK.json")
CURB_OK_SHA = "8ce7da4b488e029258233b7e0900fda0ca7496217bc1f6e1979507bfbec7ac39"
GREUSE = os.path.join(HERE, "manifests", "GREUSE_MANIFEST.json")
GREUSE_SHA = "18f533c4d7b8e9a38bf6218e3869997939f04d395cc78ee4465383f80a3e6ff1"
ARMS = {
    "CURT2": {"base": "CURB", "base_kind": "CUR-B, 11-29 (this tree, flag omitted = top1, stop 59)",
              "changed": {"codon_input_mix": ["top1", "top2_weighted"]}, "new": {},
              "base_values": {"codon_input_mix": "top1", "routing_plan_detach_pool": "False"}, "base_absent": []},
    "CPDT2": {"base": "CPDXB", "base_kind": "CPD-B = TCX BASE XB N59, 11-28 (reused; G-reuse)",
              "changed": {}, "new": {"codon_input_mix": "top2_weighted"},
              "base_values": {"routing_plan_detach_pool": "True"}, "base_absent": ["codon_input_mix"]},
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag(ds, arm, s):
    return f"td1_{ds}_{RECIPE[ds]}{arm}_N{L}_s{s}"


def base_runs(arm):
    if arm == "CURT2":
        assert sha(CURB_OK) == CURB_OK_SHA, "CURB_OK.json is not the recorded file"
        rec = json.load(open(CURB_OK))
        assert rec["pass"] is True and len(rec["entries"]) == 9 and all(v == "PASS" for v in rec["entries"].values())
        runs = {}
        for d in rec["run_dirs"]:
            for ds in P:
                for s in SEEDS:
                    if os.path.basename(d).endswith("_" + tag(ds, "CURB", s) + "+bs+64+e+60+proj_lr+0.001"):
                        runs[(ds, s)] = d
        return runs, [CURB_OK, sha(CURB_OK)]
    g = sha(GREUSE)
    assert g == GREUSE_SHA, "GREUSE_MANIFEST.json is not the recorded file"
    m = json.load(open(GREUSE))
    assert m.get("complete") is True and not m.get("missing")
    runs = {(e["dataset"], e["seed"]): e["run"] for e in m["entries"]}
    for e in m["entries"]:
        assert e["cpdb_tag"] == tag(e["dataset"], "CPDXB", e["seed"]), e["cpdb_tag"]
    return runs, [GREUSE, g]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    rule = ARMS[a.arm]
    runs, record = base_runs(a.arm)
    assert sorted(runs) == sorted((ds, s) for ds in P for s in SEEDS), sorted(runs)
    ents, missing = [], []
    for ds in ("coco", "nus", "flickr"):
        for s in SEEDS:
            d = runs[(ds, s)]
            rels = ["args.txt", "log.csv"] + [f"epoch_ckpt/e{e:03d}/model_state_dict.pth{x}" for e in (P[ds], L) for x in ("", ".runtime.json")]
            files = {}
            for rel in rels:
                p = os.path.join(d, rel)
                ex = os.path.isfile(p)
                files[rel] = {"path": p, "sha256": sha(p) if ex else None, "exists": ex}
                if not ex:
                    missing.append(p)
            ents.append({"arm": a.arm, "dataset": ds, "seed": s, "t2_tag": tag(ds, a.arm, s), "base_tag": tag(ds, rule["base"], s),
                         "P": P[ds], "L": L, "ckpt_epochs": CKPT_EPOCHS, "base_run": d,
                         "expect": {"random_seed": str(s), "val_split_seed": "42", "stop_after_epoch": str(L), "codon_input_mix": "top2_weighted"},
                         "changed": rule["changed"], "expected_new_keys": rule["new"], "base_values": rule["base_values"],
                         "base_absent": rule["base_absent"], "files": files})
    m = {"version": 1, "arm": a.arm, "base_kind": rule["base_kind"], "base_record": record, "complete": not missing, "missing": missing,
         "rule": "T2 args = base args except save paths / date / tag, plus exactly the arm's changed / new keys; log = base header + the 32 "
                 "codon_mix columns, epochs 0..59; checkpoints e004..e059 with sidecars; P and L keys / shapes / dtypes = the base",
         "entries": ents}
    json.dump(m, open(a.out, "x"), indent=1)
    print(f"wrote {a.out}: {len(ents)} entries, complete {m['complete']}, base record {record[1][:8]}")
    return 0 if m["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
