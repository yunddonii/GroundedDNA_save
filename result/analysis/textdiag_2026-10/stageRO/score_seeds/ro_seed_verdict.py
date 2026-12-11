"""(RO seed expansion; copy of stageRO/score/ro_verdict.py 9718bda3, diff ro_seed_verdict_vs_ro_verdict.diff: arm RO only, one
verdict per seed (--seed 43 / 44) from the tables RO_TABLE_<base>_s<seed>_<ds>_e<ep>.json, and every table must carry that seed.
The R2-binding rule, the 2-of-3 rule and the wording are unchanged.)
RO / TSOT verdict for ONE base (stageRO/DESIGN_RO_TSOT.md "Verdict" + Amendment 1 item 5). Reads the six ro_table JSONs of the base
(3 datasets x endpoints P and L); recomputes no score. The two arms are judged separately, P and L separately, the two bases in separate
invocations (never pooled).
Per arm x endpoint: per dataset the table's "dataset met" (primary AND every applicable guard; NA = not met). "seed-expansion candidate"
iff met on >= 2 of the 3 datasets. Flickr SR axes are provisional, so two readings are always written side by side: R2 (provisional
Flickr SR guards not evaluable -> Flickr not met, so a candidate needs COCO AND NUS) is BINDING -- fixed by supervision before any arm metric
(audit_RO_TSOT_score_package_20261203.txt, sha256 882917ee); R1 (provisional Flickr SR guards evaluated as computed) is descriptive
sensitivity only. Under R2 Flickr is not evaluable for the semantic verdict; that is not evidence that the intervention worsened it.
Wording: "seed-expansion candidate" is not adoption, not a claim that every dataset improved, and not universal improvement; "not a
seed-expansion candidate" otherwise. A missing table refuses the verdict (the runner calls this only when all three streams of the base
ended 0; otherwise the base is NOT ESTABLISHED).
Usage: ro_verdict.py --tables DIR --base NAME --out OUT.json   (writes OUT.json and OUT.md once)"""
import sys
sys.dont_write_bytecode = True     # the runner starts this tool with -I, which ignores PYTHONDONTWRITEBYTECODE
import argparse
import json
import os

DATASETS = ("coco", "nus", "flickr")
EPOCHS = {"coco": {"P": 44, "L": 59}, "nus": {"P": 9, "L": 59}, "flickr": {"P": 9, "L": 59}}
ARM_TYPES = ("RO",)
NEED = 2
BINDING = "R2"          # supervision decision before any arm metric (audit_RO_TSOT_score_package_20261203.txt 882917ee); not a CLI choice


def judge(tables, base, seed=None):
    """tables: {(ds, 'P'|'L'): table JSON}. Returns the verdict record."""
    out = {"schema": "ro_verdict/1", "base": base, "rule": f"candidate iff dataset met on >= {NEED} of 3 (per arm x endpoint)",
           "seed": seed, "binding_reading": BINDING, "readings": {"R2": "BINDING: provisional Flickr SR guards not evaluable (Flickr not met)",
                                                     "R1": "descriptive sensitivity only: provisional Flickr SR guards evaluated"}, "arms": {}}
    for at in ARM_TYPES:
        out["arms"][at] = {}
        for X in ("P", "L"):
            row = {"datasets": {}}
            for r in ("R1", "R2"):
                met = []
                for ds in DATASETS:
                    t = tables[(ds, X)]
                    if t.get("base") != base or t.get("dataset") != ds or t.get("epoch") != EPOCHS[ds][X] or t.get("seed") != seed:
                        raise ValueError(f"table {ds} {X} belongs to another base / dataset / endpoint / seed")
                    it = t["arms"][at]
                    v = it[f"dataset_met_{r}"]
                    if not isinstance(v, bool):
                        raise ValueError(f"{ds} {X} {at}: dataset_met_{r} not boolean")
                    row["datasets"].setdefault(ds, {})[r] = {"met": v, "failed": it[f"failed_{r}"]}
                    met.append(v)
                n = sum(met)
                row[r] = {"n_datasets_met": n, "seed_expansion_candidate": n >= NEED,
                          "label": ("seed-expansion candidate" if n >= NEED else "not a seed-expansion candidate")}
            row["binding"] = {"reading": BINDING, **row[BINDING]}
            out["arms"][at][X] = row
    out["scope"] = ("A seed-expansion candidate is not adoption, not a claim that all datasets improved and not universal improvement. "
                    "RO and TSOT, and the two bases, are separate comparisons. Seeds 43 / 44 only by a later decision. Under the binding R2 "
                    "Flickr is not evaluable for the semantic verdict, which is not evidence that the intervention worsened it. Passing a "
                    "point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not "
                    "training-seed uncertainty. P(>= 1 shared label | d = 0) is a label-overlap proxy (unlabelled gallery items stay in its "
                    "denominator), not confirmed-negative precision.")
    return out


def render(v):
    L = [f"# RO verdict — base {v['base']} (seed {v['seed']}; validation)", "", v["rule"] + ". BINDING reading: R2 (Flickr SR guards not "
         "evaluable); R1 = descriptive sensitivity only.",
         "", "| arm | endpoint | coco | nus | flickr R2 | VERDICT (R2, binding) | flickr R1 | R1 (sensitivity only) |", "|---|---|---|---|---|---|---|---|"]
    for at, rows in v["arms"].items():
        for X, r in rows.items():
            d = r["datasets"]
            yn = lambda x: "met" if x else "not met"  # noqa: E731
            L.append(f"| {v['base']}{at} | {X} | {yn(d['coco']['R2']['met'])} | {yn(d['nus']['R2']['met'])} | {yn(d['flickr']['R2']['met'])} | "
                     f"{r['binding']['label']} ({r['binding']['n_datasets_met']}/3) | {yn(d['flickr']['R1']['met'])} | "
                     f"{r['R1']['label']} ({r['R1']['n_datasets_met']}/3) |")
    L += ["", v["scope"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", required=True, type=int, choices=(43, 44))
    a = ap.parse_args(argv)
    md = os.path.splitext(a.out)[0] + ".md"
    if os.path.exists(a.out) or os.path.exists(md):
        print("[ro-verdict] output exists; refusing", file=sys.stderr)
        return 2
    try:
        tables = {}
        for ds in DATASETS:
            for X, ep in EPOCHS[ds].items():
                tables[(ds, X)] = json.load(open(os.path.join(a.tables, f"RO_TABLE_{a.base}_s{a.seed}_{ds}_e{ep:03d}.json")))
        v = judge(tables, a.base, a.seed)
        text = render(v)
    except (OSError, KeyError, ValueError) as ex:
        print(f"[ro-verdict] refused: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1
    with open(a.out, "x") as f:
        json.dump(v, f, indent=1)
    with open(md, "x") as f:
        f.write(text)
    print(f"[ro-verdict] {a.base} s{a.seed} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
