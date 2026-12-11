"""(2026-12-03, RO seed expansion) 3-seed summary of CPD + RO (CPDXBRO vs CPDXB). Reads only three verdict records; recomputes nothing:
  s42: stageRO/score/out/RO_VERDICT_CPDXB.json (the existing s42 scoring, kept as it is; its sha is pinned at PIN time)
  s43 / s44: score_seeds/out/RO_VERDICT_CPDXB_s43.json / _s44.json (ro_seed_verdict.py)
Per endpoint (P and L, separately) and seed: the BINDING (R2) verdict of that seed -- seed-expansion candidate yes / no and the datasets met
(COCO, NUS; Flickr is not evaluable under R2) -- with R1 shown as descriptive sensitivity only.
Summary rule across the 3 seeds: NOT chosen here. Two candidate rules from existing pre-registered practice are written side by side:
  "3of3"  the binding verdict is "seed-expansion candidate" in all three seeds (the up3 / 3-of-3-seeds consistency rule of
          PREREGISTRATION_TCX / T2CT section 5 and PREREGISTRATION_CS section 6)
  "2of3"  in at least two of the three seeds (the same majority form as the per-seed 2-of-3-datasets rule)
  "PERSEED" no summary rule: the per-seed verdicts are the reading (both rule readings still shown as descriptive)
BINDING_SUMMARY below is set by supervision BEFORE any seed value is read (make_roscore_seed_pins.py refuses to pin while it is
"UNDESIGNATED", so the scoring cannot start before the decision); "UNDESIGNATED" / "PERSEED" headlines say per-seed reading only. No pooled test, no
pooled estimate, no seed is dropped or selected. Not adoption.
Usage: ro_seed_summary.py --s42 V42.json --s43 V43.json --s44 V44.json --out OUT.json   (writes OUT.json and OUT.md once)"""
import sys
sys.dont_write_bytecode = True     # the runner starts this tool with -I, which ignores PYTHONDONTWRITEBYTECODE
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

BINDING_SUMMARY = "3of3"                  # one of "UNDESIGNATED", "PERSEED", "3of3", "2of3"; designated by supervision 2026-12-03 (f6),
# before any seed value was read: 3of3 = each of s42 / s43 / s44 meets the existing binding R2 rule at the same endpoint; L = e059 is
# the reported endpoint, P secondary; the 2of3 reading and R1 are descriptive only.
RULES = {"3of3": 3, "2of3": 2}
BASE, ARM = "CPDXB", "RO"
DATASETS = ("coco", "nus", "flickr")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_verdict(v, seed):
    """the verdict of the right base / seed / reading; s42's record predates the seed key (it must be absent there)."""
    if v.get("schema") != "ro_verdict/1" or v.get("base") != BASE or v.get("binding_reading") != "R2":
        raise ValueError(f"s{seed}: not a CPDXB verdict with binding reading R2")
    if (v.get("seed") if seed != 42 else v.get("seed", 42)) != seed:
        raise ValueError(f"s{seed}: verdict of another seed ({v.get('seed')!r})")
    for X in ("P", "L"):
        b = v["arms"][ARM][X]["binding"]
        if b.get("reading") != "R2" or not isinstance(b.get("seed_expansion_candidate"), bool):
            raise ValueError(f"s{seed} {X}: binding record malformed")


def summarise(verdicts, rule=BINDING_SUMMARY):
    """verdicts: {42: v, 43: v, 44: v}. Returns the summary record."""
    if rule not in ("UNDESIGNATED", "PERSEED", *RULES):
        raise ValueError(f"unknown summary rule {rule!r}")
    if sorted(verdicts) != [42, 43, 44]:
        raise ValueError(f"need seeds 42 / 43 / 44, got {sorted(verdicts)}")
    for s, v in verdicts.items():
        check_verdict(v, s)
    out = {"schema": "ro_seed_summary/1", "arm": BASE + ARM, "base": BASE, "binding_summary_rule": rule,
           "rules": {"3of3": "binding verdict candidate in all 3 seeds", "2of3": "binding verdict candidate in >= 2 of 3 seeds"},
           "endpoints": {}}
    for X in ("P", "L"):
        per = {}
        for s in (42, 43, 44):
            r = verdicts[s]["arms"][ARM][X]
            per[f"s{s}"] = {"binding_R2": {"seed_expansion_candidate": r["binding"]["seed_expansion_candidate"],
                                           "n_datasets_met": r["binding"]["n_datasets_met"],
                                           "datasets_met": {ds: r["datasets"][ds]["R2"]["met"] for ds in DATASETS}},
                            "R1_sensitivity_only": {"seed_expansion_candidate": r["R1"]["seed_expansion_candidate"],
                                                    "n_datasets_met": r["R1"]["n_datasets_met"]}}
        n = sum(per[f"s{s}"]["binding_R2"]["seed_expansion_candidate"] for s in (42, 43, 44))
        readings = {k: {"n_seeds_candidate": n, "met": n >= need} for k, need in RULES.items()}
        e = {"per_seed": per, "n_seeds_candidate_binding": n, "rule_readings": readings}
        if rule in ("UNDESIGNATED", "PERSEED"):
            e["headline"] = (f"{n}/3 seeds are seed-expansion candidates under the binding R2 reading; per-seed reading only "
                             + ("(no 3-seed summary rule, as designated before the run)" if rule == "PERSEED"
                                else "(NO summary rule was designated before the run)"))
        else:
            e["headline"] = (f"3-seed summary ({rule}, designated before the run): {'met' if readings[rule]['met'] else 'not met'} "
                             f"({n}/3 seeds candidate under R2)")
        out["endpoints"][X] = e
    out["scope"] = ("Per-seed verdicts are not pooled; there is no pooled test or estimate. P and L are read separately. R1 is descriptive "
                    "sensitivity only. A met summary rule is not adoption and not universal improvement; seeds 42-44 are the only seeds. "
                    "The query bootstrap inside each seed is not training-seed uncertainty.")
    return out


def render(s):
    L = [f"# CPD + RO 3-seed summary ({s['arm']} vs {s['base']}; validation)", "",
         f"Summary rule: {s['binding_summary_rule']} (rules: 3of3 = candidate in all 3 seeds; 2of3 = in >= 2 of 3). Binding per-seed reading: R2.",
         "", "| endpoint | s42 (R2) | s43 (R2) | s44 (R2) | 3of3 | 2of3 | headline |", "|---|---|---|---|---|---|---|"]
    for X, e in s["endpoints"].items():
        c = lambda k: ("candidate" if e["per_seed"][k]["binding_R2"]["seed_expansion_candidate"] else "not") + \
            f" ({e['per_seed'][k]['binding_R2']['n_datasets_met']}/3)"  # noqa: E731
        r = e["rule_readings"]
        L.append(f"| {X} | {c('s42')} | {c('s43')} | {c('s44')} | {'met' if r['3of3']['met'] else 'not met'} | "
                 f"{'met' if r['2of3']['met'] else 'not met'} | {e['headline']} |")
    L += ["", s["scope"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("s42", "s43", "s44", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    md = os.path.splitext(a.out)[0] + ".md"
    if os.path.exists(a.out) or os.path.exists(md):
        print("[ro-seed-summary] output exists; refusing", file=sys.stderr)
        return 2
    try:
        V = {42: json.load(open(a.s42)), 43: json.load(open(a.s43)), 44: json.load(open(a.s44))}
        s = summarise(V)
        s["inputs"] = {f"s{k}": [os.path.abspath(p), sha(p)] for k, p in ((42, a.s42), (43, a.s43), (44, a.s44))}
        text = render(s)
    except (OSError, KeyError, ValueError) as ex:
        print(f"[ro-seed-summary] refused: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1
    with open(a.out, "x") as f:
        json.dump(s, f, indent=1)
    with open(md, "x") as f:
        f.write(text)
    print(f"[ro-seed-summary] -> {a.out} (rule {s['binding_summary_rule']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
