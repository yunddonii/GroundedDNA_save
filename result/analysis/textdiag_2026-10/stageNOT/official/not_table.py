"""(2026-12-03, NOT official stage) Descriptive table: the native rows next to the stored 11-09 official rows. Nothing is selected, ranked,
tested or judged; no floor statement. Row order is fixed in advance: CURRENT text-ON, CURRENT text-OFF (only where the 11-09 record has it:
MSCOCO), the 9 pinned baselines (terminal_compare METHODS order), DNA24-15, PRIMO-15 (frozen-predictor length-transfer adaptation).
Every row: mAP@5000 per seed (42, 43, 44), mean, SD (sample, ddof 1, n = 3), database U/N and pair collision means, database N.
The 11-09 values are read from the stored records (manifest stored_1109, sha-bound); the native values from score_<DS>.json. A native row's
database N must equal the 11-09 record's (same population), else the table refuses (exit 3). Differences, where a reader forms them,
are absolute (+0.01 = +1 pp).
  not_table.py --manifest MAN.json --man-sha SHA --score-dir DIR --out-prefix PREFIX     (writes PREFIX.json and PREFIX.md, exclusive)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

DATASETS = ("MSCOCO", "NUSWIDE", "Flickr25k")
BASELINES = ("bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc-paper")
NATIVE = (("bee2018", "DNA24-15"), ("bee2021", "PRIMO-15 (length-transfer adaptation)"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def summarize(name, rows, source):
    by = {int(r["seed"]): r for r in rows}
    if sorted(by) != [42, 43, 44] or any(r.get("status") != "ok" for r in rows):
        return {"row": name, "source": source, "complete": False, "seeds": sorted(by)}
    m = [float(by[s]["mAP_at_R"]) for s in (42, 43, 44)]
    return {"row": name, "source": source, "complete": True, "mAP_at_5000": dict(zip(("s42", "s43", "s44"), m)),
            "mean": float(np.mean(m)), "sd": float(np.std(m, ddof=1)),
            "db_U_over_N_mean": float(np.mean([by[s]["db_U_over_N"] for s in (42, 43, 44)])),
            "db_pair_collision_mean": float(np.mean([by[s]["db_pair_collision"] for s in (42, 43, 44)])),
            "db_N": sorted({int(by[s]["db_N"]) for s in (42, 43, 44)})}


def build(man, score_dir):
    out = {}
    for d in DATASETS:
        st = man["stored_1109"][d]
        if sha(st["path"]) != st["sha256"]:
            raise SystemExit(f"stored 11-09 record changed: {st['path']}")
        rec = json.load(open(st["path"]))
        sc = json.load(open(os.path.join(score_dir, f"score_{d}.json")))
        rows = [summarize("CURRENT (text-ON), stored 11-09", rec["ours_on"], st["path"])]
        rows.append(summarize("CURRENT text-OFF, stored 11-09", rec["ours_off"], st["path"]) if rec.get("ours_off") else
                    {"row": "CURRENT text-OFF", "source": st["path"], "complete": False, "note": "not in the 11-09 record for this dataset"})
        for b in BASELINES:
            rows.append(summarize(f"{b}, stored 11-09", rec["baselines"].get(b, []), st["path"]))
        n1109 = sorted({int(r["db_N"]) for r in rec["ours_on"]})
        for m, label in NATIVE:
            r = summarize(label, [x for x in sc["rows"] if x["method"] == m], os.path.join(score_dir, f"score_{d}.json"))
            if r["complete"] and r["db_N"] != n1109:
                raise SystemExit(f"{d} {label}: database N {r['db_N']} != 11-09 {n1109}")
            rows.append(r)
        out[d] = {"rows": rows, "replay": sc["replay"], "db_N_1109": n1109}
    return out


def md(tab):
    L = ["# NOT official table (descriptive; nothing selected)", "",
         "mAP@5000 (GF 15-nt codes, nucleotide Hamming, stable database-order ties), mean and SD (ddof 1) over seeds 42 / 43 / 44. "
         "PRIMO-15 is a length-transfer adaptation of PRIMO (frozen 80-nt predictor applied at 15 nt), not the published method.", ""]
    for d, t in tab.items():
        rp = t["replay"]
        L += [f"## {d} (database N {t['db_N_1109']})", "",
              f"Replay of the stored reference ({rp['reference'].split('/')[-1]}): stored mAP {rp['stored']['mAP_at_R']:.6f}, replayed "
              f"{rp['replayed']['mAP_at_R']:.6f}, |diff| {rp['abs_diff']['mAP_at_R']:.1e}.", "",
              "| row | s42 | s43 | s44 | mean | SD | db U/N | db pair collision |", "|---|---|---|---|---|---|---|---|"]
        for r in t["rows"]:
            if r["complete"]:
                v = r["mAP_at_5000"]
                L.append(f"| {r['row']} | {v['s42']:.4f} | {v['s43']:.4f} | {v['s44']:.4f} | {r['mean']:.4f} | {r['sd']:.4f} | "
                         f"{r['db_U_over_N_mean']:.4f} | {r['db_pair_collision_mean']:.2e} |")
            else:
                L.append(f"| {r['row']} | - | - | - | - | - | - | - |  ({r.get('note', 'incomplete')})")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--manifest", "--man-sha", "--score-dir", "--out-prefix"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_prefix + ".json") or os.path.exists(a.out_prefix + ".md"):
        raise SystemExit("table output exists")
    if sha(a.manifest) != a.man_sha:
        raise SystemExit("manifest sha differs")
    tab = build(json.load(open(a.manifest)), a.score_dir)
    with open(a.out_prefix + ".json", "x") as f:
        json.dump({"created": time.strftime("%F %T %Z"), "tool_sha256": sha(os.path.abspath(__file__)), "tables": tab}, f, indent=1)
    with open(a.out_prefix + ".md", "x") as f:
        f.write(md(tab))
    print(md(tab))
    return 0


if __name__ == "__main__":
    sys.exit(main())
