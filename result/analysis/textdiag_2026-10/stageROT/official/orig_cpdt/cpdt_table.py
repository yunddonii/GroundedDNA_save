"""(2026-11-30, CPDT) comparison table, descriptive only (n = 3 seeds, no test; nothing is selected by this tool).
Inputs: out/official/compare/compare_<ds>.json (terminal_compare.run on the CPD codes, ours_off = CURRENT copies for NUS/Flickr) and the
stored 11-09 records stageT/out/terminal_compare_<ds>.json (CURRENT ON per seed and the 9 baselines x 3 seeds, same GF 15-nt mAP@5000).
Per dataset: CPD and CURRENT per seed / mean +- SD (ddof 1), CPD - CURRENT paired by seed, rank of each among the 9 baseline method
means, floor = best baseline mean + .01, U/N and pair collision. Writes CPDT_TABLE.json / .md (exclusive)."""
import json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
OFF = os.environ.get("CPDT_OFF_TEST") or os.path.join(TD, "stageCPDT/out/official")   # CPDT_OFF_TEST: scratch fixtures only
K = [("mscoco", "coco", "COCO"), ("nuswide", "nus", "NUS"), ("flickr25k", "flickr", "Flickr")]


METHODS = ("bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc-paper")   # stageT/terminal_compare.py METHODS
SEEDS = [42, 43, 44]
STORED_DIR = os.environ.get("CPDT_STORED_TEST") or os.path.join(TD, "stageT/out")   # CPDT_STORED_TEST: scratch fixtures only


def rows3(L, what, xcheck):
    """exactly one row per seed 42/43/44, status ok, 15 nt (and the scorer cross-check when the record carries it) -> {seed: row}"""
    seeds = sorted(int(r["seed"]) for r in L)
    assert seeds == SEEDS, f"{what}: seeds {seeds}"
    for r in L:
        assert r["status"] == "ok" and int(r["code_len"]) == 15, f"{what}: row {r.get('seed')} status {r.get('status')} len {r.get('code_len')}"
        assert (not xcheck) or r["crosscheck"]["ok"] is True, f"{what}: crosscheck"
    return {int(r["seed"]): r for r in L}


def contract(rec, what, kind):
    """kind 'stored': the 11-09 record (complete, 9 fixed methods x seeds 42/43/44 once each, CURRENT ON 3 rows);
    kind 'cpd': this run's compare output (ours_on 3 rows, ours_off 0 or 3 rows, no baselines by design)."""
    assert int(rec["R"]) == 5000 and str(rec["policy"]).startswith("global_first"), f"{what}: R {rec.get('R')} policy {rec.get('policy')}"
    assert rec["canonical_rule"] in ("basename", "last2"), what
    on = rows3(rec["ours_on"], what + " ours_on", True)
    if kind == "stored":
        assert rec["status"] == "complete" and rec["floor"]["judged"] is True, f"{what}: status {rec.get('status')}"
        assert tuple(sorted(rec["baselines"])) == METHODS, f"{what}: methods {sorted(rec['baselines'])}"
        base = {m: rows3(rec["baselines"][m], f"{what} {m}", False) for m in METHODS}
        return on, base
    assert rec["baselines"] == {}, f"{what}: baselines present"
    off = rows3(rec["ours_off"], what + " ours_off", True) if rec["ours_off"] else {}
    return on, off


def ms(v):
    v = np.asarray(v, float); return float(v.mean()), float(v.std(ddof=1))


def main():
    lim = ["Descriptive only: n = 3 seeds; no statistical hypothesis test was run; nothing is selected by this table.",
           "Same scoring as 11-09: GF 15-nt projection of the raw codes, nucleotide Hamming, mAP@5000 (stable DB-order ties), U/N, pair collision.",
           "Baselines and COCO CURRENT are the stored 11-09 records (their codes are unreadable on /data); CPD is compared with stored values, not re-scored together with them.",
           "COCO: no direct code-level control against stored CURRENT codes was possible; NUS / Flickr control = re-extraction of the first rows only, row agreement >= .999 (exact counts in ctrl_ok.json).",
           "Both models' official results were seen before any choice between them: choosing on this table is selection on the test set. NUS / Flickr splits were exposed in development; this is the second read of the COCO official split."]
    out = {"rule": lim[0], "limits": lim, "datasets": {}}
    md = ["# CPDT official comparison (CPD vs CURRENT vs 9 baselines)", ""] + [f"- {x}" for x in lim] + [""]
    for k, s, nm in K:
        c = json.load(open(os.path.join(OFF, "compare", f"compare_{k}.json"))); st = json.load(open(os.path.join(STORED_DIR, f"terminal_compare_{s}.json")))
        cur, base = contract(st, f"stored {k}", "stored"); cpd, off = contract(c, f"cpd {k}", "cpd")
        assert (k == "mscoco") == (not off), f"{k}: ours_off rows {len(off)}"
        for x, r in off.items():   # NUS / Flickr: CURRENT re-scored here must equal the stored record (mAP and U/N)
            assert abs(r["mAP_at_R"] - cur[x]["mAP_at_R"]) <= 1e-6 and abs(r["db_U_over_N"] - cur[x]["db_U_over_N"]) <= 1e-9, (k, x)
        bm = {m: ms([base[m][x]["mAP_at_R"] for x in SEEDS])[0] for m in METHODS}
        best = max(bm, key=bm.get); fl = bm[best] + .01
        cm, cs = ms([cpd[x]["mAP_at_R"] for x in (42, 43, 44)]); um, us = ms([cur[x]["mAP_at_R"] for x in (42, 43, 44)])
        d = {x: cpd[x]["mAP_at_R"] - cur[x]["mAP_at_R"] for x in (42, 43, 44)}
        rank = lambda v: 1 + sum(b > v for b in bm.values())
        bu = {m: ms([base[m][x]["db_U_over_N"] for x in SEEDS])[0] for m in METHODS}; bp = {m: ms([base[m][x]["db_pair_collision"] for x in SEEDS])[0] for m in METHODS}
        r = {"cpd_per_seed": {x: cpd[x]["mAP_at_R"] for x in d}, "cpd_mean": cm, "cpd_sd": cs, "current_per_seed": {x: cur[x]["mAP_at_R"] for x in d},
             "current_mean": um, "current_sd": us, "cpd_minus_current": d, "cpd_minus_current_mean": float(np.mean(list(d.values()))),
             "baseline_means": dict(sorted(bm.items(), key=lambda t: -t[1])), "best_baseline": best, "best_mean": bm[best], "floor": fl,
             "cpd_rank_among_9": rank(cm), "current_rank_among_9": rank(um), "cpd_floor_met": cm >= fl, "current_floor_met": um >= fl,
             "cpd_U_over_N": ms([cpd[x]["db_U_over_N"] for x in d])[0], "current_U_over_N": ms([cur[x]["db_U_over_N"] for x in d])[0],
             "cpd_pair": ms([cpd[x]["db_pair_collision"] for x in d])[0], "current_pair": ms([cur[x]["db_pair_collision"] for x in d])[0],
             "best_U_over_N": bu[best], "best_pair": bp[best]}
        out["datasets"][k] = r
        md += [f"## {nm}", "", "| | s42 | s43 | s44 | mean ± SD | rank among 9 baselines | floor met |", "|---|---|---|---|---|---|---|",
               f"| CPD | " + " | ".join(f"{cpd[x]['mAP_at_R']:.4f}" for x in (42, 43, 44)) + f" | {cm:.4f} ± {cs:.4f} | {rank(cm)} | {cm >= fl} |",
               f"| CURRENT (11-09 record) | " + " | ".join(f"{cur[x]['mAP_at_R']:.4f}" for x in (42, 43, 44)) + f" | {um:.4f} ± {us:.4f} | {rank(um)} | {um >= fl} |",
               f"| CPD − CURRENT | " + " | ".join(f"{d[x]:+.4f}" for x in (42, 43, 44)) + f" | {np.mean(list(d.values())):+.4f} | | |", "",
               f"Best baseline {best} {bm[best]:.4f} (floor {fl:.4f}). Baseline means: " + ", ".join(f"{m} {v:.4f}" for m, v in r["baseline_means"].items()),
               f"U/N: CPD {r['cpd_U_over_N']:.3f}, CURRENT {r['current_U_over_N']:.3f}, {best} {bu[best]:.3f}. Pair collision: CPD {r['cpd_pair']:.5f}, CURRENT {r['current_pair']:.5f}, {best} {bp[best]:.5f}.", ""]
    with open(os.path.join(OFF, "CPDT_TABLE.json"), "x") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(OFF, "CPDT_TABLE.md"), "x") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md)); return 0


if __name__ == "__main__":
    sys.exit(main())
