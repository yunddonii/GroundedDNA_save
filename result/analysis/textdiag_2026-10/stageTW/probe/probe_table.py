"""Stage TW layer-2 table (PREREGISTRATION_TW.md section 3.2; written before any BU0TW result).

  probe_table.py --in_dir probe/out_final --cells_check out/cells/cells_check.json --out_dir out/probe_table

Reads the 36 frozen-probe files (BU0 and BU0TW x coco / nus / flickr x seeds 42 / 43 / 44 x P / L), routes D (primary) and T (secondary).
Nothing is pooled across datasets, seeds, P / L or routes. Descriptive only: no significance test, no interval (patches are not
independent replicates), no calibration or correct-placement claim, no claim that a higher q1 gives fewer slots for every pair of rows.

Entry validity (all fixed before any arm result; an invalid entry makes every comparison that uses it NOT ESTABLISHED):
  V1 file present, run path holds the expected tag (td1_<family><arm>_N59_s<seed>), runtime epoch = the endpoint, routes D and T present
     with routing modes free_router / text;
  V2 window = (.6,.95) COCO / Flickr, (.4,.8) NUS for BU0 and (.4,.8) COCO / Flickr, (.3,.7) NUS for BU0TW; full_range false;
  V3 repeat_first_batch_bitwise_equal and state_unchanged true in both routes; self_check_k_equal_share >= .999 in both routes;
  V4 identity with the trainer log: |probe D mean k - log.csv val_routing_mean_effective_k| <= 1e-4 and
     |probe D one-slot share - log.csv val_routing_fraction_top1| <= 1e-4 at that epoch;
  V5 within a dataset all 12 entries share images and validation_rows_sha256 (same validation rows for BU0 and the arm).
Readings per entry and route: share k = 1..4, mean k, one-slot share, normalised k-histogram entropy, k_constant, Spearman(q1, k) (NA if
q1 or k is constant), mean q1, per fixed q1 bin n and mean k (NA if empty); coverage: zero_or_tiny_rows / rows_total, inactive_slot_share,
has_text_share (T); clamp / mass-preservation coverage (report only): premask mass <= 1e-12 rows, premask-eligible rows excluded by the
post-mask threshold, kept premask mass <= 1e-12 rows, eligible rows with post-mask mass != target (> 1e-4 relative) and the largest such
deviation (q = premask / max(premask row sum, 1e-12), block 4e's P_prob; corrected 12-10, supervision TW-PROBE-Q-DENOMINATOR). Paired per seed (BU0TW - BU0): mean k, one-slot share, mean q1, Spearman (NA if either NA), and per bin mean k (NA if
the bin is empty in either).
Pre-specified descriptive label per dataset x endpoint x route ("allocation by concentration"):
  "observed in s/3"  = number of seeds whose entry is valid, k is not constant and Spearman(q1, k) < 0 (reported for BU0 and BU0TW);
  "saturated (NA)"    is listed for every seed whose k is constant (Spearman NA); it is not a code error by itself.
"""
import argparse, csv, json, os, re, sys

ARMS = ("BU0", "BU0TW")
DS = ("coco", "nus", "flickr")
FAM = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15", "nus": "td1_nus_V6fK64apG0PS", "flickr": "td1_flickr_V6fK64apG0PS"}
P_EP = {"coco": "044", "nus": "009", "flickr": "009"}
SEEDS = (42, 43, 44)
WINDOW = {"BU0": {"coco": (0.6, 0.95), "nus": (0.4, 0.8), "flickr": (0.6, 0.95)},
          "BU0TW": {"coco": (0.4, 0.8), "nus": (0.3, 0.7), "flickr": (0.4, 0.8)}}
ROUTE_MODE = {"D": "free_router", "T": "text"}
SELF_MIN = 0.999
TOL = 1e-4


def endpoints(ds):
    return (("P", P_EP[ds]), ("L", "059"))


def log_row(run, epoch):
    with open(os.path.join(run, "log.csv")) as f:
        for r in csv.DictReader(f):
            if int(float(r["epoch"])) == epoch:
                return r
    return None


def check_entry(d, arm, ds, seed, ep):
    why = []
    tag = f"{FAM[ds]}{arm}_N59_s{seed}"
    if not re.search(rf"_{re.escape(tag)}\+bs\+", d.get("run", "")):
        why.append(f"V1 run path does not hold {tag}")
    if d.get("runtime_epoch") != int(ep):
        why.append(f"V1 runtime epoch {d.get('runtime_epoch')} != {int(ep)}")
    modes = d.get("modes", {})
    for rt in ("D", "T"):
        m = modes.get(rt)
        if m is None or m.get("routing_mode") != ROUTE_MODE[rt]:
            why.append(f"V1 route {rt} missing or wrong mode"); continue
        if m.get("repeat_first_batch_bitwise_equal") is not True or m.get("state_unchanged") is not True:
            why.append(f"V3 route {rt} repeat / state check failed")
        if not (isinstance(m.get("self_check_k_equal_share"), (int, float)) and m["self_check_k_equal_share"] >= SELF_MIN):
            why.append(f"V3 route {rt} self-check {m.get('self_check_k_equal_share')} < {SELF_MIN}")
    w = d.get("window") or [None, None]
    if (round(w[0], 6), round(w[1], 6)) != WINDOW[arm][ds] or d.get("full_range") is not False:
        why.append(f"V2 window {w} / full_range {d.get('full_range')} not the {arm} {ds} window {WINDOW[arm][ds]}")
    if "D" in modes and not why:
        r = log_row(d["run"], int(ep))
        if r is None:
            why.append("V4 no log.csv row for the epoch")
        else:
            lk, l1 = float(r["val_routing_mean_effective_k"]), float(r["val_routing_fraction_top1"])
            if abs(modes["D"]["mean_k"] - lk) > TOL or abs(modes["D"]["one_slot_share"] - l1) > TOL:
                why.append(f"V4 probe D ({modes['D']['mean_k']}, {modes['D']['one_slot_share']}) != log ({lk:.6f}, {l1:.6f})")
    return why


def sub(a, b, nd=4):
    return None if a is None or b is None else round(a - b, nd)


def fmt(x, nd=3):
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return str(x)
    return f"{x:+.{nd}f}" if isinstance(x, float) and x < 0 else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True); ap.add_argument("--cells_check", required=True); ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    cc = json.load(open(a.cells_check))
    if cc.get("pass") is not True or cc.get("arm") != "BU0TW" or cc.get("mode") != "cells":
        print("cells_check is not a passing BU0TW cells check; refusing"); return 2
    if os.path.exists(a.out_dir):
        print(f"{a.out_dir} exists; refusing"); return 4
    E, valid = {}, {}
    for arm in ARMS:
        for ds in DS:
            for s in SEEDS:
                for lab, ep in endpoints(ds):
                    p = os.path.join(a.in_dir, f"{arm}_{ds}_s{s}_e{ep}.json")
                    key = (arm, ds, s, lab)
                    if not os.path.isfile(p):
                        E[key] = None; valid[key] = ["V1 file missing"]; continue
                    d = json.load(open(p)); E[key] = d; valid[key] = check_entry(d, arm, ds, s, ep)
    for ds in DS:                                                               # V5
        ids = {(E[k]["images"], E[k]["validation_rows_sha256"]) for k in E if k[1] == ds and E[k] is not None}
        if len(ids) != 1:
            for k in E:
                if k[1] == ds:
                    valid[k] = valid[k] + [f"V5 {ds}: {len(ids)} distinct (images, validation rows) sets"]
    ok = {k: not v for k, v in valid.items()}
    out = {"stage": "TW", "layer": 2, "source_files": sorted(os.listdir(a.in_dir)), "entry_problems": {"|".join(map(str, k)): v for k, v in valid.items() if v},
           "n_valid": sum(ok.values()), "n_entries": len(ok), "readings": {}, "paired": {}, "labels": {}}
    md = ["# Stage TW layer 2: confidence allocation (BU0 vs BU0TW)", "",
          "Descriptive. Patches are not independent replicates; no test, no interval, no calibration claim. Nothing pooled.",
          f"Valid entries: {out['n_valid']} of {out['n_entries']}.", ""]
    if out["entry_problems"]:
        md += ["## Entry problems (comparisons using these are NOT ESTABLISHED)", ""] + [f"- {k}: {'; '.join(v)}" for k, v in out["entry_problems"].items()] + [""]
    for ds in DS:
        for lab, ep in endpoints(ds):
            for rt in ("D", "T"):
                head = f"{ds} {lab} (e{ep}) route {rt}" + (" (primary)" if rt == "D" else " (secondary)")
                md += [f"## {head}", "",
                       "| arm | seed | valid | k=1 | k=2 | k=3 | k=4 | mean k | one-slot | entropy | rho(q1,k) | mean q1 | tiny rows | inactive slot | has_text | clamp rows pre<=fl / excl / kept<=fl / mass dev (max rel) |",
                       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
                lab_obs = {}
                for arm in ARMS:
                    obs, sat = 0, []
                    for s in SEEDS:
                        k = (arm, ds, s, lab); d = E[k]
                        if d is None:
                            md.append(f"| {arm} | {s} | no | | | | | | | | | | | | | |"); continue
                        m = d["modes"][rt]
                        out["readings"]["|".join([arm, ds, str(s), lab, rt])] = {x: m.get(x) for x in (
                            "n_patches", "share_k", "mean_k", "one_slot_share", "k_hist_entropy_norm", "k_constant", "spearman_q1_k", "mean_q1",
                            "by_q1_bin", "zero_or_tiny_rows", "rows_total", "inactive_slot_share", "has_text_share", "self_check_k_equal_share",
                            "pre_mass_at_or_below_floor_rows", "pre_eligible_excluded_by_post_rows", "kept_mass_at_or_below_floor_rows",
                            "eligible_mass_not_preserved_rows", "eligible_max_rel_mass_deviation")}
                        if ok[k] and not m["k_constant"] and m["spearman_q1_k"] is not None and m["spearman_q1_k"] < 0:
                            obs += 1
                        if m["k_constant"]:
                            sat.append(s)
                        md.append("| " + " | ".join([arm, str(s), "yes" if ok[k] else "NO"] + [fmt(x) for x in m["share_k"]] + [
                            fmt(m["mean_k"]), fmt(m["one_slot_share"]), fmt(m["k_hist_entropy_norm"]), fmt(m["spearman_q1_k"]), fmt(m["mean_q1"]),
                            f"{m['zero_or_tiny_rows']}/{m['rows_total']}", fmt(m["inactive_slot_share"], 4),
                            ("NA" if m["has_text_share"] is None else "/".join(fmt(x) for x in m["has_text_share"])),
                            " / ".join(str(m.get(x, "NA")) for x in ("pre_mass_at_or_below_floor_rows", "pre_eligible_excluded_by_post_rows", "kept_mass_at_or_below_floor_rows", "eligible_mass_not_preserved_rows")) + f" ({m.get('eligible_max_rel_mass_deviation', 'NA')})"]) + " |")
                    lab_obs[arm] = {"observed_in": f"{obs}/3", "saturated_seeds": sat}
                out["labels"][f"{ds}|{lab}|{rt}"] = lab_obs
                md += ["", "Allocation by concentration (valid, k not constant, rho < 0): " +
                       "; ".join(f"{arm} {v['observed_in']}" + (f" (saturated: seeds {v['saturated_seeds']})" if v["saturated_seeds"] else "")
                                 for arm, v in lab_obs.items()), "",
                       "Paired BU0TW - BU0 (per seed):", "", "| seed | d mean k | d one-slot | d mean q1 | d rho |", "|---|---|---|---|---|"]
                bins_rows = {}
                for s in SEEDS:
                    kb, ka = ("BU0", ds, s, lab), ("BU0TW", ds, s, lab)
                    if not (ok[kb] and ok[ka]):
                        md.append(f"| {s} | NOT ESTABLISHED | | | |"); out["paired"]["|".join([ds, str(s), lab, rt])] = "NOT ESTABLISHED"; continue
                    mb, ma = E[kb]["modes"][rt], E[ka]["modes"][rt]
                    pr = {"d_mean_k": sub(ma["mean_k"], mb["mean_k"]), "d_one_slot": sub(ma["one_slot_share"], mb["one_slot_share"], 5),
                          "d_mean_q1": sub(ma["mean_q1"], mb["mean_q1"]), "d_rho": sub(ma["spearman_q1_k"], mb["spearman_q1_k"]),
                          "by_bin": [{"q1_bin": x["q1_bin"], "n_bu0": x["n"], "n_arm": y["n"], "mean_k_bu0": x["mean_k"], "mean_k_arm": y["mean_k"],
                                      "d_mean_k": sub(y["mean_k"], x["mean_k"])} for x, y in zip(mb["by_q1_bin"], ma["by_q1_bin"])]}
                    out["paired"]["|".join([ds, str(s), lab, rt])] = pr
                    bins_rows[s] = pr["by_bin"]
                    md.append(f"| {s} | {fmt(pr['d_mean_k'])} | {fmt(pr['d_one_slot'], 4)} | {fmt(pr['d_mean_q1'])} | {fmt(pr['d_rho'])} |")
                if bins_rows:
                    ss = sorted(bins_rows)
                    md += ["", "Per fixed q1 bin: mean k BU0 -> BU0TW (n BU0 / n BU0TW), per seed:", "",
                           "| q1 bin | " + " | ".join(f"s{s}" for s in ss) + " |", "|---|" + "---|" * len(ss)]
                    for i, b in enumerate(bins_rows[ss[0]]):
                        md.append(f"| [{b['q1_bin'][0]:.2f}, {b['q1_bin'][1]:.2f}) | " + " | ".join(
                            f"{fmt(bins_rows[s][i]['mean_k_bu0'], 2)} -> {fmt(bins_rows[s][i]['mean_k_arm'], 2)} ({bins_rows[s][i]['n_bu0']}/{bins_rows[s][i]['n_arm']})"
                            for s in ss) + " |")
                md.append("")
    os.makedirs(a.out_dir)
    with open(os.path.join(a.out_dir, "PROBE_TW.json"), "x") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    with open(os.path.join(a.out_dir, "PROBE_TW.md"), "x") as f:
        f.write("\n".join(md) + "\n")
    print(f"PROBE_TW written: {out['n_valid']} of {out['n_entries']} entries valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
