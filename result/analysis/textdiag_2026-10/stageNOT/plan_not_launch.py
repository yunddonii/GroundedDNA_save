"""(2026-12-03, NOT package) Launch plan for run_not_lanes.sh. Launches nothing; prints / writes the plan.

Measured basis (today's seed-42 stage-1 runs, gdna_native_dev trainer, same argv family): log.csv 'seconds' is CUMULATIVE wall time per
epoch, so the per-epoch time is its first difference. Per method / dataset: the median epoch time (training epochs; the 5-epoch
validation lands in a few diffs, the median ignores them), the total elapsed of the stage-1 run, and the concurrency it ran under
(how many native / other cells ran at once, from the lane.status windows). Today's numbers show the step time is set by host CPU load
(6 concurrent cells: bee2018 MSCOCO 31.5 s/epoch, bee2021 Flickr25k 33.6 s; ~3 concurrent: bee2018 MSCOCO 8.3 s, bee2021 NUSWIDE 11.6 s).
Timeouts (>= 3x the WORST measured, rounded up to 10 min): stage 1 = 3 x the worst measured stage-1 total (bee2018: the 6-cell MSCOCO
attempt extrapolated to 65 epochs); refit = 3 x horizon x the worst measured epoch time (a refit has no validation).
Wall estimate: LPT packing of the 18 cells on N lanes; per-cell time = stage 1 (seeds 43/44, the ~3-concurrent totals; bee2021 MSCOCO /
Flickr25k scaled from bee2021 NUSWIDE by epoch count because their only measurement is the 6-concurrent one) + refit ((E*+1) x the
~3-concurrent epoch time; seeds 43/44 at the horizon, an upper bound). For 6 lanes the 6-concurrent epoch times are used.
  python -B -I plan_not_launch.py [--out PLAN.json]
"""
import argparse
import csv
import json
import os
import statistics
import time

NOT = os.path.dirname(os.path.abspath(__file__))
R = "/home/yschoi/gdna_native_runs"
S42 = {("bee2018", "MSCOCO"): R + "/recovery/bee2018_mscoco_once_20261203", ("bee2018", "NUSWIDE"): R + "/full/lane5",
       ("bee2018", "Flickr25k"): R + "/full/lane5", ("bee2021", "MSCOCO"): R + "/full/lane3",
       ("bee2021", "NUSWIDE"): R + "/full/lane3", ("bee2021", "Flickr25k"): R + "/full/lane4"}
ATTEMPT_6 = R + "/full/lane5/cells/bee2018_mscoco_15nt_s42/stage1/log.csv"     # the rc-124 attempt (6 concurrent), timing only
HORIZON = {"bee2018": 65, "bee2021": 100}
DATASETS = ("MSCOCO", "NUSWIDE", "Flickr25k")
ROOT = "/home/yschoi/gdna_native_runs/not_official_train_20261203"
SMOKE_ROOT = "/home/yschoi/gdna_native_runs/not_smoke_20261203/bee2021_flickr25k_s43_e10"
WRAP = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh"
STATE = "/home/yschoi/gdna_native_runs/not_tmux_state"


def epoch_times(path):
    cum = [float(r["seconds"]) for r in csv.DictReader(open(path))]
    return [b - a for a, b in zip([0.0] + cum[:-1], cum)], cum[-1], len(cum)


def ceil10(minutes):
    return int(-(-minutes // 10) * 10)


def lpt(jobs, lanes):
    loads = [[0.0, []] for _ in range(lanes)]
    for name, t in sorted(jobs, key=lambda x: -x[1]):
        l = min(loads, key=lambda x: x[0]); l[0] += t; l[1].append(name)
    return loads


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); a = ap.parse_args()
    reuse = json.load(open(os.path.join(NOT, "S42_REUSE_20261203.json")))
    estar = {(c["cell"].split(":")[0], c["cell"].split(":")[1]): int(c["best_epoch_zero_based"]) for c in reuse["cells"]}
    meas = {}
    for (m, d), lane in S42.items():
        diffs, total, n = epoch_times(f"{lane}/cells/{m}_{d.lower()}_15nt_s42/stage1/log.csv")
        meas[(m, d)] = {"epochs": n, "median_epoch_s": statistics.median(diffs), "stage1_total_s": total}
    d6, t6, n6 = epoch_times(ATTEMPT_6)
    six = {"bee2018": max(statistics.median(d6), meas[("bee2018", "MSCOCO")]["median_epoch_s"]),
           "bee2021": max(meas[("bee2021", d)]["median_epoch_s"] for d in DATASETS)}
    worst_s1 = {"bee2018": max(t6 / n6 * HORIZON["bee2018"], max(meas[("bee2018", d)]["stage1_total_s"] for d in DATASETS)),
                "bee2021": max(meas[("bee2021", d)]["stage1_total_s"] for d in DATASETS)}
    to = {m: (ceil10(3 * worst_s1[m] / 60), ceil10(3 * HORIZON[m] * six[m] / 60)) for m in HORIZON}
    not_timeouts = " ".join(f"{m}={to[m][0]}m/{to[m][1]}m" for m in ("bee2018", "bee2021"))
    # ~3-concurrent per-epoch / stage-1 totals (measured where available)
    three_epoch = {("bee2018", d): meas[("bee2018", d)]["median_epoch_s"] for d in DATASETS}
    three_epoch.update({("bee2021", d): meas[("bee2021", "NUSWIDE")]["median_epoch_s"] for d in DATASETS})
    three_s1 = {("bee2018", d): meas[("bee2018", d)]["stage1_total_s"] for d in DATASETS}
    three_s1.update({("bee2021", d): meas[("bee2021", "NUSWIDE")]["stage1_total_s"] for d in DATASETS})
    jobs3, jobs6 = [], []
    for m in HORIZON:
        for d in DATASETS:
            for s in (42, 43, 44):
                ep = estar[(m, d)] + 1 if s == 42 else HORIZON[m]
                c3 = (0 if s == 42 else three_s1[(m, d)]) + ep * three_epoch[(m, d)]
                c6 = (0 if s == 42 else max(worst_s1[m], meas[(m, d)]["stage1_total_s"])) + ep * six[m]
                jobs3.append((f"{m}:{d}:{s}", c3)); jobs6.append((f"{m}:{d}:{s}", c6))
    plan3, plan6 = lpt(jobs3, 3), lpt(jobs6, 6)
    lanes3 = [f"{g}={','.join(l[1])}" for g, l in zip((3, 4, 5), plan3)]
    smoke_cmd = (f"mkdir -p {STATE} && GDNA_TMUX_STATE_DIR={STATE} {WRAP} not_smoke_b21_fl_s43 env "
                 f"NOT_TIMEOUTS='{not_timeouts}' bash {NOT}/run_not_lanes.sh {SMOKE_ROOT} 10 <NOT_EXEC_MANIFEST_SHA256> "
                 f"<IDLE_GPU>=bee2021:Flickr25k:43")
    cells_cmd = (f"mkdir -p {STATE} && GDNA_TMUX_STATE_DIR={STATE} {WRAP} not_train_3seed env NOT_TIMEOUTS='{not_timeouts}' "
                 f"bash {NOT}/run_not_lanes.sh {ROOT} - <NOT_EXEC_MANIFEST_SHA256> " + " ".join(lanes3))
    rec = {"created": time.strftime("%F %T %Z"), "tool": os.path.abspath(__file__), "launches": "nothing",
           "measured": {f"{m}:{d}": v for (m, d), v in meas.items()},
           "measured_6_concurrent_bee2018_mscoco_attempt": {"epochs_done": n6, "elapsed_s": t6, "median_epoch_s": statistics.median(d6),
                                                            "extrapolated_65_epochs_s": t6 / n6 * 65},
           "worst_stage1_total_s": worst_s1, "worst_epoch_s_6_concurrent": six,
           "timeouts_minutes_stage1_refit": to, "NOT_TIMEOUTS": not_timeouts,
           "estar_seed42": {f"{m}:{d}": e for (m, d), e in estar.items()},
           "estimate_3_lanes_gpus_3_5_hours": round(max(l[0] for l in plan3) / 3600, 2),
           "lanes_3": [{"gpu": g, "cells": l[1], "hours": round(l[0] / 3600, 2)} for g, l in zip((3, 4, 5), plan3)],
           "estimate_6_lanes_gpus_0_5_hours_at_6_concurrent_step_times": round(max(l[0] for l in plan6) / 3600, 2),
           "lanes_6": [{"gpu": g, "cells": l[1], "hours": round(l[0] / 3600, 2)} for g, l in zip(range(6), plan6)],
           "smoke_command": smoke_cmd, "cells_command": cells_cmd,
           "note": ("seeds 43/44 refits are costed at the horizon (upper bound); the true E* is known only after stage 1. "
                    "Step time is CPU-bound by concurrency today, so 6 lanes are costed with the 6-concurrent epoch times.")}
    if a.out:
        if os.path.exists(a.out):
            raise SystemExit(f"{a.out} exists")
        with open(a.out, "x") as f:
            json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("NOT_TIMEOUTS", "timeouts_minutes_stage1_refit", "worst_stage1_total_s", "worst_epoch_s_6_concurrent",
                                          "estimate_3_lanes_gpus_3_5_hours", "lanes_3", "estimate_6_lanes_gpus_0_5_hours_at_6_concurrent_step_times",
                                          "smoke_command", "cells_command")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
