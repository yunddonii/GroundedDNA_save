"""Stage PD command files (rules: stagePD/PREREGISTRATION.md). Each cell = the Stage S2 base command td1_coco_S2c_N39_s<seed>
with ONLY the tag changed and the arm's flags appended:
  PD1 : --free_router anchors --lambda_plan_distill 1.0                       (one stage: student distilled all run, deployment only)
  PD2 : PD1 + --free_router_freeze_epoch 20                                  (two stages: from epoch 20 frozen student routes training)
Gate: the Stage S1v Flickr seed-42 command unchanged (tag td1_flickr_PDgate_s42) -> log.csv byte-identical to td1_flickr_S1v_N4_s42.
Smoke: S2c base + PD1 flags + --free_router_freeze_epoch 1 --stop_after_epoch 2 (tag td1_coco_PDsmoke_s42)."""
import os, re

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
OUT = os.path.join(TD, "stagePD", "cmds"); os.makedirs(OUT, exist_ok=True)
PD1 = ["--free_router", "anchors", "--lambda_plan_distill", "1.0"]
ARMS = {"PD1": PD1, "PD2": PD1 + ["--free_router_freeze_epoch", "20"]}
BASE = f"{TD}/stageS2/cmds/td1_coco_S2c_N39_s{{s}}.cmd"


def retag(cmd, old, new):
    assert cmd.count(f"--tag {old} ") == 1
    return cmd.replace(f"--tag {old} ", f"--tag {new} ", 1)


n = 0
for s in (42, 43, 44):
    cmd = open(BASE.format(s=s)).read().strip()
    assert "--stop_after_epoch 39 " in cmd + " " and "--free_router" not in cmd
    for arm, flags in ARMS.items():
        tag = f"td1_coco_S2c{arm}_N39_s{s}"
        open(os.path.join(OUT, tag + ".cmd"), "w").write(retag(cmd, f"td1_coco_S2c_N39_s{s}", tag) + " " + " ".join(flags) + "\n"); n += 1
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(os.path.join(OUT, "td1_flickr_PDgate_s42.cmd"), "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_PDgate_s42") + "\n")
smoke = retag(open(BASE.format(s=42)).read().strip(), "td1_coco_S2c_N39_s42", "td1_coco_PDsmoke_s42")
smoke = re.sub(r"--stop_after_epoch \d+", "--stop_after_epoch 2", smoke) + " " + " ".join(PD1 + ["--free_router_freeze_epoch", "1"])
assert "--stop_after_epoch 2 " in smoke
open(os.path.join(OUT, "td1_coco_PDsmoke_s42.cmd"), "w").write(smoke + "\n")
print(n, "cells + gate + smoke written to", OUT)
