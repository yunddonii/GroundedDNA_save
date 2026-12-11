"""Stage PD addendum C command files (rules: stagePD/PREREGISTRATION.md, addendum C). PD1m = PD1 + --plan_distill_target postmask
(the student copies the teacher's plan AFTER the confidence-adaptive top-p mask; the student side stays pre-mask), at COCO N39
and N44, seeds 42-44. Each cell = the Stage S2 base command td1_coco_S2c_N<n>_s<seed>, tag changed, flags appended.
Gate: S1v Flickr seed-42 command unchanged (tag td1_flickr_PDgate4_s42). Smoke: Flickr N4 seed 42 + PD1m flags (td1_flickr_PDMsmoke_s42)."""
import os

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
OUT = os.path.join(TD, "stagePD", "cmds_c"); os.makedirs(OUT, exist_ok=True)
PD1M = ["--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "postmask"]


def retag(cmd, old, new):
    assert cmd.count(f"--tag {old} ") == 1
    return cmd.replace(f"--tag {old} ", f"--tag {new} ", 1)


def base(ds, n, s):
    c = open(f"{TD}/stageS2/cmds/td1_{ds}_S2c_N{n}_s{s}.cmd").read().strip()
    assert f"--stop_after_epoch {n} " in c + " " and "--free_router" not in c and "--routing_adaptive_topp " in c + " "
    return c


k = 0
for n in (39, 44):
    for s in (42, 43, 44):
        tag = f"td1_coco_S2cPD1m_N{n}_s{s}"
        open(os.path.join(OUT, tag + ".cmd"), "w").write(retag(base("coco", n, s), f"td1_coco_S2c_N{n}_s{s}", tag) + " " + " ".join(PD1M) + "\n"); k += 1
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(os.path.join(OUT, "td1_flickr_PDgate4_s42.cmd"), "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_PDgate4_s42") + "\n")
smoke = retag(base("flickr", 4, 42), "td1_flickr_S2c_N4_s42", "td1_flickr_PDMsmoke_s42") + " " + " ".join(PD1M)
open(os.path.join(OUT, "td1_flickr_PDMsmoke_s42.cmd"), "w").write(smoke + "\n")
print(k, "cells + gate + smoke written to", OUT)
