"""Stage PD addendum F: short stage 2 with the PD1m student. PD2s35 = PD1m + --free_router_freeze_epoch 35 (stage 2 = epochs 35-44, 10 epochs);
PD2s40 = freeze 40 (5 epochs). Both + --epoch_checkpoint_every 5. COCO N44, seeds 42-44. Gate td1_flickr_PDgate6_s42; smoke td1_flickr_PDFsmoke_s42 =
Flickr N4 seed 42 + PD1m + freeze 2 + epoch ckpts (stage 2 = epochs 2-4)."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; OUT = os.path.join(TD, "stagePD", "cmds_f"); os.makedirs(OUT, exist_ok=True)
PD1M = ["--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "postmask", "--epoch_checkpoint_every", "5"]
def retag(c, o, n):
    assert c.count(f"--tag {o} ") == 1; return c.replace(f"--tag {o} ", f"--tag {n} ", 1)
def base(ds, n, s):
    c = open(f"{TD}/stageS2/cmds/td1_{ds}_S2c_N{n}_s{s}.cmd").read().strip(); assert f"--stop_after_epoch {n} " in c + " " and "--free_router" not in c; return c
k = 0
for fe in (35, 40):
    for s in (42, 43, 44):
        tag = f"td1_coco_S2cPD2s{fe}_N44_s{s}"
        open(f"{OUT}/{tag}.cmd", "w").write(retag(base("coco", 44, s), f"td1_coco_S2c_N44_s{s}", tag) + " " + " ".join(PD1M + ["--free_router_freeze_epoch", str(fe)]) + "\n"); k += 1
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(f"{OUT}/td1_flickr_PDgate6_s42.cmd", "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_PDgate6_s42") + "\n")
open(f"{OUT}/td1_flickr_PDFsmoke_s42.cmd", "w").write(retag(base("flickr", 4, 42), "td1_flickr_S2c_N4_s42", "td1_flickr_PDFsmoke_s42") + " " + " ".join(PD1M + ["--free_router_freeze_epoch", "2"]) + "\n")
print(k, "cells + gate + smoke")
