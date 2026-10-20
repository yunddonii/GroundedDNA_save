"""Stage PD addenda A/B command files (rules: stagePD/PREREGISTRATION.md, addenda A and B). Each cell = a Stage S2 base command
td1_<ds>_S2c_N<n>_s<seed> with ONLY the tag changed and the arm's flags appended:
  A  PD1 stability : --free_router anchors --lambda_plan_distill 1.0          at COCO N44, NUS N4, NUS N9, Flickr N4
  B  PDK (PD1+K1d0): PD1 + --text_code_kl_share 0.0 --text_code_kl_path notext at COCO N39
Gate: the Stage S1v Flickr seed-42 command unchanged (tag td1_flickr_PDgate3_s42) -> log.csv byte-identical to td1_flickr_S1v_N4_s42.
Smoke: Flickr N4 seed 42 with the PDK flags (tag td1_flickr_PDKsmoke2_s42; 5 epochs, so the epoch-4 mid-eval runs)."""
import os

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
OUT = os.path.join(TD, "stagePD", "cmds_b"); os.makedirs(OUT, exist_ok=True)
PD1 = ["--free_router", "anchors", "--lambda_plan_distill", "1.0"]
K1D0 = ["--text_code_kl_share", "0.0", "--text_code_kl_path", "notext"]


def retag(cmd, old, new):
    assert cmd.count(f"--tag {old} ") == 1
    return cmd.replace(f"--tag {old} ", f"--tag {new} ", 1)


def base(ds, n, s):
    c = open(f"{TD}/stageS2/cmds/td1_{ds}_S2c_N{n}_s{s}.cmd").read().strip()
    assert f"--stop_after_epoch {n} " in c + " " and "--free_router" not in c and "--text_code_kl_path" not in c
    return c


n_cells = 0
for ds, n in (("coco", 44), ("nus", 4), ("nus", 9), ("flickr", 4)):
    for s in (42, 43, 44):
        tag = f"td1_{ds}_S2cPD1_N{n}_s{s}"
        open(os.path.join(OUT, tag + ".cmd"), "w").write(retag(base(ds, n, s), f"td1_{ds}_S2c_N{n}_s{s}", tag) + " " + " ".join(PD1) + "\n"); n_cells += 1
for s in (42, 43, 44):
    tag = f"td1_coco_S2cPDK_N39_s{s}"
    open(os.path.join(OUT, tag + ".cmd"), "w").write(retag(base("coco", 39, s), f"td1_coco_S2c_N39_s{s}", tag) + " " + " ".join(PD1 + K1D0) + "\n"); n_cells += 1
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(os.path.join(OUT, "td1_flickr_PDgate3_s42.cmd"), "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_PDgate3_s42") + "\n")
smoke = retag(base("flickr", 4, 42), "td1_flickr_S2c_N4_s42", "td1_flickr_PDKsmoke2_s42") + " " + " ".join(PD1 + K1D0)
open(os.path.join(OUT, "td1_flickr_PDKsmoke2_s42.cmd"), "w").write(smoke + "\n")
print(n_cells, "cells + gate + smoke written to", OUT)
