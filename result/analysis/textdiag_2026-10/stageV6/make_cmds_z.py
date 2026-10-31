"""Addendum Z (2026-10-22, D3 selective plan distillation): arm V6fK64apG0PSS = the addendum-W arm commands (cmds_v6f, V6fK64apG0PS) + exactly
  --plan_distill_select kl_lowest --plan_distill_keep 0.5
NUS N9 / N14, Flickr N4 / N9, seeds 42-44 (12). Gates: G1 = the unchanged W command (NUS N9 s42, stop after epoch 1); G2 = the arm NUS N9 s42 stopped
after epoch 5.
"""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; C = f"{V}/cmds_v6f"; OUT = f"{V}/cmds_z"
DELTA = " --plan_distill_select kl_lowest --plan_distill_keep 0.5"


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, Ns in (("nus", ("N9", "N14")), ("flickr", ("N4", "N9"))):
        for N in Ns:
            for s in (42, 43, 44):
                t = f"td1_{ds}_V6fK64apG0PS_{N}_s{s}"; c = open(f"{C}/{t}.cmd").read().rstrip("\n")
                assert "plan_distill_select" not in c and "--free_router anchors" in c and "--lambda_plan_distill 1.0" in c
                c = c.replace(f"--tag {t} ", f"--tag td1_{ds}_V6fK64apG0PSS_{N}_s{s} ") + DELTA + "\n"
                assert f"V6fK64apG0PSS_{N}_s{s} " in c; open(f"{OUT}/td1_{ds}_V6fK64apG0PSS_{N}_s{s}.cmd", "w").write(c); n += 1
    base = open(f"{C}/td1_nus_V6fK64apG0PS_N9_s42.cmd").read()
    g1 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 1 ", base).replace("--tag td1_nus_V6fK64apG0PS_N9_s42 ", "--tag td1_nus_V6fK64apG0PS_gateZ1_s42 ")
    assert "gateZ1" in g1 and "--stop_after_epoch 1 " in g1; open(f"{OUT}/td1_nus_V6fK64apG0PS_gateZ1_s42.cmd", "w").write(g1); n += 1
    arm = open(f"{OUT}/td1_nus_V6fK64apG0PSS_N9_s42.cmd").read()
    g2 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 5 ", arm).replace("V6fK64apG0PSS_N9_s42", "V6fK64apG0PSS_smoke5_s42")
    assert "--stop_after_epoch 5 " in g2; open(f"{OUT}/td1_nus_V6fK64apG0PSS_smoke5_s42.cmd", "w").write(g2); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
