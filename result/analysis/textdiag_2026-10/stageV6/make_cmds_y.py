"""Addendum Y (2026-10-22, D1 + D2): arm V6fK64apG0PSD = the addendum-W arm commands (cmds_v6f, V6fK64apG0PS) + exactly
  --anchor_ss_source free_router --anchor_ss_p_start 0 --anchor_ss_p_end 0.5   (linear; horizon = --sinkhorn_schedule_horizon)
NUS N9 / N14, Flickr N4 / N9, seeds 42-44 (12). Gates: G1 = the unchanged W command (NUS N9 s42, stop after epoch 1); G2 = the arm NUS N9 s42 stopped
after epoch 5.
"""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; C = f"{V}/cmds_v6f"; OUT = f"{V}/cmds_y"
DELTA = " --anchor_ss_source free_router --anchor_ss_p_start 0 --anchor_ss_p_end 0.5"


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, Ns in (("nus", ("N9", "N14")), ("flickr", ("N4", "N9"))):
        for N in Ns:
            for s in (42, 43, 44):
                t = f"td1_{ds}_V6fK64apG0PS_{N}_s{s}"; c = open(f"{C}/{t}.cmd").read().rstrip("\n")
                assert "anchor_ss" not in c
                c = c.replace(f"--tag {t} ", f"--tag td1_{ds}_V6fK64apG0PSD_{N}_s{s} ") + DELTA + "\n"
                assert f"V6fK64apG0PSD_{N}_s{s} " in c; open(f"{OUT}/td1_{ds}_V6fK64apG0PSD_{N}_s{s}.cmd", "w").write(c); n += 1
    base = open(f"{C}/td1_nus_V6fK64apG0PS_N9_s42.cmd").read()
    g1 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 1 ", base).replace("--tag td1_nus_V6fK64apG0PS_N9_s42 ", "--tag td1_nus_V6fK64apG0PS_gateY1_s42 ")
    assert "gateY1" in g1 and "--stop_after_epoch 1 " in g1; open(f"{OUT}/td1_nus_V6fK64apG0PS_gateY1_s42.cmd", "w").write(g1); n += 1
    arm = open(f"{OUT}/td1_nus_V6fK64apG0PSD_N9_s42.cmd").read()
    g2 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 5 ", arm).replace("V6fK64apG0PSD_N9_s42", "V6fK64apG0PSD_smoke5_s42")
    assert "--stop_after_epoch 5 " in g2; open(f"{OUT}/td1_nus_V6fK64apG0PSD_smoke5_s42.cmd", "w").write(g2); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
