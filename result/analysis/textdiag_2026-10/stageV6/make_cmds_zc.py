"""Addendum Z-C (2026-10-23, D3 confirmation on MS-COCO): arm V6c1fK64apG0PSS = the addendum-X commands (cmds_c1f, V6c1fK64apG0PS) + exactly
  --plan_distill_select kl_lowest --plan_distill_keep 0.5
N44 / N39, seeds 42-44 (6). Gates: G1c = the unchanged X command (N44 s42, stop after epoch 1); G2c = the arm N44 s42 stopped after epoch 5.
"""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; C = f"{V}/cmds_c1f"; OUT = f"{V}/cmds_zc"
DELTA = " --plan_distill_select kl_lowest --plan_distill_keep 0.5"


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for N in ("N44", "N39"):
        for s in (42, 43, 44):
            t = f"td1_coco_V6c1fK64apG0PS_{N}_s{s}"; c = open(f"{C}/{t}.cmd").read().rstrip("\n")
            assert "plan_distill_select" not in c and "--free_router anchors" in c and "--lambda_plan_distill 1.0" in c
            c = c.replace(f"--tag {t} ", f"--tag td1_coco_V6c1fK64apG0PSS_{N}_s{s} ") + DELTA + "\n"
            assert f"V6c1fK64apG0PSS_{N}_s{s} " in c; open(f"{OUT}/td1_coco_V6c1fK64apG0PSS_{N}_s{s}.cmd", "w").write(c); n += 1
    base = open(f"{C}/td1_coco_V6c1fK64apG0PS_N44_s42.cmd").read()
    g1 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 1 ", base).replace("--tag td1_coco_V6c1fK64apG0PS_N44_s42 ", "--tag td1_coco_V6c1fK64apG0PS_gateZC1_s42 ")
    assert "gateZC1" in g1 and "--stop_after_epoch 1 " in g1; open(f"{OUT}/td1_coco_V6c1fK64apG0PS_gateZC1_s42.cmd", "w").write(g1); n += 1
    arm = open(f"{OUT}/td1_coco_V6c1fK64apG0PSS_N44_s42.cmd").read()
    g2 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 5 ", arm).replace("V6c1fK64apG0PSS_N44_s42", "V6c1fK64apG0PSS_smoke5_s42")
    assert "--stop_after_epoch 5 " in g2; open(f"{OUT}/td1_coco_V6c1fK64apG0PSS_smoke5_s42.cmd", "w").write(g2); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
