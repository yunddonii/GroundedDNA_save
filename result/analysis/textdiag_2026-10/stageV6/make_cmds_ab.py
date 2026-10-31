"""Addenda AA / AB (2026-10-25, grounded routing): arms on the addendum-X COCO commands (cmds_c1f, V6c1fK64apG0PS N44), seeds 42-44:
  AA = V6c1fK64apG0PSA: + --routing_space clip_dense
  AB = V6c1fK64apG0PSG: + --lambda_ground_distill 0.5
Gates: G1 = the unchanged X command (N44 s42, stop after epoch 1); G2a / G2b = each arm's N44 s42 stopped after epoch 5.
"""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; C = f"{V}/cmds_c1f"; OUT = f"{V}/cmds_ab"
ARMS = {"V6c1fK64apG0PSA": " --routing_space clip_dense", "V6c1fK64apG0PSG": " --lambda_ground_distill 0.5"}


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for arm, delta in ARMS.items():
        for s in (42, 43, 44):
            t = f"td1_coco_V6c1fK64apG0PS_N44_s{s}"; c = open(f"{C}/{t}.cmd").read().rstrip("\n")
            assert "routing_space" not in c and "ground_distill" not in c and "--routing_key_source packed_residual" in c and "--free_router anchors" in c
            assert re.search(r"--axis_center none(\s|$)", c) and "--backbone_type clip" in c
            c = c.replace(f"--tag {t} ", f"--tag td1_coco_{arm}_N44_s{s} ") + delta + "\n"
            assert f"{arm}_N44_s{s} " in c; open(f"{OUT}/td1_coco_{arm}_N44_s{s}.cmd", "w").write(c); n += 1
        sm = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 5 ", open(f"{OUT}/td1_coco_{arm}_N44_s42.cmd").read()).replace(f"{arm}_N44_s42", f"{arm}_smoke5_s42")
        assert "--stop_after_epoch 5 " in sm; open(f"{OUT}/td1_coco_{arm}_smoke5_s42.cmd", "w").write(sm); n += 1
    base = open(f"{C}/td1_coco_V6c1fK64apG0PS_N44_s42.cmd").read()
    g1 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 1 ", base).replace("--tag td1_coco_V6c1fK64apG0PS_N44_s42 ", "--tag td1_coco_V6c1fK64apG0PS_gateAB1_s42 ")
    assert "gateAB1" in g1 and "--stop_after_epoch 1 " in g1; open(f"{OUT}/td1_coco_V6c1fK64apG0PS_gateAB1_s42.cmd", "w").write(g1); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
