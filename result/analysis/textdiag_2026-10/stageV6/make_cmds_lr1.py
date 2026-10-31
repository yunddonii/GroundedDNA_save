"""Addendum LR1 (2026-10-26): the adopted-recipe commands with --lr_schedule_horizon N+1 instead of 60.
  NUS / Flickr: cmds_v6f/td1_{nus,flickr}_V6fK64apG0PS_N9_s4x.cmd  -> V6fK64apG0PSL_N9, horizon 10
  COCO:         cmds_c1f/td1_coco_V6c1fK64apG0PS_N44_s4x.cmd      -> V6c1fK64apG0PSL_N44, horizon 45
"""
import os

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; OUT = f"{V}/cmds_lr1"
SRC = [("cmds_v6f", "nus", "V6fK64apG0PS", 9), ("cmds_v6f", "flickr", "V6fK64apG0PS", 9), ("cmds_c1f", "coco", "V6c1fK64apG0PS", 44)]


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for d, ds, arm, N in SRC:
        for s in (42, 43, 44):
            t = f"td1_{ds}_{arm}_N{N}_s{s}"; c = open(f"{V}/{d}/{t}.cmd").read()
            assert c.count("--lr_schedule_horizon 60 ") == 1 and f"--stop_after_epoch {N} " in c and f"--sinkhorn_schedule_horizon {N + 1} " in c
            c = c.replace("--lr_schedule_horizon 60 ", f"--lr_schedule_horizon {N + 1} ").replace(f"--tag {t} ", f"--tag td1_{ds}_{arm}L_N{N}_s{s} ")
            assert f"{arm}L_N{N}_s{s} " in c
            open(f"{OUT}/td1_{ds}_{arm}L_N{N}_s{s}.cmd", "w").write(c); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
