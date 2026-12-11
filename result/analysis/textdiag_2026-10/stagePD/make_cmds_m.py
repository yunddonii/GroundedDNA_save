"""Stage PD addendum M commands (user 2026-10-16 "B를 수행"): NUS second length N14 for K64apG0 and its matched text-OFF.
N14 = the addendum-L N9 command with --stop_after_epoch 14 --sinkhorn_schedule_horizon 15 (tag changed)."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; L = os.path.join(TD, "stagePD", "cmds_l")
OUT = os.path.join(TD, "stagePD", "cmds_m"); os.makedirs(OUT, exist_ok=True)
for s in (42, 43, 44):
    for arm in ("K64apG0", "K64G0OFF"):
        c = open(f"{L}/td1_nus_S2c{arm}_N9_s{s}.cmd").read().strip()
        assert c.count("--stop_after_epoch 9 ") == 1 and c.count("--sinkhorn_schedule_horizon 10 ") == 1
        assert c.count(f"--tag td1_nus_S2c{arm}_N9_s{s} ") == 1
        c = (c.replace("--stop_after_epoch 9 ", "--stop_after_epoch 14 ").replace("--sinkhorn_schedule_horizon 10 ", "--sinkhorn_schedule_horizon 15 ")
              .replace(f"--tag td1_nus_S2c{arm}_N9_s{s} ", f"--tag td1_nus_S2c{arm}_N14_s{s} "))
        open(f"{OUT}/td1_nus_S2c{arm}_N14_s{s}.cmd", "w").write(c + "\n")
print("6 cells")
