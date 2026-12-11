"""Addendum R2 commands (2026-10-21): the addendum-R arm commands + --text_adapter_proj per_slot (tag CA -> CAS); gate G1b = the addendum-R
NUS s42 arm command stopped after epoch 1; G2 = the NUS R2 arm stopped after epoch 4. Only the flag, tag and length change (asserted)."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD"
os.makedirs(f"{TD}/cmds_r2", exist_ok=True); n = 0
for ds, arm, N in (("nus", "S2condK64apG0", 9), ("flickr", "S2condK64apG0", 9), ("coco", "S2listK64apG0", 44)):
    for s in (42, 43, 44):
        old = f"td1_{ds}_{arm}CA_N{N}_s{s}"; new = f"td1_{ds}_{arm}CAS_N{N}_s{s}"
        c = open(f"{TD}/cmds_r/{old}.cmd").read().strip()
        assert c.count(f"--tag {old} ") == 1 and "text_adapter_proj" not in c and c.count("--text_adapter_form clip_adapter") == 1
        open(f"{TD}/cmds_r2/{new}.cmd", "w").write(c.replace(f"--tag {old} ", f"--tag {new} ") + " --text_adapter_proj per_slot\n"); n += 1
base = open(f"{TD}/cmds_r/td1_nus_S2condK64apG0CA_N9_s42.cmd").read().strip()
assert base.count("--stop_after_epoch 9 ") == 1
g1b = base.replace("--tag td1_nus_S2condK64apG0CA_N9_s42 ", "--tag td1_nus_S2condK64apG0CA_gateR2_s42 ").replace("--stop_after_epoch 9 ", "--stop_after_epoch 1 ")
open(f"{TD}/cmds_r2/td1_nus_S2condK64apG0CA_gateR2_s42.cmd", "w").write(g1b + "\n")
g2 = base.replace("--tag td1_nus_S2condK64apG0CA_N9_s42 ", "--tag td1_nus_S2condK64apG0CAS_smoke5_s42 ").replace("--stop_after_epoch 9 ", "--stop_after_epoch 4 ")
open(f"{TD}/cmds_r2/td1_nus_S2condK64apG0CAS_smoke5_s42.cmd", "w").write(g2 + " --text_adapter_proj per_slot\n")
gm = open(f"{TD}/cmds_r/td1_nus_S2condK64apG0_gateR_s42.cmd").read().strip().replace("--tag td1_nus_S2condK64apG0_gateR_s42 ", "--tag td1_nus_S2condK64apG0_gateR2m_s42 ")
open(f"{TD}/cmds_r2/td1_nus_S2condK64apG0_gateR2m_s42.cmd", "w").write(gm + "\n")
print(n, "cells + 3 gate/smoke commands")
