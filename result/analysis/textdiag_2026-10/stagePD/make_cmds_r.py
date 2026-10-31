"""Addendum R commands (2026-10-21): the addendum P / Q K64apG0 commands + the CLIP-style text adapter flags; only the flags and the
tag change (asserted). G1 gate = the unchanged NUS default command stopped after epoch 1 (tag ..._gateR_s42); G2 smoke = the NUS arm stopped
after epoch 4."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD"
FLAGS = "--text_adapter_form clip_adapter --text_adapter_bottleneck 128 --text_adapter_alpha 0.2"
SRC = [("cmds_p", "td1_nus_S2condK64apG0_N9", "td1_nus_S2condK64apG0CA_N9"),
       ("cmds_p_flickr", "td1_flickr_S2condK64apG0_N9", "td1_flickr_S2condK64apG0CA_N9"),
       ("cmds_p_coco", "td1_coco_S2listK64apG0_N44", "td1_coco_S2listK64apG0CA_N44")]


def conv(path, old_tag, new_tag, add=FLAGS, extra=()):
    c = open(path).read().strip()
    assert "text_adapter_form" not in c and c.count(f"--tag {old_tag} ") == 1, path
    c = c.replace(f"--tag {old_tag} ", f"--tag {new_tag} ")
    for o, n in extra:
        assert c.count(o) == 1, (path, o); c = c.replace(o, n)
    return (c + (" " + add if add else "")).strip() + "\n"


os.makedirs(f"{TD}/cmds_r", exist_ok=True); n = 0
for d, old, new in SRC:
    for s in (42, 43, 44):
        open(f"{TD}/cmds_r/{new}_s{s}.cmd", "w").write(conv(f"{TD}/{d}/{old}_s{s}.cmd", f"{old}_s{s}", f"{new}_s{s}")); n += 1
stop = [("--stop_after_epoch 9 ", "--stop_after_epoch 1 ")]
open(f"{TD}/cmds_r/td1_nus_S2condK64apG0_gateR_s42.cmd", "w").write(
    conv(f"{TD}/cmds_p/td1_nus_S2condK64apG0_N9_s42.cmd", "td1_nus_S2condK64apG0_N9_s42", "td1_nus_S2condK64apG0_gateR_s42", add="", extra=stop))
open(f"{TD}/cmds_r/td1_nus_S2condK64apG0CA_smoke5_s42.cmd", "w").write(
    conv(f"{TD}/cmds_p/td1_nus_S2condK64apG0_N9_s42.cmd", "td1_nus_S2condK64apG0_N9_s42", "td1_nus_S2condK64apG0CA_smoke5_s42",
         extra=[("--stop_after_epoch 9 ", "--stop_after_epoch 4 ")]))
print(n, "cells + gate + smoke")
