"""Addendum P commands, MS-COCO (2026-10-20): the addenda K / L / N COCO commands with the s2list cache (slot 2 = v5p C_other_things;
slots 0 / 1 / 3 / 4 = v3). Only the cache paths and the tag change (asserted). Smokes: text-OFF N44 stopped after epoch 1 (bit-identity with
td1_coco_S2cK64G0OFF_N44_s42) and text-ON N44 stopped after epoch 4 (eval columns, e004)."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD"; D = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_"
OLD = [f"{D}s2cap/captions_s2v3.jsonl", f"{D}s2cap/text_whiten_s2cap_optTrain_localOnly.npz", f"{D}s2cap "]
NEW = [f"{D}s2list/captions_s2v3v5p.jsonl", f"{D}s2list/text_whiten_s2list_optTrain_localOnly.npz", f"{D}s2list "]
for p in NEW:
    assert os.path.exists(p.strip()), p


def conv(src, old_tag, new_tag, extra=()):
    c = open(src).read().strip() + " "
    for o, n, k in zip(OLD, NEW, (1, 1, 2)):
        assert c.count(o) == k, (src, o, c.count(o)); c = c.replace(o, n)
    assert "s2cap" not in c, src
    assert c.count(f"--tag {old_tag} ") == 1; c = c.replace(f"--tag {old_tag} ", f"--tag {new_tag} ")
    for o, n in extra:
        assert c.count(o) == 1, (src, o); c = c.replace(o, n)
    return c.strip() + "\n"


os.makedirs(f"{TD}/cmds_p_coco", exist_ok=True); os.makedirs(f"{TD}/cmds_p_smoke", exist_ok=True); n = 0
for s in (42, 43, 44):
    for src_dir, arm, N in (("cmds_k", "K64apG0", 44), ("cmds_l", "K64apG0", 39), ("cmds_n", "K64apG0P", 44)):
        old = f"td1_coco_S2c{arm}_N{N}_s{s}"; new = f"td1_coco_S2list{arm}_N{N}_s{s}"
        open(f"{TD}/cmds_p_coco/{new}.cmd", "w").write(conv(f"{TD}/{src_dir}/{old}.cmd", old, new)); n += 1
old = "td1_coco_S2cK64G0OFF_N44_s42"
open(f"{TD}/cmds_p_smoke/td1_coco_S2listK64G0OFF_smoke_s42.cmd", "w").write(
    conv(f"{TD}/cmds_l/{old}.cmd", old, "td1_coco_S2listK64G0OFF_smoke_s42", [("--stop_after_epoch 44 ", "--stop_after_epoch 1 ")]))
old = "td1_coco_S2cK64apG0_N44_s42"
open(f"{TD}/cmds_p_smoke/td1_coco_S2listK64apG0_smoke5_s42.cmd", "w").write(
    conv(f"{TD}/cmds_k/{old}.cmd", old, "td1_coco_S2listK64apG0_smoke5_s42", [("--stop_after_epoch 44 ", "--stop_after_epoch 4 ")]))
print(n, "cells + 2 smokes")
