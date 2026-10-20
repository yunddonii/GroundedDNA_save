"""Addendum P commands (NUS condition axis, 2026-10-20): the addendum-L/M/N NUS commands with the s2cond cache (slot 2 = C_condition,
slot 4 = v5d scene, option B). Only the three cache paths and the tag change (asserted). Smoke = the N9 command stopped after epoch 1
(horizon kept, so its epoch-1 row is comparable with the old N9 cell's)."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD"; D = "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_"
OLD = [f"{D}s2cap/captions_s2v3.jsonl", f"{D}s2cap/text_whiten_s2cap_optTrain_localOnly.npz", f"{D}s2cap "]
NEW = [f"{D}s2cond/captions_s2v3v5d.jsonl", f"{D}s2cond/text_whiten_s2cond_optTrain_localOnly.npz", f"{D}s2cond "]
for p in NEW:
    assert os.path.exists(p.strip()), p


def conv(src, old_tag, new_tag, extra=()):
    c = open(src).read().strip() + " "
    for o, n, k in zip(OLD, NEW, (1, 1, 2)):   # the cache dir appears twice: --eval_cache_dir and --siglip2_feature_cache_dir
        assert c.count(o) == k, (src, o, c.count(o)); c = c.replace(o, n)
    assert "s2cap" not in c, src
    assert c.count(f"--tag {old_tag} ") == 1; c = c.replace(f"--tag {old_tag} ", f"--tag {new_tag} ")
    for o, n in extra:
        assert c.count(o) == 1, (src, o); c = c.replace(o, n)
    return c.strip() + "\n"


os.makedirs(f"{TD}/cmds_p", exist_ok=True); os.makedirs(f"{TD}/cmds_p_smoke", exist_ok=True); n = 0
for s in (42, 43, 44):
    for src_dir, arm, N in (("cmds_l", "K64apG0", 9), ("cmds_m", "K64apG0", 14), ("cmds_n", "K64apG0P", 9), ("cmds_l", "K64G0OFF", 9), ("cmds_m", "K64G0OFF", 14)):
        old = f"td1_nus_S2c{arm}_N{N}_s{s}"; new = f"td1_nus_S2cond{arm}_N{N}_s{s}"
        open(f"{TD}/cmds_p/{new}.cmd", "w").write(conv(f"{TD}/{src_dir}/{old}.cmd", old, new)); n += 1
for arm in ("K64apG0", "K64G0OFF"):
    old = f"td1_nus_S2c{arm}_N9_s42"; new = f"td1_nus_S2cond{arm}_smoke_s42"
    open(f"{TD}/cmds_p_smoke/{new}.cmd", "w").write(conv(f"{TD}/cmds_l/{old}.cmd", old, new, [("--stop_after_epoch 9 ", "--stop_after_epoch 1 ")]))
print(n, "cells + 2 smokes")
