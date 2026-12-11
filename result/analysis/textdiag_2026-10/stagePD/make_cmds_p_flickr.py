"""Addendum Q commands, Flickr25K (2026-10-20): the Flickr K64apG0 recipe of the addenda L / N smokes (td1_flickr_PDNsmoke_s42 =
K64apG0P N4; td1_flickr_PDLoffsmoke_s42 = K64G0OFF N4) on the s2cond cache (slot 2 = v5d condition, slot 4 = v5d scene, option B).
Changed (asserted): cache paths, tag, seed, and for N9 the length (--stop_after_epoch 9 --sinkhorn_schedule_horizon 10); K64apG0 = the
permuted smoke command without --text_slot_permutation. 15 cells: K64apG0 N4 / N9, K64apG0P N4, K64G0OFF N4 / N9, seeds 42-44."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD"; D = "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_"
OLD = [f"{D}s2cap/captions_s2v3.jsonl", f"{D}s2cap/text_whiten_s2cap_optTrain_localOnly.npz", f"{D}s2cap "]
NEW = [f"{D}s2cond/captions_s2v3v5d.jsonl", f"{D}s2cond/text_whiten_s2cond_optTrain_localOnly.npz", f"{D}s2cond "]
for p in NEW:
    assert os.path.exists(p.strip()), p


def sub(c, o, n, k=1):
    assert c.count(o) == k, (o, c.count(o)); return c.replace(o, n)


def build(src, old_tag, new_tag, seed, N, drop_perm):
    c = open(src).read().strip() + " "
    for o, n, k in zip(OLD, NEW, (1, 1, 2)):
        c = sub(c, o, n, k)
    assert "s2cap" not in c
    c = sub(c, f"--tag {old_tag} ", f"--tag {new_tag} ")
    c = sub(c, "--random_seed 42 ", f"--random_seed {seed} ")
    if N == 9:
        c = sub(c, "--stop_after_epoch 4 ", "--stop_after_epoch 9 "); c = sub(c, "--sinkhorn_schedule_horizon 5 ", "--sinkhorn_schedule_horizon 10 ")
    if drop_perm:
        c = sub(c, "--text_slot_permutation 1,2,3,0 ", "")
    return c.strip() + "\n"


os.makedirs(f"{TD}/cmds_p_flickr", exist_ok=True); n = 0
P, F = f"{TD}/cmds_n/td1_flickr_PDNsmoke_s42.cmd", f"{TD}/cmds_l/td1_flickr_PDLoffsmoke_s42.cmd"
for s in (42, 43, 44):
    for arm, src, old, N, drop in (("K64apG0", P, "td1_flickr_PDNsmoke_s42", 4, True), ("K64apG0", P, "td1_flickr_PDNsmoke_s42", 9, True),
                                   ("K64apG0P", P, "td1_flickr_PDNsmoke_s42", 4, False), ("K64G0OFF", F, "td1_flickr_PDLoffsmoke_s42", 4, False),
                                   ("K64G0OFF", F, "td1_flickr_PDLoffsmoke_s42", 9, False)):
        t = f"td1_flickr_S2cond{arm}_N{N}_s{s}"
        open(f"{TD}/cmds_p_flickr/{t}.cmd", "w").write(build(src, old, t, s, N, drop)); n += 1
print(n, "cells")
