"""COCO C1 / C2 training (2026-10-22, addendum V): cell commands = the addendum-P COCO K64apG0 N44 commands (cmds_p_coco) with the adopted v6
recipe and the arm's caption cache:
  mscoco_clip_tokens_s1_s2list -> mscoco_clip_tokens_s1_v6c1 | _v6c2, captions_s2v3v5p.jsonl -> captions_axes_v6r3a.jsonl | captions_axes_v6r3b.jsonl,
  text_whiten_s2list_optTrain_localOnly.npz -> text_whiten_v6c1|c2_perSlot_optTrain.npz + --text_whiten_per_slot, --axis_center anchors -> none,
  tag S2listK64apG0 -> V6c1K64apG0PS | V6c2K64apG0PS.
Cells: C1 and C2, N44, seeds 42-44 (6). Smokes: the COCO text-OFF smoke on the C1 cache (must equal td1_coco_S2cK64G0OFF_N44_s42 epochs 0-1 so
the old OFF N44 runs are reused) and a 5-epoch ON smoke of C1 s42. Every referenced cache file must exist (run after the caches are built).
"""
import os, re, sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; PD = f"{TD}/stagePD"; OUT = f"{TD}/stageV6/cmds_coco"
ARMS = {"c1": ("v6c1", "captions_axes_v6r3a.jsonl", "V6c1K64apG0PS"), "c2": ("v6c2", "captions_axes_v6r3b.jsonl", "V6c2K64apG0PS")}


def swap(cmd, arm, on=True, check=True):
    suf, capf, tagarm = ARMS[arm]
    c = cmd.replace("mscoco_clip_tokens_s1_s2list/captions_s2v3v5p.jsonl", f"mscoco_clip_tokens_s1_{suf}/{capf}")
    c = c.replace("mscoco_clip_tokens_s1_s2list", f"mscoco_clip_tokens_s1_{suf}")
    if not on:                                                             # text-OFF smoke: the shared v6 whitening, recipe otherwise untouched
        c = c.replace(f"mscoco_clip_tokens_s1_{suf}/text_whiten_s2list_optTrain_localOnly.npz", f"mscoco_clip_tokens_s1_{suf}/text_whiten_{suf}_optTrain_localOnly.npz")
    if on:
        c, n = re.subn(r"(--text_whiten_npz \S+?)/text_whiten_s2list_optTrain_localOnly\.npz ", rf"\1/text_whiten_{suf}_perSlot_optTrain.npz --text_whiten_per_slot ", c)
        assert n == 1
        c = c.replace("--axis_center anchors ", "--axis_center none "); assert "--axis_center none " in c
    assert "s2list" not in c and "s2v3v5p" not in c, "old cache left"
    if check:
        for p in re.findall(r"/home/yschoi/gdna_cache_dense/\S+", c):
            assert os.path.exists(p), p
    return c


def main():
    check = "--no_check" not in sys.argv
    os.makedirs(OUT, exist_ok=True); n = 0
    for arm, (suf, capf, tagarm) in ARMS.items():
        for s in (42, 43, 44):
            src = open(f"{PD}/cmds_p_coco/td1_coco_S2listK64apG0_N44_s{s}.cmd").read()
            c = swap(src, arm, check=check).replace(f"--tag td1_coco_S2listK64apG0_N44_s{s} ", f"--tag td1_coco_{tagarm}_N44_s{s} ")
            assert f"--tag td1_coco_{tagarm}_N44_s{s} " in c
            open(f"{OUT}/td1_coco_{tagarm}_N44_s{s}.cmd", "w").write(c); n += 1
    off = open(f"{PD}/cmds_p_smoke/td1_coco_S2listK64G0OFF_smoke_s42.cmd").read()
    c = swap(off, "c1", on=False, check=check).replace("--tag td1_coco_S2listK64G0OFF_smoke_s42 ", "--tag td1_coco_V6c1K64G0OFF_smoke_s42 ")
    assert "V6c1K64G0OFF_smoke" in c; open(f"{OUT}/td1_coco_V6c1K64G0OFF_smoke_s42.cmd", "w").write(c); n += 1
    on = open(f"{OUT}/td1_coco_V6c1K64apG0PS_N44_s42.cmd").read()
    c = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 5 ", on).replace("V6c1K64apG0PS_N44_s42", "V6c1K64apG0PS_smoke5_s42")
    assert "--stop_after_epoch 5 " in c; open(f"{OUT}/td1_coco_V6c1K64apG0PS_smoke5_s42.cmd", "w").write(c); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
