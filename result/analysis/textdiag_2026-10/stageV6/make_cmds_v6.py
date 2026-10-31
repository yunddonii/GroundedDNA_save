"""axes_v6 training addendum (2026-10-22): cell commands for NUS-WIDE / Flickr25K on the v6 caches = the addendum P / Q commands
(K64apG0, MLP text adapters — addendum R2 rule result) with ONLY the caption cache swapped:
  <ds>_clip_tokens_s1_s2cond -> <ds>_clip_tokens_s1_v6, captions_s2v3v5d.jsonl -> captions_axes_v6r1.jsonl,
  text_whiten_s2cond_optTrain_localOnly.npz -> text_whiten_v6_optTrain_localOnly.npz, tag S2cond -> V6.
Arms: K64apG0 at the two registered lengths (NUS N9 / N14, Flickr N4 / N9) and the axis permutation K64apG0P (NUS N9, Flickr N4), seeds
42-44 = 18 cells; plus one text-OFF smoke per dataset (the OFF N9 command, stop after epoch 1) to test whether the old matched OFF runs can be
reused (OFF reads no captions). Every output command is checked: no "s2cond" left, every referenced cache file exists.
"""
import os, re

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; PD = f"{TD}/stagePD"; OUT = f"{TD}/stageV6/cmds"
SRC = {"nus": (f"{PD}/cmds_p", "td1_nus_S2condK64apG0", ["N9", "N14"], "N9", "td1_nus_S2condK64G0OFF_N9_s42"),
       "flickr": (f"{PD}/cmds_p_flickr", "td1_flickr_S2condK64apG0", ["N4", "N9"], "N4", "td1_flickr_S2condK64G0OFF_N9_s42")}


def swap(cmd):
    c = cmd.replace("_clip_tokens_s1_s2cond", "_clip_tokens_s1_v6").replace("captions_s2v3v5d.jsonl", "captions_axes_v6r1.jsonl")
    c = c.replace("text_whiten_s2cond_optTrain_localOnly.npz", "text_whiten_v6_optTrain_localOnly.npz")
    c = re.sub(r"(--tag td1_\w+?_)S2cond", r"\1V6", c)
    assert "s2cond" not in c.lower(), "s2cond left"
    for p in re.findall(r"/home/yschoi/gdna_cache_dense/\S+", c):
        assert os.path.exists(p), p
    return c


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, (d, stem, Ns, Np, off) in SRC.items():
        names = [f"{stem}_{N}_s{s}" for N in Ns for s in (42, 43, 44)] + [f"{stem}P_{Np}_s{s}" for s in (42, 43, 44)]
        for t in names:
            c = swap(open(f"{d}/{t}.cmd").read()); new = t.replace("S2cond", "V6")
            assert f"--tag {new} " in c, new
            open(f"{OUT}/{new}.cmd", "w").write(c); n += 1
        c = open(f"{d}/{off}.cmd").read().replace(off, off.replace("S2cond", "V6").replace("_N9_", "_smoke_"))
        c = re.sub(r"--stop_after_epoch \d+", "--stop_after_epoch 1", c); assert "--stop_after_epoch 1 " in c
        c = swap(c); t = off.replace("S2cond", "V6").replace("_N9_", "_smoke_")
        open(f"{OUT}/{t}.cmd", "w").write(c); n += 1
    print(n, "commands written to", OUT)


if __name__ == "__main__":
    main()
