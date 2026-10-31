"""Addendum W (2026-10-22): the adopted v6 recipe on the FILLED NUS-WIDE / Flickr25K caches (has_text 100 %). Commands:
  arm  V6fK64apG0PS  = the addendum-U arm commands (cmds_u) with <ds>_clip_tokens_s1_v6 -> _v6f and text_whiten_v6_perSlot -> text_whiten_v6f_perSlot;
  perm V6fK64apG0PSP = the addendum-T permutation commands (cmds, --text_slot_permutation 1,2,3,0) with the same recipe delta as addendum U
                       (--axis_center none, per-slot whitening) and the v6f cache;
  OFF smokes        = the addendum-T OFF smokes with the v6f cache (shared v6f whitening; text-OFF reads no captions);
  ON smoke          = NUS arm N9 s42 stopped after epoch 5.
Every referenced cache file must exist; no "_v6/" or "text_whiten_v6_" token may remain.
"""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; OUT = f"{V}/cmds_v6f"


def to_v6f(c):
    c = re.sub(r"_clip_tokens_s1_v6([/ ])", r"_clip_tokens_s1_v6f\1", c)
    c = c.replace("/text_whiten_v6_perSlot_optTrain.npz", "/text_whiten_v6f_perSlot_optTrain.npz").replace("/text_whiten_v6_optTrain_localOnly.npz", "/text_whiten_v6f_optTrain_localOnly.npz")
    assert "_clip_tokens_s1_v6/" not in c and "_clip_tokens_s1_v6 " not in c and "text_whiten_v6_" not in c, "v6 token left"
    for p in re.findall(r"/home/yschoi/gdna_cache_dense/\S+", c):
        assert os.path.exists(p), p
    return c


def ps(c):
    c = c.replace("--axis_center anchors ", "--axis_center none ")
    c, n = re.subn(r"(--text_whiten_npz \S+?)/text_whiten_v6_optTrain_localOnly\.npz ", r"\1/text_whiten_v6_perSlot_optTrain.npz --text_whiten_per_slot ", c)
    assert n == 1 and "--axis_center none " in c
    return c


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, Ns, Np in (("nus", ("N9", "N14"), "N9"), ("flickr", ("N4", "N9"), "N4")):
        for s in (42, 43, 44):
            for N in Ns:
                src = open(f"{V}/cmds_u/td1_{ds}_V6K64apG0PS_{N}_s{s}.cmd").read()
                c = to_v6f(src).replace(f"--tag td1_{ds}_V6K64apG0PS_{N}_s{s} ", f"--tag td1_{ds}_V6fK64apG0PS_{N}_s{s} ")
                assert f"V6fK64apG0PS_{N}_s{s} " in c; open(f"{OUT}/td1_{ds}_V6fK64apG0PS_{N}_s{s}.cmd", "w").write(c); n += 1
            src = open(f"{V}/cmds/td1_{ds}_V6K64apG0P_{Np}_s{s}.cmd").read()
            assert re.search(r"--text_slot_permutation 1,2,3,0(\s|$)", src)
            c = to_v6f(ps(src)).replace(f"--tag td1_{ds}_V6K64apG0P_{Np}_s{s} ", f"--tag td1_{ds}_V6fK64apG0PSP_{Np}_s{s} ")
            assert f"V6fK64apG0PSP_{Np}_s{s} " in c; open(f"{OUT}/td1_{ds}_V6fK64apG0PSP_{Np}_s{s}.cmd", "w").write(c); n += 1
        off = open(f"{V}/cmds/td1_{ds}_V6K64G0OFF_smoke_s42.cmd").read()
        c = to_v6f(off).replace(f"--tag td1_{ds}_V6K64G0OFF_smoke_s42 ", f"--tag td1_{ds}_V6fK64G0OFF_smoke_s42 ")
        assert "V6fK64G0OFF_smoke" in c; open(f"{OUT}/td1_{ds}_V6fK64G0OFF_smoke_s42.cmd", "w").write(c); n += 1
    on = open(f"{OUT}/td1_nus_V6fK64apG0PS_N9_s42.cmd").read()
    c = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 5 ", on).replace("V6fK64apG0PS_N9_s42", "V6fK64apG0PS_smoke5_s42")
    assert "--stop_after_epoch 5 " in c; open(f"{OUT}/td1_nus_V6fK64apG0PS_smoke5_s42.cmd", "w").write(c); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
