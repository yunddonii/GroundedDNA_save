"""Addendum U (2026-10-22): per-slot fixed-statistic centering arm on the v6 base. Each arm command = the v6 base command (make_cmds_v6.py) with
exactly this delta: --axis_center anchors -> none; --text_whiten_npz <cache>/text_whiten_v6_optTrain_localOnly.npz ->
<cache>/text_whiten_v6_perSlot_optTrain.npz plus --text_whiten_per_slot; tag V6K64apG0 -> V6K64apG0PS. Cells: NUS N9 / N14, Flickr N4 / N9,
seeds 42-44 (12). Gate commands: G1 = the v6 base NUS N9 s42 command stopped after epoch 1 (must reproduce the base cell's epochs 0-1 after
the source change); G2 = the arm NUS N9 s42 command stopped after epoch 5 (eval at e004, epoch checkpoint).
"""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; C = f"{V}/cmds"; OUT = f"{V}/cmds_u"


def arm(cmd):
    c = cmd.replace("--axis_center anchors ", "--axis_center none ")
    c, n = re.subn(r"(--text_whiten_npz \S+?)/text_whiten_v6_optTrain_localOnly\.npz ", r"\1/text_whiten_v6_perSlot_optTrain.npz --text_whiten_per_slot ", c)
    assert n == 1 and "--axis_center none " in c and c.count("--text_whiten_per_slot") == 1
    c = re.sub(r"(--tag td1_\w+?_)V6K64apG0_", r"\1V6K64apG0PS_", c); assert "V6K64apG0PS_" in c
    for p in re.findall(r"/home/yschoi/gdna_cache_dense/\S+", c):
        assert os.path.exists(p), p
    return c


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, Ns in (("nus", ("N9", "N14")), ("flickr", ("N4", "N9"))):
        for N in Ns:
            for s in (42, 43, 44):
                t = f"td1_{ds}_V6K64apG0_{N}_s{s}"; c = arm(open(f"{C}/{t}.cmd").read())
                open(f"{OUT}/{t.replace('V6K64apG0_', 'V6K64apG0PS_')}.cmd", "w").write(c); n += 1
    base = open(f"{C}/td1_nus_V6K64apG0_N9_s42.cmd").read()
    g1 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 1 ", base).replace("--tag td1_nus_V6K64apG0_N9_s42 ", "--tag td1_nus_V6K64apG0_gateU1_s42 ")
    assert "--stop_after_epoch 1 " in g1 and "gateU1" in g1; open(f"{OUT}/td1_nus_V6K64apG0_gateU1_s42.cmd", "w").write(g1)
    g2 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 5 ", arm(base)).replace("V6K64apG0PS_N9_s42", "V6K64apG0PS_smoke5_s42")
    assert "--stop_after_epoch 5 " in g2 and "smoke5" in g2; open(f"{OUT}/td1_nus_V6K64apG0PS_smoke5_s42.cmd", "w").write(g2)
    print(n + 2, "commands in", OUT)


if __name__ == "__main__":
    main()
