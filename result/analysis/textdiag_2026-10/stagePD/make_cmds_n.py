"""Stage PD addendum N, part C commands: K64apG0P = K64apG0 + --text_slot_permutation 1,2,3,0 (COCO N44, NUS N9, seeds 42-44);
smoke = Flickr N4 s42 K64 + PD1m + anchor term + G0 + permutation + epoch ckpts."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; S = os.path.join(TD, "stagePD")
OUT = os.path.join(S, "cmds_n"); os.makedirs(OUT, exist_ok=True)
P = ["--text_slot_permutation", "1,2,3,0"]


def retag(c, o, n):
    assert c.count(f"--tag {o} ") == 1; return c.replace(f"--tag {o} ", f"--tag {n} ", 1)


for s in (42, 43, 44):
    for ds, n, src in (("coco", 44, "cmds_k"), ("nus", 9, "cmds_l")):
        c = open(f"{S}/{src}/td1_{ds}_S2cK64apG0_N{n}_s{s}.cmd").read().strip()
        assert "--text_slot_permutation" not in c and "--disable_global_gate" in c and "--lambda_anchor_distill 1.0" in c
        c = retag(c, f"td1_{ds}_S2cK64apG0_N{n}_s{s}", f"td1_{ds}_S2cK64apG0P_N{n}_s{s}") + " " + " ".join(P)
        open(f"{OUT}/td1_{ds}_S2cK64apG0P_N{n}_s{s}.cmd", "w").write(c + "\n")
sm = open(f"{S}/cmds_g/td1_flickr_PDGsmoke_s42.cmd").read().strip()
sm = retag(sm, "td1_flickr_PDGsmoke_s42", "td1_flickr_PDNsmoke_s42") + " " + " ".join(["--lambda_anchor_distill", "1.0", "--disable_global_gate"] + P)
open(f"{OUT}/td1_flickr_PDNsmoke_s42.cmd", "w").write(sm + "\n")
print("6 cells + smoke")
