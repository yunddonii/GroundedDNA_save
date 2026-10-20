"""Stage PD addendum L commands (user 2026-10-16 "1-3을 바로 진행"): matched text-OFF for K64apG0 and the NUS / N39 extensions.
  1. COCO N44  K64G0OFF  = S2c + K64 + G0 + --disable_text_supervision (+ epoch ckpts)     (P-TXT reference for K64apG0 N44)
  2. NUS  N9   K64apG0   = S2c + K64 + PD1m + anchor term + G0 (+ epoch ckpts);  NUS N9 K64G0OFF (its matched OFF)
  3. COCO N39  K64apG0   (stability length)
  smoke: Flickr N4 s42 K64G0OFF (the OFF path is new on the S2c recipe)."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; S2 = os.path.join(TD, "stageS2", "cmds")
OUT = os.path.join(TD, "stagePD", "cmds_l"); os.makedirs(OUT, exist_ok=True)
PD1M = ["--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "postmask"]
ANC = ["--lambda_anchor_distill", "1.0"]; G0 = ["--disable_global_gate"]; OFF = ["--disable_text_supervision"]; E = ["--epoch_checkpoint_every", "5"]


def retag(c, o, n):
    assert c.count(f"--tag {o} ") == 1; return c.replace(f"--tag {o} ", f"--tag {n} ", 1)


def base(ds, n, s):
    c = open(f"{S2}/td1_{ds}_S2c_N{n}_s{s}.cmd").read().strip()
    assert c.count("--codebook_size 128 ") == 1 and "--free_router" not in c and "--disable_global_gate" not in c and "--disable_text_supervision" not in c
    return c.replace("--codebook_size 128 ", "--codebook_size 64 ")


def write(ds, n, s, arm, extra):
    c = retag(base(ds, n, s), f"td1_{ds}_S2c_N{n}_s{s}", f"td1_{ds}_S2c{arm}_N{n}_s{s}") + " " + " ".join(extra + E)
    open(f"{OUT}/td1_{ds}_S2c{arm}_N{n}_s{s}.cmd", "w").write(c + "\n")


for s in (42, 43, 44):
    write("coco", 44, s, "K64G0OFF", G0 + OFF)
    write("nus", 9, s, "K64apG0", PD1M + ANC + G0)
    write("nus", 9, s, "K64G0OFF", G0 + OFF)
    write("coco", 39, s, "K64apG0", PD1M + ANC + G0)
sm = retag(base("flickr", 4, 42), "td1_flickr_S2c_N4_s42", "td1_flickr_PDLoffsmoke_s42") + " " + " ".join(G0 + OFF + E)
open(f"{OUT}/td1_flickr_PDLoffsmoke_s42.cmd", "w").write(sm + "\n")
print("12 cells + smoke")
