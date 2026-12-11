import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; OUT = os.path.join(TD, "stagePD", "cmds_g"); os.makedirs(OUT, exist_ok=True)
PD1M = ["--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "postmask"]; E = ["--epoch_checkpoint_every", "5"]
def retag(c, o, n):
    assert c.count(f"--tag {o} ") == 1; return c.replace(f"--tag {o} ", f"--tag {n} ", 1)
def base(ds, n, s):
    c = open(f"{TD}/stageS2/cmds/td1_{ds}_S2c_N{n}_s{s}.cmd").read().strip(); assert c.count("--codebook_size 128 ") == 1 and "--free_router" not in c
    return c.replace("--codebook_size 128 ", "--codebook_size 64 ")
for s in (42, 43, 44):
    open(f"{OUT}/td1_coco_S2cK64_N44_s{s}.cmd", "w").write(retag(base("coco", 44, s), f"td1_coco_S2c_N44_s{s}", f"td1_coco_S2cK64_N44_s{s}") + " " + " ".join(E) + "\n")
    open(f"{OUT}/td1_coco_S2cK64m_N44_s{s}.cmd", "w").write(retag(base("coco", 44, s), f"td1_coco_S2c_N44_s{s}", f"td1_coco_S2cK64m_N44_s{s}") + " " + " ".join(PD1M + E) + "\n")
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(f"{OUT}/td1_flickr_PDgate7_s42.cmd", "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_PDgate7_s42") + "\n")
open(f"{OUT}/td1_flickr_PDGsmoke_s42.cmd", "w").write(retag(base("flickr", 4, 42), "td1_flickr_S2c_N4_s42", "td1_flickr_PDGsmoke_s42") + " " + " ".join(PD1M + E) + "\n")
print("6 cells + gate + smoke")
