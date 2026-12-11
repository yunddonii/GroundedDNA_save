"""Stage PD addenda D/E. E: PD1m + --epoch_checkpoint_every 5 at COCO N44, NUS N19, Flickr N19, seeds 42-44 (N19 = the N9 command with
--stop_after_epoch 19 --sinkhorn_schedule_horizon 20). Gate td1_flickr_PDgate5_s42 (S1v Flickr seed 42 unchanged). Smoke td1_flickr_PDEsmoke_s42 =
Flickr N4 seed 42 + PD1m + epoch checkpoints. D: the offline-student job list (base run, variant, output run dir)."""
import os, re

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; S = os.path.join(TD, "stagePD")
OUT = os.path.join(S, "cmds_e"); os.makedirs(OUT, exist_ok=True)
E = ["--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "postmask", "--epoch_checkpoint_every", "5"]
S2B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
R = "/home/yschoi/GroundedDNA/result"


def retag(cmd, old, new):
    assert cmd.count(f"--tag {old} ") == 1
    return cmd.replace(f"--tag {old} ", f"--tag {new} ", 1)


def base(ds, n, s):
    c = open(f"{TD}/stageS2/cmds/td1_{ds}_S2c_N{n}_s{s}.cmd").read().strip()
    assert f"--stop_after_epoch {n} " in c + " " and "--free_router" not in c
    return c


k = 0
for ds, n_src, n in (("coco", 44, 44), ("nus", 9, 19), ("flickr", 9, 19)):
    for s in (42, 43, 44):
        c = base(ds, n_src, s)
        if n != n_src:
            assert c.count(f"--stop_after_epoch {n_src} ") == 1 and c.count(f"--sinkhorn_schedule_horizon {n_src + 1} ") == 1
            c = c.replace(f"--stop_after_epoch {n_src} ", f"--stop_after_epoch {n} ").replace(f"--sinkhorn_schedule_horizon {n_src + 1} ", f"--sinkhorn_schedule_horizon {n + 1} ")
        tag = f"td1_{ds}_S2cPD1mE_N{n}_s{s}"
        open(os.path.join(OUT, tag + ".cmd"), "w").write(retag(c, f"td1_{ds}_S2c_N{n_src}_s{s}", tag) + " " + " ".join(E) + "\n"); k += 1
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(os.path.join(OUT, "td1_flickr_PDgate5_s42.cmd"), "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_PDgate5_s42") + "\n")
smoke = retag(base("flickr", 4, 42), "td1_flickr_S2c_N4_s42", "td1_flickr_PDEsmoke_s42") + " " + " ".join(E)
open(os.path.join(OUT, "td1_flickr_PDEsmoke_s42.cmd"), "w").write(smoke + "\n")
# D: offline students on the S2c bases
jobs = []
for line in open(S2B):
    p = line.split()
    if len(p) == 4 and ((p[0] == "coco" and p[1] == "S2c_N44") or (p[0] == "nus" and p[1] == "S2c_N9")):
        ds, n = p[0], p[1].split("_")[1]; seed = p[2]
        pref = {"coco": "mscoco", "nus": "nuswide"}[ds]
        for v in ("U0", "U1", "U2", "Poff"):
            out = f"{R}/261014+{pref}_setting1_td1_{ds}_S2cOS{v}_{n}_s{seed}+bs+64+offline"
            jobs.append(f"{p[3]} {v} {out} {ds} S2cOS{v}_{n} {seed}")
jobs.sort(key=lambda j: (0 if " coco " in j else 1, j))
open(os.path.join(S, "offline_jobs_d.txt"), "w").write("\n".join(jobs) + "\n")
print(k, "E cells + gate + smoke;", len(jobs), "D offline jobs")
