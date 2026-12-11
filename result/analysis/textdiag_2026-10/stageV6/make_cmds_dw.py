"""Addendum DW (2026-11-01): seed-42 screen commands on the working-selection parents (COCO T10W15 N44, NUS base N9, Flickr base N9), each the
parent's exact command + --ema_writer notext and a new tag; seeds 43-44 are written only after the pre-registered seed-42 gate passes."""
import os, re, sys

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; OUT = f"{V}/cmds_dw"
PARENTS = [("coco", f"{V}/cmds_lam", "V6c1fK64apG0PSLT10W15", 44), ("nus", f"{V}/cmds_v6f", "V6fK64apG0PS", 9), ("flickr", f"{V}/cmds_v6f", "V6fK64apG0PS", 9)]


def main(seeds):
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, cdir, arm, N in PARENTS:
        for s in seeds:
            t0 = f"td1_{ds}_{arm}_N{N}_s{s}"; c = open(f"{cdir}/{t0}.cmd").read()
            assert c.count(f"--tag {t0} ") == 1 and c.count(f"--stop_after_epoch {N} ") == 1 and "--ema_writer" not in c
            assert "--hash_target_mode siglip_cos" in c and "--no_gumbel_softmax" in c and "--num_semantic_parts 5" in c
            t = f"td1_{ds}_{arm}DW_N{N}_s{s}"
            a = c.replace(f"--tag {t0} ", f"--tag {t} ").replace(f"--stop_after_epoch {N} ", f"--stop_after_epoch {N} --ema_writer notext ")
            open(f"{OUT}/{t}.cmd", "w").write(a); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main([int(x) for x in (sys.argv[1:] or ["42"])])
