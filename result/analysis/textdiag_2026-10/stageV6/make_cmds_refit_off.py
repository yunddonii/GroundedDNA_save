"""Addendum TEST-OFF (2026-10-30, branch A): full-train refit commands of the matched text-OFF models (the P2 comparators of the v6 base),
same transform as cmds_refit_nf / cmds_refit_coco (tag +RF, no --eval, selection_mode refit, val_split_ratio 0.0, --final_epoch_eval),
seeds 42-44, plus a 1-epoch refit smoke per dataset (s42).
  COCO   stagePD/cmds_l/td1_coco_S2cK64G0OFF_N44        -> td1_coco_S2cK64G0OFFRF_N44
  NUS    stagePD/cmds_l/td1_nus_S2cK64G0OFF_N9          -> td1_nus_S2cK64G0OFFRF_N9
  Flickr stagePD/cmds_p_flickr/td1_flickr_S2condK64G0OFF_N9 -> td1_flickr_S2condK64G0OFFRF_N9"""
import os

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; OUT = f"{TD}/stageV6/cmds_refit_off"
SETS = [("coco", "S2cK64G0OFF", 44, "stagePD/cmds_l"), ("nus", "S2cK64G0OFF", 9, "stagePD/cmds_l"), ("flickr", "S2condK64G0OFF", 9, "stagePD/cmds_p_flickr")]


def refit(c, t0, t):
    assert c.count(f"--tag {t0} ") == 1 and c.count(" --eval ") == 1 and c.count("--selection_mode select ") == 1 and c.count("--val_split_ratio 0.1 ") == 1
    assert "--final_epoch_eval" not in c and "--disable_text_supervision" in c and "--hash_target_mode siglip_cos" in c and "--no_gumbel_softmax" in c
    assert "--num_semantic_parts 5" in c and "--num_codebooks 5" in c
    a = (c.rstrip("\n").replace(f"--tag {t0} ", f"--tag {t} ").replace(" --eval ", " ").replace("--selection_mode select ", "--selection_mode refit ")
         .replace("--val_split_ratio 0.1 ", "--val_split_ratio 0.0 ") + " --final_epoch_eval\n")
    return a


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, arm, N, src in SETS:
        for s in (42, 43, 44):
            t0 = f"td1_{ds}_{arm}_N{N}_s{s}"; t = f"td1_{ds}_{arm}RF_N{N}_s{s}"
            a = refit(open(f"{TD}/{src}/{t0}.cmd").read(), t0, t); open(f"{OUT}/{t}.cmd", "w").write(a); n += 1
            if s == 42:
                sm = a.replace(f"--tag {t} ", f"--tag td1_{ds}_{arm}RF_smoke1_s42 ").replace(f"--stop_after_epoch {N} ", "--stop_after_epoch 1 ")
                assert "--stop_after_epoch 1 " in sm; open(f"{OUT}/td1_{ds}_{arm}RF_smoke1_s42.cmd", "w").write(sm); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
