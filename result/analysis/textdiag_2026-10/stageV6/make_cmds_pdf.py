"""Addendum PDF (2026-10-29; copy of make_cmds_pds.py with only the Flickr set): PDF (Flickr V6fK64apG0PSPDT N9) = cmds_v6f base + --routing_plan_detach_pool.
Original header of make_cmds_pds.py:
Addenda PDS + PDN (2026-10-29; copy of make_cmds_pdt.py), no new term, no source change:
  PDS (COCO V6c1fK64apG0PSPDTS N44) = cmds_c1f base + --routing_plan_detach_pool --plan_distill_select kl_lowest --plan_distill_keep 0.5
  PDN (NUS  V6fK64apG0PSPDT  N9)  = cmds_v6f base + --routing_plan_detach_pool
plus per dataset the G1 gate (the unchanged base command, stop after epoch 1) and one 5-epoch smoke (s42).
Usage: make_cmds_pds.py  -> cmds_pds/ (COCO N44 s42-44 + smoke + gate) and cmds_pdn/ (NUS N9 s42-44 + smoke + gate)."""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"
SETS = [  # (out dir, base cmd dir, ds, base arm, N, arm suffix, delta, lambda_w, gate tag)
    ("cmds_pdf", "cmds_v6f", "flickr", "V6fK64apG0PS", 9, "PDT", "--routing_plan_detach_pool", "0.15", "gatePDF1"),
]


def main():
    for out, cdir, ds, base, N, suf, delta, lw, gate in SETS:
        OUT = f"{V}/{out}"; os.makedirs(OUT, exist_ok=True); n = 0
        for s in (42, 43, 44):
            t0 = f"td1_{ds}_{base}_N{N}_s{s}"; c = open(f"{V}/{cdir}/{t0}.cmd").read()
            assert c.count(f"--tag {t0} ") == 1 and c.count("\n") <= 1
            assert "--routing_plan_detach_pool" not in c and "plan_distill_select" not in c and f"--lambda_wasserstein {lw} " in c
            assert "--free_router anchors" in c and "--lambda_plan_distill 1.0" in c
            assert "--slot_sequential_residual" not in c and "--route_global_text" not in c and "--use_per_cb_attn_pool" not in c
            assert "--routing_space" not in c and "--router_type" not in c
            assert "--hash_target_mode siglip_cos" in c and "--no_gumbel_softmax" in c and "--num_semantic_parts 5" in c and "--num_codebooks 5" in c
            assert c.count(f"--stop_after_epoch {N} ") == 1
            if s == 42:
                g1 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 1 ", c).replace(f"--tag {t0} ", f"--tag td1_{ds}_{base}_{gate}_s42 ")
                assert gate in g1 and "--stop_after_epoch 1 " in g1
                open(f"{OUT}/td1_{ds}_{base}_{gate}_s42.cmd", "w").write(g1); n += 1
            t = f"td1_{ds}_{base}{suf}_N{N}_s{s}"
            a = c.rstrip("\n").replace(f"--tag {t0} ", f"--tag {t} ") + f" {delta}\n"
            open(f"{OUT}/{t}.cmd", "w").write(a); n += 1
            if s == 42:
                sm = a.replace(f"--tag {t} ", f"--tag td1_{ds}_{base}{suf}_smoke5_s42 ").replace(f"--stop_after_epoch {N} ", "--stop_after_epoch 5 ")
                assert f"{suf}_smoke5_s42 " in sm and "--stop_after_epoch 5 " in sm
                open(f"{OUT}/td1_{ds}_{base}{suf}_smoke5_s42.cmd", "w").write(sm); n += 1
        print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
