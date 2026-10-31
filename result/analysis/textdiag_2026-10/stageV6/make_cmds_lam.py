"""Addendum LAM (2026-10-31; plan v5 stage B): the 2 x 2 loss-weight grid on each dataset's v6 base, the three grid points that differ from the
dataset's own setting, seeds 42-44, plus one 5-epoch smoke per dataset. Text trio (xmodal_commit, text_code_kl, text_hash_ntxent) = v, wasserstein = w."""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; OUT = f"{V}/cmds_lam"
SETS = [("coco", "cmds_c1f", "V6c1fK64apG0PS", 44, ("0.1", "0.05")), ("nus", "cmds_v6f", "V6fK64apG0PS", 9, ("0.05", "0.15")),
        ("flickr", "cmds_v6f", "V6fK64apG0PS", 9, ("0.05", "0.15"))]
GRID = [("0.05", "0.05", "T05W05"), ("0.05", "0.15", "T05W15"), ("0.1", "0.05", "T10W05"), ("0.1", "0.15", "T10W15")]
SMOKE = {"coco": "T05W05", "nus": "T10W05", "flickr": "T10W05"}


def setl(c, k, v):
    n = len(re.findall(rf"--{k} [0-9.]+ ", c)); assert n == 1, (k, n)
    return re.sub(rf"--{k} [0-9.]+ ", f"--{k} {v} ", c)


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, cdir, base, N, (bv, bw) in SETS:
        for s in (42, 43, 44):
            t0 = f"td1_{ds}_{base}_N{N}_s{s}"; c = open(f"{V}/{cdir}/{t0}.cmd").read()
            assert c.count(f"--tag {t0} ") == 1 and c.count(f"--stop_after_epoch {N} ") == 1
            for k in ("lambda_xmodal_commit", "lambda_text_code_kl", "lambda_text_hash_ntxent"):
                assert f"--{k} {bv} " in c, (ds, k)
            assert f"--lambda_wasserstein {bw} " in c
            assert "--hash_target_mode siglip_cos" in c and "--no_gumbel_softmax" in c and "--num_semantic_parts 5" in c and "--free_router anchors" in c
            for v, w, lab in GRID:
                if (v, w) == (bv, bw):
                    continue
                a = c
                for k in ("lambda_xmodal_commit", "lambda_text_code_kl", "lambda_text_hash_ntxent"):
                    a = setl(a, k, v)
                a = setl(a, "lambda_wasserstein", w)
                t = f"td1_{ds}_{base}L{lab}_N{N}_s{s}"; a = a.replace(f"--tag {t0} ", f"--tag {t} "); assert a != c
                open(f"{OUT}/{t}.cmd", "w").write(a); n += 1
                if s == 42 and lab == SMOKE[ds]:
                    sm = a.replace(f"--tag {t} ", f"--tag td1_{ds}_{base}L{lab}_smoke5_s42 ").replace(f"--stop_after_epoch {N} ", "--stop_after_epoch 5 ")
                    open(f"{OUT}/td1_{ds}_{base}L{lab}_smoke5_s42.cmd", "w").write(sm); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
