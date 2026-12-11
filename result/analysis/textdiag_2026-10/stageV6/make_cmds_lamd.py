"""Addendum LAMD (2026-10-31): per-dataset loss-weight search, single changes on each dataset's v6 base (seeds 42-44) + one 5-epoch smoke per dataset.
CBH / CBL = lambda_cibhash_ntxent x1.5 / x2/3; THH = lambda_text_hash_ntxent x2; TMH = lambda_xmodal_commit and lambda_text_code_kl x2."""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; OUT = f"{V}/cmds_lamd"
SETS = [("coco", "cmds_c1f", "V6c1fK64apG0PS", 44, {"cb": "1.5", "th": "0.1", "tm": "0.1"}),
        ("nus", "cmds_v6f", "V6fK64apG0PS", 9, {"cb": "1.5", "th": "0.05", "tm": "0.05"}),
        ("flickr", "cmds_v6f", "V6fK64apG0PS", 9, {"cb": "1.0", "th": "0.05", "tm": "0.05"})]
ARMS = {"coco": {"CBH": {"lambda_cibhash_ntxent": "2.25"}, "CBL": {"lambda_cibhash_ntxent": "1.0"}, "THH": {"lambda_text_hash_ntxent": "0.2"},
                 "TMH": {"lambda_xmodal_commit": "0.2", "lambda_text_code_kl": "0.2"}},
        "nus": {"CBH": {"lambda_cibhash_ntxent": "2.25"}, "CBL": {"lambda_cibhash_ntxent": "1.0"}, "THH": {"lambda_text_hash_ntxent": "0.1"},
                "TMH": {"lambda_xmodal_commit": "0.1", "lambda_text_code_kl": "0.1"}},
        "flickr": {"CBH": {"lambda_cibhash_ntxent": "1.5"}, "CBL": {"lambda_cibhash_ntxent": "0.67"}, "THH": {"lambda_text_hash_ntxent": "0.1"},
                   "TMH": {"lambda_xmodal_commit": "0.1", "lambda_text_code_kl": "0.1"}}}
SMOKE = {"coco": "CBH", "nus": "THH", "flickr": "TMH"}


def setl(c, k, v):
    n = len(re.findall(rf"--{k} [0-9.]+ ", c)); assert n == 1, (k, n)
    return re.sub(rf"--{k} [0-9.]+ ", f"--{k} {v} ", c)


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds, cdir, base, N, b in SETS:
        for s in (42, 43, 44):
            t0 = f"td1_{ds}_{base}_N{N}_s{s}"; c = open(f"{V}/{cdir}/{t0}.cmd").read()
            assert c.count(f"--tag {t0} ") == 1 and c.count(f"--stop_after_epoch {N} ") == 1
            assert f"--lambda_cibhash_ntxent {b['cb']} " in c and f"--lambda_text_hash_ntxent {b['th']} " in c
            assert f"--lambda_xmodal_commit {b['tm']} " in c and f"--lambda_text_code_kl {b['tm']} " in c
            assert "--hash_target_mode siglip_cos" in c and "--no_gumbel_softmax" in c and "--num_semantic_parts 5" in c and "--free_router anchors" in c
            for lab, ch in ARMS[ds].items():
                a = c
                for k, v in ch.items():
                    a = setl(a, k, v)
                t = f"td1_{ds}_{base}L{lab}_N{N}_s{s}"; a = a.replace(f"--tag {t0} ", f"--tag {t} "); assert a != c
                open(f"{OUT}/{t}.cmd", "w").write(a); n += 1
                if s == 42 and lab == SMOKE[ds]:
                    sm = a.replace(f"--tag {t} ", f"--tag td1_{ds}_{base}L{lab}_smoke5_s42 ").replace(f"--stop_after_epoch {N} ", "--stop_after_epoch 5 ")
                    open(f"{OUT}/td1_{ds}_{base}L{lab}_smoke5_s42.cmd", "w").write(sm); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
