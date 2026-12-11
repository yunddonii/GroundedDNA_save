"""(2026-11-27) Owner replay of check_g1v16.run on EXISTING real runs before the G1V16 run (read-only; loads checkpoints for the tensor
comparison; trains nothing; writes only --out). It shows the checker passes and fails where it must:
  positive  the G1V15 FZ pair (G1V15FZSMK on the post-D-b tree vs the pre-D-b FZSMK; check_g1v15 fz passed it 17/17), with the vb2 arm
            (= the fz rules) and the args rule using the FZ tags: every check must PASS;
  negative  the VB2D0 smoke (post-D-b tree, --weight_decay 0.0) vs the VB2 reference smoke: must FAIL, and only on what weight decay 0
            changes (config / args weight_decay, log.csv values, tensors, the [clip-suffix] wd lines), every structural check passing.
  replay_g1v16_real.py --out JSON"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_g1v16 as C  # noqa: E402

BB = C.BB
CASES = {
    "positive_fz_pair": dict(new_tag="td1_flickr_V6fK64apG0PSG1V15FZSMK_s42", ref_tag="td1_flickr_V6fK64apG0PSFZSMK_s42",
                             new_log=f"{BB}/out/G1V15_smoke/fz/td1_flickr_V6fK64apG0PSG1V15FZSMK_s42.log",
                             ref_log=f"{BB}/out/FZ_smoke/td1_flickr_V6fK64apG0PSFZSMK_s42.log", expect_pass=True),
    "negative_vb2d0_vs_vb2": dict(new_tag="td1_flickr_V6fK64apG0PSVB2D0SMK_s42", ref_tag=C.REF_TAG,
                                  new_log=f"{BB}/d0/out/VB2D0_smoke/td1_flickr_V6fK64apG0PSVB2D0SMK_s42.log",
                                  ref_log=f"{BB}/out/VB2_smoke/td1_flickr_V6fK64apG0PSVB2SMK_s42.log", expect_pass=False),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    res, good = {}, True
    for name, c in CASES.items():
        new, ref = C.CB.rdir(c["new_tag"]), C.CB.rdir(c["ref_tag"])
        assert new and ref, (name, new, ref)
        okA, info = C.G15.check(C.ARM, new, ref, c["new_log"], c["ref_log"])
        pb = C.args_check(new, ref, c["new_tag"], c["ref_tag"])
        ok = {**{f"A {k}": v for k, v in okA.items()}, "B args.txt": not pb}
        passed = all(v is True for v in ok.values())
        res[name] = {"new": new, "ref": ref, "pass": passed, "expected_pass": c["expect_pass"], "failed": [k for k, v in ok.items() if not v],
                     "args_problems": pb[:10], "info": {k: info[k] for k in ("config_unequal", "config_extra", "checkpoint_unequal_first3",
                                                                              "log_differences_first3") if k in info}}
        good = good and passed == c["expect_pass"]
        print(f"[replay] {name}: pass={passed} (expected {c['expect_pass']}); failed: {res[name]['failed']}")
    res["replay_as_expected"] = good
    json.dump(res, open(a.out, "x"), indent=1, default=str)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
