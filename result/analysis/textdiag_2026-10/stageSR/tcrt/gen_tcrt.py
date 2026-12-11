"""TCRT (2026-11-26 user order "TC 설정을 다시 학습하고 채점해보자." + choice "TC + base 둘 다"): retrain the v6 base and TC COCO
recipes on the CURRENT source, seeds 42/43/44, so that TC26 - B26 differs in one recorded flag. Nothing is run here.

Construction (same as stageV8/gen_step.build, round-7 entry / route):
  source = the frozen 10-22 v6 base command stageV6/cmds_c1f/td1_coco_V6c1fK64apG0PS_N44_s<seed>.cmd (sha-pinned below)
  B26    = that command, tag td1_coco_V6c1fK64apG0PSB26_N44_s<seed>, every other token byte-identical
  TC26   = B26 + ["--cibhash_dynamic_tau_space", "centered"], tag td1_coco_V6c1fK64apG0PSTC26_N44_s<seed>
  smoke  = TC26 seed 42 with --stop_after_epoch 4 (epochs 0-4: reaches the first epoch checkpoint e004 and mid-eval), tag
           td1_coco_V6c1fK64apG0PSTC26SMK_s42
  every command = "python <stageV8/storage_entry_r7.py> --route /home/yschoi/GroundedDNA -- train_siglip2.py <tokens>"
(The old TC command stageV6/cmds_sntc/td1_coco_V6c1fK64apG0PSTC_N44_s<seed>.cmd is exactly the old base command + the same flag pair
with another tag; --check verifies that too.)
Usage: gen_tcrt.py            -> cmds/<tag>.cmd (7 files; refuses to overwrite a file with different content)
       gen_tcrt.py --check    -> verifies the construction of the written files; exit 0 / 1
"""
import hashlib
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"   # absolute: the commands name these files; copies (mutants) read the real ones
V6 = os.path.join(TD, "stageV6")
ENTRY = os.path.join(TD, "stageV8", "storage_entry_r7.py")
ROUTE = "/home/yschoi/GroundedDNA"
SEEDS = (42, 43, 44)
SRC_SHA = {
    42: "d350e1dfb8620e0bb2d81eb5ac824e2b6105aa4b8e4011e0eee4faf946b441ec",
    43: "af4606736ff90ddae8530adb58ba3c15aa2c4996878f9d600a757ee43582ef4e",
    44: "90463d091bf0cd3b2e75f037dab4bbb68197751787816272638437bb440a5ecc",
}
FLAG = ["--cibhash_dynamic_tau_space", "centered"]
ARMS = {"B26": [], "TC26": FLAG}
SMOKE_STOP = 4


def src_path(seed):
    return os.path.join(V6, "cmds_c1f", f"td1_coco_V6c1fK64apG0PS_N44_s{seed}.cmd")


def old_tc_path(seed):
    return os.path.join(V6, "cmds_sntc", f"td1_coco_V6c1fK64apG0PSTC_N44_s{seed}.cmd")


def tag(arm, seed):
    return f"td1_coco_V6c1fK64apG0PS{arm}_N44_s{seed}"


def smoke_tag():
    return "td1_coco_V6c1fK64apG0PSTC26SMK_s42"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(seed):
    p = src_path(seed)
    assert sha(p) == SRC_SHA[seed], f"frozen base command changed: {p}"
    tok = shlex.split(open(p).read().strip())
    assert tok[:2] == ["python", "train_siglip2.py"], p
    assert "--no-post_eval_compositional" in tok, p
    assert tok[tok.index("--tag") + 1] == f"td1_coco_V6c1fK64apG0PS_N44_s{seed}", p
    assert tok[tok.index("--random_seed") + 1] == str(seed), p
    assert tok[tok.index("--stop_after_epoch") + 1] == "44", p
    assert tok[tok.index("--epoch_checkpoint_every") + 1] == "5", p
    assert "--cibhash_dynamic_tau_space" not in tok, p
    assert tok.count("--tag") == 1 and tok.count("--stop_after_epoch") == 1, p
    return tok


def build(tok, new_tag, extra, stop=None):
    t = list(tok)
    t[t.index("--tag") + 1] = new_tag
    if stop is not None:
        t[t.index("--stop_after_epoch") + 1] = str(stop)
    return " ".join(["python", ENTRY, "--route", ROUTE, "--"] + t[1:] + extra)


def commands():
    out = {}
    for seed in SEEDS:
        tok = load(seed)
        for arm, extra in ARMS.items():
            out[tag(arm, seed)] = build(tok, tag(arm, seed), extra)
    out[smoke_tag()] = build(load(42), smoke_tag(), FLAG, stop=SMOKE_STOP)
    return out


def check(cmds):
    """Construction checks on the written files (token level)."""
    ok = {}
    pre = ["python", ENTRY, "--route", ROUTE, "--", "train_siglip2.py"]
    for seed in SEEDS:
        base_tok = load(seed)
        b = shlex.split(open(os.path.join(HERE, "cmds", tag("B26", seed) + ".cmd")).read().strip())
        t = shlex.split(open(os.path.join(HERE, "cmds", tag("TC26", seed) + ".cmd")).read().strip())
        ok[f"s{seed} B26 prefix = round-7 entry + route"] = b[:6] == pre
        bb = list(b[6:]); bb[bb.index("--tag") + 1] = f"td1_coco_V6c1fK64apG0PS_N44_s{seed}"
        ok[f"s{seed} B26 = frozen base command except the tag"] = bb == base_tok[2:]
        tt = list(t)
        tt[tt.index("--tag") + 1] = tag("B26", seed)
        ok[f"s{seed} TC26 = B26 + {' '.join(FLAG)} except the tag"] = tt == b + FLAG
        old = shlex.split(open(old_tc_path(seed)).read().strip())
        oo = list(old); oo[oo.index("--tag") + 1] = f"td1_coco_V6c1fK64apG0PS_N44_s{seed}"
        ok[f"s{seed} the 10-28 TC command = the 10-22 base command + the same flag pair (tag aside)"] = oo == base_tok + FLAG
    s = shlex.split(open(os.path.join(HERE, "cmds", smoke_tag() + ".cmd")).read().strip())
    t42 = shlex.split(open(os.path.join(HERE, "cmds", tag("TC26", 42) + ".cmd")).read().strip())
    ss = list(s); ss[ss.index("--tag") + 1] = tag("TC26", 42); ss[ss.index("--stop_after_epoch") + 1] = "44"
    ok["smoke = TC26 s42 except tag and --stop_after_epoch 4"] = ss == t42 and s[s.index("--stop_after_epoch") + 1] == str(SMOKE_STOP)
    for k, v in sorted(cmds.items()):
        p = os.path.join(HERE, "cmds", k + ".cmd")
        ok[f"{k}.cmd content = generator output"] = os.path.isfile(p) and open(p).read() == v + "\n"
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    return 0 if ok and all(ok.values()) else 1


def main(argv):
    cmds = commands()
    if argv[1:] == ["--check"]:
        return check(cmds)
    if argv[1:]:
        print(__doc__)
        return 2
    os.makedirs(os.path.join(HERE, "cmds"), exist_ok=True)
    for k, v in cmds.items():
        p = os.path.join(HERE, "cmds", k + ".cmd")
        if os.path.exists(p):
            if open(p).read() != v + "\n":
                print(f"[gen_tcrt] {p} exists with different content; refusing", file=sys.stderr)
                return 1
            continue
        with open(p, "w") as f:
            f.write(v + "\n")
    print(f"[gen_tcrt] {len(cmds)} commands in {os.path.join(HERE, 'cmds')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
