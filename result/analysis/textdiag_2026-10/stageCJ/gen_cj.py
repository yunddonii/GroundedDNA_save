"""CJ command generator (2026-12-05; PREREGISTRATION_CJ.md). Builds the 9 arm commands, the Gate-R2 replay and the arm smoke from the
BU0 command files of stageLRM (pinned in stageLRM/PINS_LRM.txt). Every derived command = the BU0 command of the same dataset / seed with
only:
  arm cells : --tag replaced, --lambda_codon_joint replaced in place (COCO .03 -> .04, NUS .05 -> .06, Flickr .02 -> .03)
  replay    : --tag replaced, --stop_after_epoch 59 -> 9 (BU0 Flickr s42 itself)
  smoke     : --tag replaced, --stop_after_epoch 59 -> 1, the arm value
  gen_cj.py --write   writes cmds/<tag>.cmd (refuses an existing file)
  gen_cj.py --check   regenerates in memory; every file in cmds/ must equal it byte for byte, BU0 sources = their pinned sha, the
                      token diff vs BU0 must be exactly the allowed one and no flag may repeat. Exit 0 only if all hold."""
import hashlib
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LRM = os.path.join(os.path.dirname(HERE), "stageLRM")
LRM_PINS = os.path.join(LRM, "PINS_LRM.txt")
STEM = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15", "nus": "td1_nus_V6fK64apG0PS", "flickr": "td1_flickr_V6fK64apG0PS"}
SEEDS = (42, 43, 44)
ARM = "BU0CJ1"
KEY = "--lambda_codon_joint"
BASE_VAL = {"coco": "0.03", "nus": "0.05", "flickr": "0.02"}
ARM_VAL = {"coco": "0.04", "nus": "0.06", "flickr": "0.03"}
REPLAY = STEM["flickr"] + "BU0RPL_N9_s42"
SMOKE = STEM["flickr"] + ARM + "_smoke1_s42"


def bu0_tag(ds, s):
    return f"{STEM[ds]}BU0_N59_s{s}"


def arm_tag(ds, s):
    return f"{STEM[ds]}{ARM}_N59_s{s}"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pinned():
    d = {}
    for line in open(LRM_PINS):
        h, p = line.rstrip("\n").split("  ", 1)
        d[p] = h
    return d


def _set(tok, key, val):
    i = [j for j, t in enumerate(tok) if t == key]
    assert len(i) == 1, (key, i)
    tok[i[0] + 1] = val


def build():
    pins, out = pinned(), {}
    for ds in STEM:
        for s in SEEDS:
            p = os.path.join(LRM, "cmds", bu0_tag(ds, s) + ".cmd")
            assert pins.get(p) == sha(p), f"BU0 command not its pinned bytes: {p}"
            tok = shlex.split(open(p).read().strip())
            assert tok[tok.index("--tag") + 1] == bu0_tag(ds, s) and tok[tok.index("--stop_after_epoch") + 1] == "59"
            assert tok[tok.index("--random_seed") + 1] == str(s)
            assert tok.count(KEY) == 1 and tok[tok.index(KEY) + 1] == BASE_VAL[ds], (p, KEY)
            assert tok.count("--lambda_bu") == 1 and tok[tok.index("--lambda_bu") + 1] == "0.0", p
            t = list(tok)
            _set(t, "--tag", arm_tag(ds, s))
            _set(t, KEY, ARM_VAL[ds])
            out[arm_tag(ds, s)] = (shlex.join(t), p, {"tag", KEY})
            if ds == "flickr" and s == 42:
                t = list(tok)
                _set(t, "--tag", REPLAY)
                _set(t, "--stop_after_epoch", "9")
                out[REPLAY] = (shlex.join(t), p, {"tag", "stop_after_epoch"})
                t = list(tok)
                _set(t, "--tag", SMOKE)
                _set(t, "--stop_after_epoch", "1")
                _set(t, KEY, ARM_VAL[ds])
                out[SMOKE] = (shlex.join(t), p, {"tag", "stop_after_epoch", KEY})
    return out


def flags(tok):
    """--key -> value ('' for a bare flag); a repeated key is refused."""
    d, i = {}, 0
    while i < len(tok):
        if tok[i].startswith("--"):
            k = tok[i]
            v = tok[i + 1] if i + 1 < len(tok) and not tok[i + 1].startswith("--") else ""
            assert k not in d, f"repeated {k}"
            d[k] = v
            i += 2 if v != "" else 1
        else:
            i += 1
    return d


def check():
    ok = True
    gen = build()
    files = sorted(f[:-4] for f in os.listdir(os.path.join(HERE, "cmds")) if f.endswith(".cmd"))
    if files != sorted(gen):
        print("cmd set differs:", sorted(set(files) ^ set(gen)))
        ok = False
    for tag, (txt, src, allowed) in gen.items():
        p = os.path.join(HERE, "cmds", tag + ".cmd")
        if not os.path.isfile(p) or open(p).read() != txt + "\n":
            print("differs from the generator:", tag)
            ok = False
            continue
        a, b = flags(shlex.split(txt)[3:]), flags(shlex.split(open(src).read())[3:])
        changed = {k.lstrip("-") for k in set(a) | set(b) if a.get(k) != b.get(k)}
        if changed != {x.lstrip("-") for x in allowed}:
            print("token diff not the allowed one:", tag, sorted(changed))
            ok = False
        if shlex.split(txt)[:4] != shlex.split(open(src).read())[:4]:
            print("entry route differs:", tag)
            ok = False
    print("check", "OK" if ok else "FAILED", len(gen), "commands")
    return 0 if ok else 1


def write():
    os.makedirs(os.path.join(HERE, "cmds"), exist_ok=True)
    for tag, (txt, *_r) in build().items():
        p = os.path.join(HERE, "cmds", tag + ".cmd")
        with open(p, "x") as f:
            f.write(txt + "\n")
    return check()


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        sys.exit(write())
    if sys.argv[1:] == ["--check"]:
        sys.exit(check())
    print(__doc__)
    sys.exit(2)
