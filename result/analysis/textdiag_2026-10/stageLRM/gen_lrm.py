"""LRM command generator (2026-12-04; PREREGISTRATION_LRM.md). Builds the 18 arm commands, the Gate-R replay command and the two
arm smokes from the pinned CUR-B command files. Every derived command = the CUR-B command of the same dataset / seed with only:
  arm cells : --tag replaced, one appended pair (--lambda_bu 0.0 | --lambda_quant 0.0)
  replay    : --tag replaced, --stop_after_epoch 59 -> 9
  smokes    : --tag replaced, --stop_after_epoch 59 -> 1, the arm's appended pair
  gen_lrm.py --write   writes cmds/<tag>.cmd (refuses an existing file)
  gen_lrm.py --check   regenerates in memory; every file in cmds/ must equal it byte for byte, CUR-B sources = their pinned sha,
                       and the token diff vs CUR-B must be exactly the allowed one. Exit 0 only if all hold."""
import hashlib
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
T2 = os.path.join(os.path.dirname(HERE), "stageT2CT")
CURB_PINS = os.path.join(T2, "PINS_T2CT_CURB.txt")
STEM = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15", "nus": "td1_nus_V6fK64apG0PS", "flickr": "td1_flickr_V6fK64apG0PS"}
SEEDS = (42, 43, 44)
ARMS = {"BU0": ("--lambda_bu", "0.0"), "QU0": ("--lambda_quant", "0.0")}
REPLAY = STEM["flickr"] + "CURBRPL_N9_s42"
SMOKES = {"BU0": STEM["flickr"] + "BU0_smoke1_s42", "QU0": STEM["flickr"] + "QU0_smoke1_s42"}


def curb_tag(ds, s):
    return f"{STEM[ds]}CURB_N59_s{s}"


def arm_tag(ds, arm, s):
    return f"{STEM[ds]}{arm}_N59_s{s}"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pinned():
    d = {}
    for line in open(CURB_PINS):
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
            p = os.path.join(T2, "cmds", curb_tag(ds, s) + ".cmd")
            assert pins.get(p) == sha(p), f"CUR-B command not its pinned bytes: {p}"
            txt = open(p).read().strip()
            tok = shlex.split(txt)
            assert "--lambda_bu" not in tok and "--lambda_quant" not in tok, p
            assert tok[tok.index("--tag") + 1] == curb_tag(ds, s) and tok[tok.index("--stop_after_epoch") + 1] == "59"
            assert tok[tok.index("--random_seed") + 1] == str(s)
            for arm, (k, v) in ARMS.items():
                t = list(tok)
                _set(t, "--tag", arm_tag(ds, arm, s))
                out[arm_tag(ds, arm, s)] = (shlex.join(t + [k, v]), p, {"tag", k}, None)
            if ds == "flickr" and s == 42:
                t = list(tok)
                _set(t, "--tag", REPLAY)
                _set(t, "--stop_after_epoch", "9")
                out[REPLAY] = (shlex.join(t), p, {"tag", "stop_after_epoch"}, None)
                for arm, (k, v) in ARMS.items():
                    t = list(tok)
                    _set(t, "--tag", SMOKES[arm])
                    _set(t, "--stop_after_epoch", "1")
                    out[SMOKES[arm]] = (shlex.join(t + [k, v]), p, {"tag", "stop_after_epoch", k}, None)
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
    for tag, (txt, src, allowed, _) in gen.items():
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
