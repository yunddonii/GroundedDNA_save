"""Stage BB decay-0 contrast (2026-11-27 user order "1과 2 진행." = A05 section 5a): arm VB2D0 = VB2 with ONLY the suffix weight decay
.06 -> 0. In the VB2 setting (frozen backbone, no text suffix) --weight_decay reaches exactly one optimizer group, the vision-suffix group
(train_siglip2.py: the backbone group is never created, the other groups use Adam's default 0).
Each VB2D0 command = the pinned VB2 command (stageBB/cmds, sha in stageBB/PINS_BB_VB2.txt) with
  - the tag's arm token VB2 -> VB2D0,
  - "--weight_decay 0.0" appended (the VB2 command holds no --weight_decay token: it ran at the parser default 6e-2).
Every other token is byte-identical. One Flickr smoke (epochs 0-1, from the VB2 smoke command) + 3 cells (COCO e044, NUS / Flickr e009).
Nothing is run here.  Usage: gen_vb2d0.py  -> d0/cmds/<tag>.cmd (refuses different content);  gen_vb2d0.py --check  (exit 0 / 1)"""
import hashlib
import os
import shlex
import sys

BB = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB"
HERE = os.path.join(BB, "d0")
OUT = os.environ.get("GEN_VB2D0_OUT", os.path.join(HERE, "cmds"))
SRC = ["td1_coco_V6c1fK64apG0PSLT10W15VB2_N44_s42", "td1_nus_V6fK64apG0PSVB2_N9_s42", "td1_flickr_V6fK64apG0PSVB2_N9_s42",
       "td1_flickr_V6fK64apG0PSVB2SMK_s42"]
EXTRA = ["--weight_decay", "0.0"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pinned():
    out = {}
    for line in open(os.path.join(BB, "PINS_BB_VB2.txt")):
        h, p = line.split(None, 1)
        p = p.strip()
        if "/cmds/" in p:
            out[os.path.basename(p)[:-4]] = h
    return out


def new_tag(tag):
    assert tag.count("VB2") == 1, tag
    return tag.replace("VB2", "VB2D0", 1)


def load(tag, pins):
    p = os.path.join(BB, "cmds", tag + ".cmd")
    assert tag in pins, f"{tag} is not pinned in PINS_BB_VB2.txt"
    assert sha(p) == pins[tag], f"{tag}: the VB2 command differs from PINS_BB_VB2"
    tok = shlex.split(open(p).read().strip())
    assert tok[tok.index("--tag") + 1] == tag, tag
    assert "--weight_decay" not in tok, f"{tag} already holds --weight_decay"
    assert tok[tok.index("--train_clip_vision_blocks") + 1] == "10,11" and "--clip_vision_suffix" in tok, tag
    assert "--clip_text_suffix" not in tok, tag
    return tok


def build(tok, tag):
    t = list(tok)
    t[t.index("--tag") + 1] = new_tag(tag)
    return " ".join(t + EXTRA)


def commands():
    pins = pinned()
    return {new_tag(s): build(load(s, pins), s) for s in SRC}


def check(cmds):
    ok = {}
    pins = pinned()
    for s in SRC:
        base = load(s, pins)
        p = os.path.join(OUT, new_tag(s) + ".cmd")
        got = shlex.split(open(p).read().strip()) if os.path.isfile(p) else []
        g = list(got)
        if "--tag" in g:
            g[g.index("--tag") + 1] = s
        ok[f"{new_tag(s)} = pinned {s} except the tag, + --weight_decay 0.0"] = g == base + EXTRA
        ok[f"{new_tag(s)}.cmd content = generator output"] = os.path.isfile(p) and open(p).read() == cmds[new_tag(s)] + "\n"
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
    os.makedirs(OUT, exist_ok=True)
    for k, v in cmds.items():
        p = os.path.join(OUT, k + ".cmd")
        if os.path.exists(p):
            if open(p).read() != v + "\n":
                print(f"[gen_vb2d0] {p} exists with different content; refusing", file=sys.stderr)
                return 1
            continue
        open(p, "w").write(v + "\n")
    print(f"[gen_vb2d0] {len(cmds)} commands in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
