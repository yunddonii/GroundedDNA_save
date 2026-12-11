"""Stage BB (2026-11-25; docs/research_supervision_20261031/plan_backbone_adaptation_20261125.md v2): commands of the suffix arms.
Each arm = the frozen CPD seed-42 command of a dataset (stageV8/cmds, pinned in stageV8/PINS_CPD.txt) with
  - the tag's arm token CPD -> the arm name,
  - every path into the donor v6 cache (--siglip2_feature_cache_dir, --eval_cache_dir, --qwen_text_cache_path, --text_whiten_npz)
    moved to the same file name in the donor's _pfx10 prefix cache,
  - the arm's flags appended: FZ = --clip_vision_suffix; VB2 = --clip_vision_suffix --train_clip_vision_blocks 10,11.
Every other token is byte-identical (checked on re-read). One Flickr smoke per arm (--stop_after_epoch 1, as the CPD smoke).
Nothing is run here. Usage: gen_bb.py ARM  -> stageBB/cmds/<tag>.cmd (refuses to overwrite a file with different content)."""
import hashlib, os, shlex, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); V8 = os.path.join(TD, "stageV8")
OUT = os.path.join(HERE, "cmds")
DONOR = {"coco": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f",
         "nus": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f",
         "flickr": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f"}
SRC = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42", "nus": "td1_nus_V6fK64apG0PSCPD_N9_s42",
       "flickr": "td1_flickr_V6fK64apG0PSCPD_N9_s42"}
SMOKE_SRC = "td1_flickr_V6fK64apG0PSCPDSMK_s42"
PATH_FLAGS = ("--siglip2_feature_cache_dir", "--eval_cache_dir", "--qwen_text_cache_path", "--text_whiten_npz")
ARMS = {"FZ": ["--clip_vision_suffix"], "VB2": ["--clip_vision_suffix", "--train_clip_vision_blocks", "10,11"]}


def pins_cpd():
    """sha256 of the CPD commands as pinned in stageV8/PINS_CPD.txt."""
    out = {}
    for line in open(os.path.join(V8, "PINS_CPD.txt")):
        h, p = line.split(None, 1); p = p.strip()
        if "/cmds/" in p and "CPD" in os.path.basename(p):
            out[os.path.basename(p)[:-4]] = h
    return out


def load(tag, pinned):
    p = os.path.join(V8, "cmds", tag + ".cmd"); raw = open(p, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == pinned[tag], f"{tag}: the CPD command differs from PINS_CPD"
    tok = shlex.split(raw.decode().strip())
    assert tok[tok.index("--tag") + 1] == tag and "--routing_plan_detach_pool" in tok, tag
    return tok


def pfx(path, donor):
    assert path.startswith(donor + "/") or path == donor, (path, donor)
    return donor + "_pfx10" + path[len(donor):]


def build(tok, ds, arm, src_tag):
    t = list(tok); i = t.index("--tag"); t[i + 1] = src_tag.replace("CPD", arm, 1)
    for f in PATH_FLAGS:
        j = t.index(f); t[j + 1] = pfx(t[j + 1], DONOR[ds])
    return t + ARMS[arm]


def main(arm):
    assert arm in ARMS, f"unknown arm {arm}; known {sorted(ARMS)}"
    os.makedirs(OUT, exist_ok=True); pinned = pins_cpd(); jobs = [(ds, SRC[ds]) for ds in SRC] + [("flickr", SMOKE_SRC)]
    for ds, src in jobs:
        tok = load(src, pinned); new = build(tok, ds, arm, src); tag = new[new.index("--tag") + 1]
        c = " ".join(shlex.quote(x) if x != "--" else x for x in new) + "\n"
        p = os.path.join(OUT, tag + ".cmd")
        assert not os.path.exists(p) or open(p).read() == c, f"{p} exists with different content"
        open(p, "w").write(c)
        got = shlex.split(open(p).read()); n = len(tok)
        diff = [(k, a, b) for k, (a, b) in enumerate(zip(got[:n], tok)) if a != b]
        allowed = {tok.index("--tag") + 1} | {tok.index(f) + 1 for f in PATH_FLAGS}
        assert len(got) == n + len(ARMS[arm]) and all(k in allowed for k, _, _ in diff) and got[n:] == ARMS[arm], (tag, diff, got[n:])
        print(f"{tag}: {len(diff)} replaced tokens {[(a, b) for _, a, b in diff]} + {got[n:]}")


if __name__ == "__main__":
    assert len(sys.argv) == 2, "usage: gen_bb.py ARM"
    main(sys.argv[1])
