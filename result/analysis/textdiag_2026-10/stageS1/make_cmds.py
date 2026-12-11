"""Build the Stage S1 cell command files from the B1 (H2) commands of each dataset.

Changes per cell, and nothing else (checked by --check, which diffs every cell against its base):
  --tag                         td1_<flickr|nus|coco>_<S1b|S1d|S1gate>_[N<len>_]s<seed>
  --siglip2_feature_cache_dir   the S1 compact cache        (not for the gate)
  --eval_cache_dir              the S1 compact cache        (not for the gate)
  --routing_key_source          packed_residual (S1b) | packed_dense (S1d)   (not for the gate)
  --stop_after_epoch N, --sinkhorn_schedule_horizon N+1   (length; the gate keeps the base length)
Usage: make_cmds.py [--check]
"""
import os, shlex, sys

HERE = os.path.dirname(os.path.abspath(__file__)); S3 = os.path.join(os.path.dirname(HERE), "stage3", "cmds")
OUT = os.path.join(HERE, "cmds")
BASE = {"flickr": "td3_B1_s{}.cmd", "nus": "td3_nus_H2_s{}.cmd", "coco": "td3_coco_H2_s{}.cmd"}
CACHE = {"flickr": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1",
         "nus": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1",
         "coco": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1"}
LENGTHS = {"flickr": (4, 9), "nus": (4, 9), "coco": (39, 44)}
ARMS = {"S1b": "packed_residual", "S1d": "packed_dense"}
SEEDS = (42, 43, 44)


def parse(cmd):
    t = shlex.split(cmd)
    assert t[0] == "python" and t[1] == "train_siglip2.py", t[:2]
    return t


def set_opt(t, flag, value):
    if flag in t:
        i = t.index(flag); assert t.count(flag) == 1, flag
        t[i + 1] = str(value)
    else:
        t += [flag, str(value)]


def opts(t):
    """flag -> value (None for store_true) for a parsed command."""
    d, i = {}, 2
    while i < len(t):
        f = t[i]; assert f.startswith("--"), (i, f)
        if i + 1 < len(t) and not t[i + 1].startswith("--"):
            d[f] = t[i + 1]; i += 2
        else:
            d[f] = None; i += 1
    return d


def build():
    os.makedirs(OUT, exist_ok=True); cells = []
    for ds, pat in BASE.items():
        for s in SEEDS:
            base = parse(open(os.path.join(S3, pat.format(s))).read().strip())
            for arm, src in ARMS.items():
                for n in LENGTHS[ds]:
                    t = list(base); tag = f"td1_{ds}_{arm}_N{n}_s{s}"
                    set_opt(t, "--tag", tag)
                    set_opt(t, "--siglip2_feature_cache_dir", CACHE[ds]); set_opt(t, "--eval_cache_dir", CACHE[ds])
                    set_opt(t, "--routing_key_source", src)
                    set_opt(t, "--stop_after_epoch", n); set_opt(t, "--sinkhorn_schedule_horizon", n + 1)
                    cells.append((tag, ds, s, base, t))
    g = parse(open(os.path.join(S3, BASE["flickr"].format(42))).read().strip()); t = list(g)
    set_opt(t, "--tag", "td1_flickr_S1gate_s42"); cells.append(("td1_flickr_S1gate_s42", "flickr", 42, g, t))
    for tag, *_ , t in cells:
        open(os.path.join(OUT, tag + ".cmd"), "w").write(shlex.join(t) + "\n")
    return cells


def check(cells):
    allowed = {"--tag", "--siglip2_feature_cache_dir", "--eval_cache_dir", "--routing_key_source",
               "--stop_after_epoch", "--sinkhorn_schedule_horizon"}
    for tag, ds, s, base, t in cells:
        a, b = opts(base), opts(parse(open(os.path.join(OUT, tag + ".cmd")).read().strip()))
        changed = {f for f in set(a) | set(b) if a.get(f, "<absent>") != b.get(f, "<absent>")}
        assert changed <= allowed, (tag, changed - allowed)
        assert b["--hash_target_mode"] == "siglip_cos" and "--no_gumbel_softmax" in b, tag
        assert b["--num_semantic_parts"] == "5" and b["--num_codebooks"] == "5", tag
        assert "--bidirectional_token_prune" not in b, tag
        if "S1gate" in tag:
            assert changed == {"--tag"}, (tag, changed)
        else:
            assert b["--routing_key_source"] in ARMS.values() and b["--siglip2_feature_cache_dir"] == CACHE[ds] == b["--eval_cache_dir"], tag
            assert int(b["--sinkhorn_schedule_horizon"]) == int(b["--stop_after_epoch"]) + 1, tag
    print(f"{len(cells)} command files OK; changes limited to {sorted(allowed)}")


if __name__ == "__main__":
    c = build()
    if "--check" in sys.argv:
        check(c)
