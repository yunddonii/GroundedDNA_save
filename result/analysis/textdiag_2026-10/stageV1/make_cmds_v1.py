"""T2-V1 commands (2026-11-05). The three CURRENT parent commands + v1_entry prefix + new tag; nothing else differs.
Smokes (Flickr, stop_after_epoch 1 = epochs 0 and 1, two log rows): V1 and a storage_entry control with the unchanged source. Both also take --eval_every 1,
as the approved SGP route smoke did: train_siglip2.py:2187 evaluates at (e + 1) % eval_every == 0 or (e + 1) == args.epoch, so with the default 5 a two-epoch run never evaluates."""
import os, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE); V6 = os.path.join(R, "stageV6"); ROUTE = "/data/yschoi/gdna_fixedh_route/v1"
PAR = {"coco": ("cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "td1_coco_V6c1fK64apG0PSLT10W15V1C_N44_s42"),
       "nus": ("cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "td1_nus_V6fK64apG0PSV1C_N9_s42"),
       "flickr": ("cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "td1_flickr_V6fK64apG0PSV1C_N9_s42")}
ENTRY = os.path.join(HERE, "v1_entry.py"); CTRL = os.path.join(V6, "fixed_sgp_lr05", "storage_entry.py")


def build(tok, tag, entry=ENTRY, stop=None):
    assert tok[:2] == ["python", "train_siglip2.py"]
    t = list(tok[2:]); t[t.index("--tag") + 1] = tag
    if stop is not None:
        t[t.index("--stop_after_epoch") + 1] = str(stop)
    return ["python", entry, "--route", ROUTE, "--", "train_siglip2.py"] + t


for ds, (rel, tag) in PAR.items():
    tok = shlex.split(open(os.path.join(V6, rel)).read()); new = build(tok, tag); body = new[6:]
    assert len(body) == len(tok) - 2 and [i for i, (a, b) in enumerate(zip(tok[2:], body)) if a != b] == [tok[2:].index("--tag") + 1], ds
    open(os.path.join(HERE, "cmds", tag + ".cmd"), "w").write(" ".join(new) + "\n")
    print(ds, "only the tag differs:", tok[tok.index("--tag") + 1], "->", tag)
tok = shlex.split(open(os.path.join(V6, PAR["flickr"][0])).read())
open(os.path.join(HERE, "cmds", "td1_flickr_V6fK64apG0PSV1CSMK1_s42.cmd"), "w").write(" ".join(build(tok, "td1_flickr_V6fK64apG0PSV1CSMK1_s42", ENTRY, 1) + ["--eval_every", "1"]) + "\n")
open(os.path.join(HERE, "cmds", "td1_flickr_V6fK64apG0PSV1IDSMK1_s42.cmd"), "w").write(" ".join(build(tok, "td1_flickr_V6fK64apG0PSV1IDSMK1_s42", CTRL, 1) + ["--eval_every", "1"]) + "\n")
