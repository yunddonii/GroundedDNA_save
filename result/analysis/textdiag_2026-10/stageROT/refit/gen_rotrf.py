"""(2026-12-03) CPD + RO refit commands, seed 42, COCO / NUS / Flickr, derived from the reviewed CPDT CPD refit commands
(stageCPDT/cmds/*CPDRF_*_s42.cmd, made by stageCPDT/gen_cpdrf.py) with exactly three changes:
  1. tag  <stem>CPDRF_<N44|N9>_s42 -> <stem>CPDRORF_N59_s42 (smoke: <flickr stem>CPDRORF_smoke1_s42);
  2. stop --stop_after_epoch 44 | 9 -> 59, so P (COCO e044, NUS / Flickr e009) and L (e059) come from one run (smoke: 9 -> 1, 2 epochs);
  3. RO   --free_router_readout per_slot_lowrank --free_router_readout_rank 192 appended at the end.
The storage route (stageV8/storage_entry_r7.py --route /home/yschoi/GroundedDNA --) is already in every CPDT command and is carried
unchanged. --epoch 60, --lr_schedule_horizon 60 and --epoch_checkpoint_every 5 are already in every CPDT command (asserted, unchanged);
--sinkhorn_schedule_horizon stays as in CPDT (COCO 45, NUS / Flickr 10; asserted, unchanged).
--check verifies the written files token by token: the exact expected token list, an independent difflib token diff against the CPDT
source whose non-equal opcodes must be exactly {tag value, stop value, appended RO flags}, the route tokens, the length tokens, and that the
command directory holds exactly the expected files. Reads no dataset file.
Usage: gen_rotrf.py --write | --check [CMDS_DIR]   (CMDS_DIR defaults to stageROT/refit/cmds; a copy is used for negative controls)"""
import difflib, json, os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
CPDT = os.path.join(TD, "stageCPDT/cmds"); OUT = os.path.join(TD, "stageROT/refit/cmds")
ENTRY = [os.path.join(TD, "stageV8/storage_entry_r7.py"), "--route", "/home/yschoi/GroundedDNA", "--"]
RO = ["--free_router_readout", "per_slot_lowrank", "--free_router_readout_rank", "192"]
L = "59"
KEEP = {"--epoch": "60", "--lr_schedule_horizon": "60", "--epoch_checkpoint_every": "5"}
# dataset -> (tag stem, CPDT stop label, CPDT stop, sinkhorn horizon kept)
SRC = {"coco": ("td1_coco_V6c1fK64apG0PSLT10W15", "N44", "44", "45"),
       "nus": ("td1_nus_V6fK64apG0PS", "N9", "9", "10"),
       "flickr": ("td1_flickr_V6fK64apG0PS", "N9", "9", "10")}
SMOKE_DS = "flickr"


def _val(toks, flag):
    assert toks.count(flag) == 1, (flag, toks.count(flag))
    return toks[toks.index(flag) + 1]


def build():
    """tag -> dict(src, cpdt_tag, old_stop, new_stop, horizon, want)"""
    out = {}
    for ds, (stem, lab, stop, hor) in SRC.items():
        old_tag = f"{stem}CPDRF_{lab}_s42"; src = os.path.join(CPDT, old_tag + ".cmd"); toks = open(src).read().split()
        assert toks[:5] == ["python"] + ENTRY and toks[5] == "train_siglip2.py", src
        assert _val(toks, "--tag") == old_tag and _val(toks, "--stop_after_epoch") == stop, src
        assert _val(toks, "--random_seed") == "42" and "--routing_plan_detach_pool" in toks, src
        assert not any(t.startswith("--free_router_readout") for t in toks), src
        for k, v in KEEP.items():
            assert _val(toks, k) == v, (src, k)
        assert _val(toks, "--sinkhorn_schedule_horizon") == hor, src
        cells = [(f"{stem}CPDRORF_N59_s42", L)]
        if ds == SMOKE_DS:
            cells.append((f"{stem}CPDRORF_smoke1_s42", "1"))
        for new_tag, new_stop in cells:
            t = list(toks); t[t.index("--tag") + 1] = new_tag; t[t.index("--stop_after_epoch") + 1] = new_stop
            out[new_tag] = dict(ds=ds, src=src, cpdt_tag=old_tag, old_stop=stop, new_stop=new_stop, horizon=hor, want=t + RO)
    return out


def token_ops(a, b):
    return [(op, a[i1:i2], b[j1:j2], i1) for op, i1, i2, j1, j2 in
            difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op != "equal"]


def check(cmds_dir=OUT):
    ok = True; spec = build()
    have = sorted(f for f in os.listdir(cmds_dir)) if os.path.isdir(cmds_dir) else []
    files_ok = have == sorted(t + ".cmd" for t in spec)
    print(f"{'OK ' if files_ok else 'BAD'} files in {cmds_dir}: {have}"); ok &= files_ok
    for tag, s in spec.items():
        p = os.path.join(cmds_dir, tag + ".cmd")
        got = open(p).read().split() if os.path.isfile(p) else None
        src = open(s["src"]).read().split()
        r = {"exact": got == s["want"]}
        if got is not None:
            ops = token_ops(src, got)
            want_ops = [("replace", [s["cpdt_tag"]], [tag]), ("replace", [s["old_stop"]], [s["new_stop"]]), ("insert", [], RO)]
            r["ops"] = [(o, x, y) for o, x, y, _ in ops] == want_ops
            r["op_pos"] = len(ops) == 3 and src[ops[0][3] - 1] == "--tag" and src[ops[1][3] - 1] == "--stop_after_epoch" \
                and ops[2][3] == len(src)
            r["route"] = got[:6] == ["python"] + ENTRY + ["train_siglip2.py"] and src[:6] == got[:6]
            try:
                r["length"] = all(_val(got, k) == v for k, v in KEEP.items()) and _val(got, "--stop_after_epoch") == s["new_stop"] \
                    and _val(got, "--sinkhorn_schedule_horizon") == s["horizon"]
            except AssertionError:
                r["length"] = False
            added = [(o, x, y) for o, x, y, _ in ops]
        else:
            added = None
        good = bool(got) and all(r.values())
        print(f"{'OK ' if good else 'BAD'} {tag}  {json.dumps({k: v for k, v in r.items()})}  ops={json.dumps(added)}"); ok &= good
    print("check", "PASS" if ok else "FAIL", len(spec), "commands"); return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--write"]:
        os.makedirs(OUT, exist_ok=True)
        for tag, s in build().items():
            with open(os.path.join(OUT, tag + ".cmd"), "x") as f:
                f.write(" ".join(s["want"]) + "\n")
        sys.exit(0 if check() else 1)
    if a[:1] == ["--check"] and len(a) <= 2:
        sys.exit(0 if check(a[1] if len(a) == 2 else OUT) else 1)
    print(__doc__); sys.exit(2)
