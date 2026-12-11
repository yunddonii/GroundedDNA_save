"""TCX (2026-11-28 user order: proposal v2.1 priority 1 + "긴 길이의 epoch을 추가해서 확인"): CPD base vs CPD + centered dynamic tau on
COCO / NUS / Flickr x seeds 42/43/44, every cell trained to the end of the lr horizon (--stop_after_epoch 59) so ONE run gives the primary
endpoint (COCO e044, NUS/Flickr e009, unchanged trajectory: every epoch schedule clamps) and the long endpoint e059. Nothing is run here.

Construction (stage V8 entry / route, the verified CURRENT loads of stageV8/gen_step.py and stageV8/gen_seeds.py, unchanged):
  CURRENT(ds, s) = gen_step.load(ds) (s 42) / gen_seeds.load(ds, s) (s 43, 44): digest-checked; s43/44 differ from s42 only in tag + seed
  BASE(ds, s)    = CURRENT(ds, s) + ["--routing_plan_detach_pool"] (= gen_step.ARMS["CPD"]), tag td1_<ds>_<recipe>CPDXB_N59_s<s>, stop 59
  TC(ds, s)      = BASE(ds, s) + ["--cibhash_dynamic_tau_space", "centered"], tag ...CPDXT_N59_s<s>
  smoke_tau      = TC(coco, 42) with stop 4 (epochs 0-4: first epoch checkpoint e004), tag td1_coco_<recipe>CPDXTSMK_s42
  smoke_nest     = BASE(flickr, 42) with stop 14 (epochs 0-14), tag td1_flickr_<recipe>CPDXBNSMK_s42
  every command  = gen_step.build(tokens, tag, extra, stop, arm="CPD") = "python <stageV8/storage_entry_r7.py> --route /home/yschoi/GroundedDNA
                   -- train_siglip2.py <tokens> <extra>"
--check additionally proves BASE(ds, 42) built with the 11-24 tag and stop is byte-identical to stageV8/cmds/<11-24 CPD s42>.cmd.
Usage: gen_tcx.py            -> cmds/<tag>.cmd (20 files; refuses to overwrite a file with different content)
       gen_tcx.py --check    -> construction checks on the written files; exit 0 / 1
"""
import hashlib
import importlib.util
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"   # absolute: copies (mutants) read the real sources
V8 = os.path.join(TD, "stageV8")


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m          # gen_seeds does "import gen_step as G"; give it this exact module
    spec.loader.exec_module(m)
    return m


sys.path.insert(0, V8)
GS = _mod("gen_step", os.path.join(V8, "gen_step.py"))
GE = _mod("gen_seeds", os.path.join(V8, "gen_seeds.py"))

DATASETS = ("coco", "nus", "flickr")
SEEDS = (42, 43, 44)
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
DSNAME = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
PRIMARY = {"coco": 44, "nus": 9, "flickr": 9}        # the short recipe's stop = the primary endpoint
SKH = {"coco": 45, "nus": 10, "flickr": 10}           # Sinkhorn horizon in the CURRENT commands (unchanged)
STOP = 59                                             # end of the lr horizon (-e 60 / --lr_schedule_horizon 60)
CPD_FLAG = ["--routing_plan_detach_pool"]
TC_FLAG = ["--cibhash_dynamic_tau_space", "centered"]
ARMS = {"XB": [], "XT": TC_FLAG}
SMOKE_TAU = ("coco", 42, "XT", 4)
SMOKE_NEST = ("flickr", 42, "XB", 14)
OLD_CPD = {ds: os.path.join(V8, "cmds", f"td1_{ds}_{RECIPE[ds]}CPD_N{PRIMARY[ds]}_s42.cmd") for ds in DATASETS}


def tag(ds, arm, s):
    return f"td1_{ds}_{RECIPE[ds]}CPD{arm}_N{STOP}_s{s}"


def smoke_tags():
    ds, s, arm, _ = SMOKE_TAU
    ds2, s2, arm2, _ = SMOKE_NEST
    return {"tau": f"td1_{ds}_{RECIPE[ds]}CPD{arm}SMK_s{s}", "nest": f"td1_{ds2}_{RECIPE[ds2]}CPD{arm2}NSMK_s{s2}"}


def current(ds, s):
    if s == 42:
        tok, _ = GS.load(ds)
        return tok
    return GE.load(ds, s)


def checked(ds, s):
    tok = current(ds, s)
    assert tok[tok.index("--random_seed") + 1] == str(s), (ds, s)
    assert tok[tok.index("--stop_after_epoch") + 1] == str(PRIMARY[ds]), (ds, s)
    assert tok[tok.index("--sinkhorn_schedule_horizon") + 1] == str(SKH[ds]), (ds, s)
    assert tok[tok.index("--epoch") + 1] == "60" and tok[tok.index("--lr_schedule_horizon") + 1] == "60", (ds, s)
    assert tok[tok.index("--epoch_checkpoint_every") + 1] == "5", (ds, s)
    for f in CPD_FLAG + TC_FLAG[:1]:
        assert f not in tok, (ds, s, f)
    assert tok.count("--tag") == 1 and tok.count("--stop_after_epoch") == 1, (ds, s)
    return tok


def command(ds, arm, s, t, stop):
    return GS.build(checked(ds, s), t, CPD_FLAG + ARMS[arm], stop=stop, arm="CPD")


def commands():
    out = {}
    for ds in DATASETS:
        for s in SEEDS:
            for arm in ARMS:
                out[tag(ds, arm, s)] = command(ds, arm, s, tag(ds, arm, s), STOP)
    st = smoke_tags()
    for k, (ds, s, arm, stop) in (("tau", SMOKE_TAU), ("nest", SMOKE_NEST)):
        out[st[k]] = command(ds, arm, s, st[k], stop)
    return out


def check(cmds):
    ok = {}
    pre = ["python", GS.ENTRY_R7, "--route", GS.ROUTE_R7, "--", "train_siglip2.py"]
    for ds in DATASETS:
        old = open(OLD_CPD[ds]).read()
        rebuilt = GS.build(checked(ds, 42), f"td1_{ds}_{RECIPE[ds]}CPD_N{PRIMARY[ds]}_s42", CPD_FLAG, stop=None, arm="CPD") + "\n"
        ok[f"{ds} BASE construction at s42 (11-24 tag, stop {PRIMARY[ds]}) = the 11-24 CPD command file byte for byte"] = rebuilt == old
        for s in SEEDS:
            src = checked(ds, s)
            b = shlex.split(open(os.path.join(HERE, "cmds", tag(ds, "XB", s) + ".cmd")).read().strip())
            t = shlex.split(open(os.path.join(HERE, "cmds", tag(ds, "XT", s) + ".cmd")).read().strip())
            ok[f"{ds} s{s} BASE prefix = stage V8 round-7 entry + route"] = b[:6] == pre
            bb = list(b[6:])
            bb[bb.index("--tag") + 1] = src[src.index("--tag") + 1]
            bb[bb.index("--stop_after_epoch") + 1] = str(PRIMARY[ds])
            ok[f"{ds} s{s} BASE = CURRENT + {CPD_FLAG[0]} except tag and stop"] = bb == src[2:] + CPD_FLAG
            ok[f"{ds} s{s} BASE stop = {STOP}"] = b[b.index("--stop_after_epoch") + 1] == str(STOP)
            tt = list(t)
            tt[tt.index("--tag") + 1] = tag(ds, "XB", s)
            ok[f"{ds} s{s} TC = BASE + {' '.join(TC_FLAG)} except the tag"] = tt == b + TC_FLAG
    st = smoke_tags()
    for k, (ds, s, arm, stop) in (("tau", SMOKE_TAU), ("nest", SMOKE_NEST)):
        sm = shlex.split(open(os.path.join(HERE, "cmds", st[k] + ".cmd")).read().strip())
        full = shlex.split(open(os.path.join(HERE, "cmds", tag(ds, arm, s) + ".cmd")).read().strip())
        ss = list(sm)
        ss[ss.index("--tag") + 1] = tag(ds, arm, s)
        ss[ss.index("--stop_after_epoch") + 1] = str(STOP)
        ok[f"smoke {k} = {tag(ds, arm, s)} except tag and --stop_after_epoch {stop}"] = \
            ss == full and sm[sm.index("--stop_after_epoch") + 1] == str(stop)
    for k, v in sorted(cmds.items()):
        p = os.path.join(HERE, "cmds", k + ".cmd")
        ok[f"{k}.cmd content = generator output"] = os.path.isfile(p) and open(p).read() == v + "\n"
    ok["exactly the 20 generated command files in cmds/"] = sorted(os.listdir(os.path.join(HERE, "cmds"))) == sorted(k + ".cmd" for k in cmds)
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
                print(f"[gen_tcx] {p} exists with different content; refusing", file=sys.stderr)
                return 1
            continue
        with open(p, "w") as f:
            f.write(v + "\n")
    print(f"[gen_tcx] {len(cmds)} commands in {os.path.join(HERE, 'cmds')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
