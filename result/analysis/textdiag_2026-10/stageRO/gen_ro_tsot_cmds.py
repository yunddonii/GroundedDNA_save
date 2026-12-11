"""(2026-12-03, stageRO; DESIGN_RO_TSOT.md + Amendment 1) command generator for arms RO and TSOT. Files only: no model, no data, no GPU,
no launch. Writes nothing outside OUTDIR (refuses an existing OUTDIR).

Cells (12): {RO, TSOT} x {CURB = CUR-B stop-59 (stageT2CT/cmds), CPDXB = TCX BASE stop-59 (stageTCX/cmds)} x {coco, nus, flickr}, seed 42.
Smokes (4): Flickr, one per (arm, base), 2 epochs (--stop_after_epoch 1, everything else = the arm cell).
Each arm command = its OWN base command with exactly: the tag changed, the arm flags appended (and, for a smoke, --stop_after_epoch 59 -> 1).
  RO   : --free_router_readout per_slot_lowrank --free_router_readout_rank 192
  TSOT : --routing_sparse_ot_gamma_per_eps 400 --routing_sparse_ot_teacher_only
Pinned per cell (Amendment 1 item 4): the base command (path, sha256), the base lineage record (CUR-B: stageT2CT/out/curb/CURB_OK.json;
CPD-B: stageT2CT/manifests/GREUSE_MANIFEST.json; both sha-checked), the base run directory, its args.txt / log.csv and the epoch checkpoints
(+ runtime sidecars) at both endpoints: primary P (COCO e044, NUS / Flickr e009) and longer L (e059).
Checks: token diff and parsed-args diff vs the base = exactly the expected keys; every arm / smoke argv and every base argv passes the
trainer's 13 startup validators (main() order) under the EDITED SNAPSHOT code; negative controls (broken arm argv) must be refused.

  GDNA_NUM_SEMANTIC_PARTS=5 python gen_ro_tsot_cmds.py SNAPSHOT_TREE OUTDIR"""
import datetime
import difflib
import hashlib
import json
import os
import shlex
import sys

SNAP, OUTDIR = sys.argv[1], sys.argv[2]
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
P = {"coco": 44, "nus": 9, "flickr": 9}
L = 59
SEED = 42
BASES = {
    "CURB": {"cmd_dir": f"{TD}/stageT2CT/cmds", "kind": "CUR-B (stop-59 CURRENT, nest-verified, 11-29)",
             "record": f"{TD}/stageT2CT/out/curb/CURB_OK.json",
             "record_sha": "8ce7da4b488e029258233b7e0900fda0ca7496217bc1f6e1979507bfbec7ac39"},
    "CPDXB": {"cmd_dir": f"{TD}/stageTCX/cmds", "kind": "CPD-B = TCX BASE XB stop-59 (11-28; CURRENT + --routing_plan_detach_pool)",
              "record": f"{TD}/stageT2CT/manifests/GREUSE_MANIFEST.json",
              "record_sha": "18f533c4d7b8e9a38bf6218e3869997939f04d395cc78ee4465383f80a3e6ff1"},
}
ARMS = {
    "RO": {"flags": ["--free_router_readout", "per_slot_lowrank", "--free_router_readout_rank", "192"],
           "parsed": {"free_router_readout": ["shared", "per_slot_lowrank"]},
           "args_txt_new_keys": {"free_router_readout": "per_slot_lowrank", "free_router_readout_rank": "192",
                                 "routing_sparse_ot_teacher_only": "False"}},
    "TSOT": {"flags": ["--routing_sparse_ot_gamma_per_eps", "400", "--routing_sparse_ot_teacher_only"],
             "parsed": {"routing_sparse_ot_gamma_per_eps": [None, 400.0], "routing_sparse_ot_teacher_only": [False, True]},
             "args_txt_new_keys": {"free_router_readout": "shared", "free_router_readout_rank": "192",
                                   "routing_sparse_ot_teacher_only": "True"}},
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag(ds, base, arm="", smoke=False):
    return f"td1_{ds}_{RECIPE[ds]}{base}{arm}" + ("SMK_N1" if smoke else f"_N{L}") + f"_s{SEED}"


def set_value(tokens, flag, old, new):
    idx = [i for i, t in enumerate(tokens) if t == flag]
    assert len(idx) == 1 and tokens[idx[0] + 1] == old, (flag, old, idx)
    out = list(tokens); out[idx[0] + 1] = new
    return out


def trainer_argv(tokens):
    i = tokens.index("--")
    assert os.path.basename(tokens[i + 1]) == "train_siglip2.py"
    return tokens[i + 2:]


def base_runs(base):
    rec = BASES[base]
    h = sha(rec["record"])
    assert h == rec["record_sha"], f"{rec['record']} is not the recorded file"
    j = json.load(open(rec["record"]))
    runs, cmd_sha = {}, {}
    if base == "CURB":
        assert j["pass"] is True and all(v == "PASS" for v in j["entries"].values())
        for d in j["run_dirs"]:
            for ds in RECIPE:
                if os.path.basename(d).endswith("_" + tag(ds, "CURB") + "+bs+64+e+60+proj_lr+0.001"):
                    runs[ds] = d
    else:
        assert j["complete"] is True and not j["missing"]
        for e in j["entries"]:
            if e["seed"] == SEED:
                assert e["cpdb_tag"] == tag(e["dataset"], "CPDXB")
                runs[e["dataset"]] = e["run"]; cmd_sha[e["dataset"]] = e["command"]["sha256"]
    assert sorted(runs) == sorted(RECIPE), runs
    return runs, cmd_sha, [rec["record"], h]


def main():
    assert os.environ.get("GDNA_NUM_SEMANTIC_PARTS") == "5"
    if os.path.exists(OUTDIR):
        print(f"{OUTDIR} exists; refusing"); return 2
    sys.path.insert(0, SNAP)
    import train_siglip2 as TR  # the EDITED snapshot
    from config import Config
    assert os.path.realpath(TR.__file__).startswith(os.path.realpath(SNAP) + "/"), TR.__file__
    validators = [TR._validate_path_consistency_args, TR._validate_train_routing_mode_args, TR._validate_anchor_source_args,
                  TR._validate_routing_key_source_args, TR._validate_routing_space_args, TR._validate_text_code_kl_share_args,
                  TR._validate_cibhash_path_args, TR._validate_free_router_args, TR._validate_r7_args,
                  TR._validate_epoch_checkpoint_args, TR._validate_ema_writer_args, TR._validate_u2_args,
                  TR.validate_codon_input_mix_args]
    import ast, inspect
    called = [n.func.id for n in ast.walk(ast.parse(inspect.getsource(TR.main)))
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and "validate" in n.func.id]
    assert called == [v.__name__ for v in validators], called        # the same 13 validators, in main()'s order

    def parse(argv):
        return Config.build_parser().parse_args(argv)

    def validate(argv):
        a = parse(argv)
        for v in validators:
            v(a)
        return a

    os.makedirs(os.path.join(OUTDIR, "cmds")); os.makedirs(os.path.join(OUTDIR, "cmd_diffs"))
    entries, negatives = [], []
    for base in BASES:
        runs, rec_cmd_sha, record = base_runs(base)
        for ds in ("coco", "nus", "flickr"):
            bpath = os.path.join(BASES[base]["cmd_dir"], tag(ds, base) + ".cmd")
            btext = open(bpath).read(); bsha = sha(bpath)
            if ds in rec_cmd_sha:
                assert rec_cmd_sha[ds] == bsha, f"{bpath}: sha differs from the lineage record"
            btok = shlex.split(btext)
            assert btok.count("--tag") == 1 and btok[btok.index("--tag") + 1] == tag(ds, base)
            b_args = validate(trainer_argv(btok))                       # the base itself passes under the snapshot
            assert b_args.random_seed == SEED and b_args.stop_after_epoch == L
            run = runs[ds]
            at = open(os.path.join(run, "args.txt")).read()
            assert f"/{os.path.basename(run)}" in at and ("_" + tag(ds, base) + "+") in run
            files = {}
            for rel in ["args.txt", "log.csv"] + [f"epoch_ckpt/e{e:03d}/model_state_dict.pth{x}" for e in (P[ds], L) for x in ("", ".runtime.json")]:
                p = os.path.join(run, rel)
                files[rel] = {"path": p, "sha256": sha(p) if os.path.isfile(p) else None, "exists": os.path.isfile(p)}
            assert all(f["exists"] for f in files.values()), files
            for arm, spec in ARMS.items():
                for smoke in ((False, True) if ds == "flickr" else (False,)):
                    t = tag(ds, base, arm, smoke)
                    tok = set_value(btok, "--tag", tag(ds, base), t)
                    if smoke:
                        tok = set_value(tok, "--stop_after_epoch", str(L), "1")
                    tok = tok + spec["flags"]
                    a = validate(trainer_argv(tok))
                    pa, pb = vars(a), vars(b_args)
                    pdiff = {k: [pb.get(k), pa.get(k)] for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)}
                    exp = dict(spec["parsed"], tag=[[tag(ds, base)], [t]])
                    if smoke:
                        exp["stop_after_epoch"] = [L, 1]
                    assert pdiff == exp, (t, pdiff, exp)
                    text = shlex.join(tok) + "\n"
                    cpath = os.path.join(OUTDIR, "cmds", t + ".cmd")
                    with open(cpath, "x") as f:
                        f.write(text)
                    ud = "".join(difflib.unified_diff([x + "\n" for x in btok], [x + "\n" for x in tok],
                                                      fromfile=bpath, tofile=cpath, n=1))
                    dpath = os.path.join(OUTDIR, "cmd_diffs", t + ".diff")
                    with open(dpath, "x") as f:
                        f.write(ud)
                    sm = difflib.SequenceMatcher(a=btok, b=tok, autojunk=False)
                    ops = [[op, btok[i1:i2], tok[j1:j2]] for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]
                    entries.append({
                        "arm": arm, "base": base, "base_kind": BASES[base]["kind"], "dataset": ds, "seed": SEED,
                        "kind": "smoke" if smoke else "cell", "tag": t, "cmd": {"path": cpath, "sha256": sha(cpath)},
                        "diff": {"path": dpath, "sha256": sha(dpath), "token_ops": ops}, "parsed_args_diff": pdiff,
                        "base_cmd": {"path": bpath, "sha256": bsha, "tag": tag(ds, base)}, "base_lineage_record": record,
                        "base_run": run, "base_files": files,
                        "endpoints": ({"primary": f"e{P[ds]:03d}", "longer": f"e{L:03d}"} if not smoke else
                                      {"note": "smoke: epochs 0-1 only; no endpoint, no epoch checkpoint (every 5)"}),
                        "expected_args_txt_new_keys": spec["args_txt_new_keys"],
                        "validators_passed_under": SNAP})
    # negative controls: the same validator chain must refuse broken arm commands
    e0 = [e for e in entries if e["arm"] == "TSOT" and e["kind"] == "cell"][0]
    tk = trainer_argv(shlex.split(open(e0["cmd"]["path"]).read()))
    e1 = [e for e in entries if e["arm"] == "RO" and e["kind"] == "cell"][0]
    rk = trainer_argv(shlex.split(open(e1["cmd"]["path"]).read()))
    cases = [("TSOT without --routing_adaptive_topp", [x for x in tk if x != "--routing_adaptive_topp"], "add --routing_adaptive_topp"),
             ("TSOT + --no_routing_adaptive_topp", tk + ["--no_routing_adaptive_topp"], "SOT-everywhere"),
             ("TSOT with --plan_distill_target premask", set_value(tk, "--plan_distill_target", "postmask", "premask"),
              "needs --plan_distill_target postmask"),
             ("RO with --free_router none", set_value(rk, "--free_router", "anchors", "none"), "requires --free_router anchors")]
    for name, argv, needle in cases:
        try:
            validate(argv); got = None
        except ValueError as ex:
            got = str(ex)
        negatives.append({"case": name, "refused": got is not None and needle in got, "message": got})
    man = {"version": 1, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "generator": [os.path.abspath(__file__), sha(os.path.abspath(__file__))], "snapshot": SNAP,
           "snapshot_manifest": [os.path.join(SNAP, "COPY_MANIFEST.json"), sha(os.path.join(SNAP, "COPY_MANIFEST.json"))],
           "rule": "arm = own base command + tag change + arm flags (+ smoke: stop 59 -> 1); parsed-args diff == expected keys exactly",
           "arms": {k: v["flags"] for k, v in ARMS.items()}, "P": P, "L": L,
           "n_cells": sum(e["kind"] == "cell" for e in entries), "n_smokes": sum(e["kind"] == "smoke" for e in entries),
           "negative_controls": negatives, "all_negatives_refused": all(n["refused"] for n in negatives), "entries": entries}
    with open(os.path.join(OUTDIR, "RO_TSOT_CMD_MANIFEST.json"), "x") as f:
        json.dump(man, f, indent=1)
    print(f"cells {man['n_cells']}, smokes {man['n_smokes']}, negatives refused {man['all_negatives_refused']}")
    return 0 if (man["n_cells"] == 12 and man["n_smokes"] == 4 and man["all_negatives_refused"]) else 1


if __name__ == "__main__":
    sys.exit(main())
