"""(2026-12-03, stageRO seed expansion; copy of stageRO/gen_ro_tsot_cmds.py, diff gen_ro_seed_cmds_vs_gen_ro_tsot_cmds.diff) command
generator for the CPD + RO seed-expansion cells. Files only: no model, no data, no GPU, no launch. Writes nothing outside OUTDIR (refuses an
existing OUTDIR).

Cells (6): RO x CPDXB (= TCX BASE stop-59, stageTCX/cmds) x {coco, nus, flickr} x seeds {43, 44}. No CURRENT + RO, no TSOT, no smoke.
Each arm command = its OWN seed-matched base command with exactly: the tag changed and the RO flags appended
  RO : --free_router_readout per_slot_lowrank --free_router_readout_rank 192
Pinned per cell: the base command (path, sha256 = the G-reuse lineage record), the base run directory, its args.txt / log.csv and the epoch
checkpoints (+ runtime sidecars) at P (COCO e044, NUS / Flickr e009) and L (e059).
Checks (all must hold, else exit 1):
  - token diff and parsed-args diff vs the base = exactly the expected ops / keys;
  - the s42 RO command actually run (stageRO/cmdgen_20261203, sha = its manifest record) vs its s42 base differs in EXACTLY the same way
    (token ops and parsed-args diff equal after the seed in the tag is normalised);
  - the seed's base command vs the s42 base command differs only in --tag and --random_seed;
  - every arm argv and every base argv passes the trainer's 13 startup validators (main() order) of the SHARED applied tree, whose
    config / model / train sha256 must be the RO application's (9d1600ba / ff5c9613 / b7122519) before and after the import;
  - negative controls: the validators refuse RO with --free_router none; the diff check refuses an arm token list with one extra changed
    token, a missing RO flag, or a base of the other seed.
  GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python gen_ro_seed_cmds.py /home/yschoi/gdna_textdiag OUTDIR"""
import sys
sys.dont_write_bytecode = True          # importing the shared tree must not write bytecode there
import datetime  # noqa: E402
import difflib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shlex  # noqa: E402

TREE, OUTDIR = (sys.argv[1], sys.argv[2]) if len(sys.argv) == 3 else (None, None)
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SHARED = "/home/yschoi/gdna_textdiag"
APPLIED = {"config.py": "9d1600ba7b54aa6cb97883eb65f9187cbdf0c2b6215b966d9e4fb1f0ef76b3c4",
           "model_siglip2.py": "ff5c96138c479e69dac25ea14761f562ab6d4405c1ab0c386c4da5e03fe4198f",
           "train_siglip2.py": "b712251934f3f971569d1820e925613f36b906867cc3443826779358b23f968c"}
S42_MAN = f"{TD}/stageRO/cmdgen_20261203/RO_TSOT_CMD_MANIFEST.json"
S42_MAN_SHA = "069eff52c4bbae7d8f7244e91534bafddb982744dd7729474d459b231133d97f"
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
P = {"coco": 44, "nus": 9, "flickr": 9}
L = 59
SEEDS = (43, 44)
BASE = "CPDXB"
BASES = {
    "CPDXB": {"cmd_dir": f"{TD}/stageTCX/cmds", "kind": "CPD-B = TCX BASE XB stop-59 (11-28; CURRENT + --routing_plan_detach_pool)",
              "record": f"{TD}/stageT2CT/manifests/GREUSE_MANIFEST.json",
              "record_sha": "18f533c4d7b8e9a38bf6218e3869997939f04d395cc78ee4465383f80a3e6ff1"},
}
RO_FLAGS = ["--free_router_readout", "per_slot_lowrank", "--free_router_readout_rank", "192"]
RO_PARSED = {"free_router_readout": ["shared", "per_slot_lowrank"]}
RO_NEW_KEYS = {"free_router_readout": "per_slot_lowrank", "free_router_readout_rank": "192", "routing_sparse_ot_teacher_only": "False",
               "codon_input_mix": "top1"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag(ds, seed, arm=""):
    return f"td1_{ds}_{RECIPE[ds]}{BASE}{arm}_N{L}_s{seed}"


def set_value(tokens, flag, old, new):
    idx = [i for i, t in enumerate(tokens) if t == flag]
    assert len(idx) == 1 and tokens[idx[0] + 1] == old, (flag, old, idx)
    out = list(tokens); out[idx[0] + 1] = new
    return out


def trainer_argv(tokens):
    i = tokens.index("--")
    assert os.path.basename(tokens[i + 1]) == "train_siglip2.py"
    return tokens[i + 2:]


def token_ops(btok, tok):
    sm = difflib.SequenceMatcher(a=btok, b=tok, autojunk=False)
    return [[op, btok[i1:i2], tok[j1:j2]] for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


def expected_ops(base_tag, arm_tag):
    return [["replace", [base_tag], [arm_tag]], ["insert", [], list(RO_FLAGS)]]


def ops_problems(btok, tok, base_tag, arm_tag):
    """[] when tok = btok with exactly the tag replaced and the RO flags appended (nothing else)."""
    got = token_ops(btok, tok)
    bad = []
    if got != expected_ops(base_tag, arm_tag):
        bad.append(f"token ops {got} != expected {expected_ops(base_tag, arm_tag)}")
    if tok[-len(RO_FLAGS):] != RO_FLAGS:
        bad.append("RO flags are not appended at the end")
    return bad


def normalise_seed(ops, seed):
    return json.loads(json.dumps(ops).replace(f"_s{seed}", "_sSEED"))


def base_runs():
    rec = BASES[BASE]
    h = sha(rec["record"])
    assert h == rec["record_sha"], f"{rec['record']} is not the recorded file"
    j = json.load(open(rec["record"]))
    assert j["complete"] is True and not j["missing"]
    runs, cmd_sha = {}, {}
    for e in j["entries"]:
        assert e["cpdb_tag"] == tag(e["dataset"], e["seed"])
        runs[(e["dataset"], e["seed"])] = e["run"]
        cmd_sha[(e["dataset"], e["seed"])] = e["command"]["sha256"]
    assert sorted(runs) == sorted((ds, s) for ds in RECIPE for s in (42, 43, 44)), sorted(runs)
    return runs, cmd_sha, [rec["record"], h]


def applied_ok():
    return {f: sha(os.path.join(SHARED, f)) for f in APPLIED} == APPLIED


def main():
    assert os.environ.get("GDNA_NUM_SEMANTIC_PARTS") == "5"
    if TREE is None:
        print(__doc__.splitlines()[-1]); return 2
    if os.path.realpath(TREE) != os.path.realpath(SHARED):
        print("the validators must come from the shared applied tree"); return 2
    if os.path.exists(OUTDIR):
        print(f"{OUTDIR} exists; refusing"); return 2
    if not applied_ok():
        print("shared tree config / model / train differ from the RO application; refusing"); return 3
    sys.path.insert(0, TREE)
    import train_siglip2 as TR  # the SHARED applied tree
    from config import Config
    assert os.path.realpath(TR.__file__) == os.path.realpath(os.path.join(SHARED, "train_siglip2.py")), TR.__file__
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

    def pdiff(a, b):
        pa, pb = vars(a), vars(b)
        return {k: [pb.get(k), pa.get(k)] for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)}

    # the s42 reference: the RO command actually run vs its s42 base, recomputed from the files
    assert sha(S42_MAN) == S42_MAN_SHA, "the s42 command manifest is not the recorded file"
    s42 = {e["dataset"]: e for e in json.load(open(S42_MAN))["entries"] if e["arm"] == "RO" and e["base"] == BASE and e["kind"] == "cell"}
    assert sorted(s42) == sorted(RECIPE)
    runs, rec_cmd_sha, record = base_runs()
    ref = {}
    for ds, e in s42.items():
        assert sha(e["cmd"]["path"]) == e["cmd"]["sha256"] and sha(e["base_cmd"]["path"]) == e["base_cmd"]["sha256"]
        assert e["base_cmd"]["sha256"] == rec_cmd_sha[(ds, 42)]
        b42, a42 = shlex.split(open(e["base_cmd"]["path"]).read()), shlex.split(open(e["cmd"]["path"]).read())
        ops42 = token_ops(b42, a42)
        assert ops42 == e["diff"]["token_ops"] and not ops_problems(b42, a42, tag(ds, 42), tag(ds, 42, "RO"))
        ref[ds] = {"base_tok": b42, "ops": ops42, "pdiff": pdiff(validate(trainer_argv(a42)), validate(trainer_argv(b42))),
                   "cmd": [e["cmd"]["path"], e["cmd"]["sha256"]], "base_cmd": [e["base_cmd"]["path"], e["base_cmd"]["sha256"]]}
    os.makedirs(os.path.join(OUTDIR, "cmds")); os.makedirs(os.path.join(OUTDIR, "cmd_diffs"))
    entries, negatives = [], []
    for seed in SEEDS:
        for ds in ("coco", "nus", "flickr"):
            bpath = os.path.join(BASES[BASE]["cmd_dir"], tag(ds, seed) + ".cmd")
            btext = open(bpath).read(); bsha = sha(bpath)
            assert rec_cmd_sha[(ds, seed)] == bsha, f"{bpath}: sha differs from the lineage record"
            btok = shlex.split(btext)
            assert btok.count("--tag") == 1 and btok[btok.index("--tag") + 1] == tag(ds, seed)
            b_args = validate(trainer_argv(btok))                       # the base itself passes under the applied tree
            assert b_args.random_seed == seed and b_args.stop_after_epoch == L
            bs = token_ops(ref[ds]["base_tok"], btok)                   # this seed's base vs the s42 base: tag + seed only
            assert bs == [["replace", [tag(ds, 42)], [tag(ds, seed)]], ["replace", ["42"], [str(seed)]]], (ds, seed, bs)
            assert ref[ds]["base_tok"][ref[ds]["base_tok"].index("--random_seed") + 1] == "42"
            run = runs[(ds, seed)]
            at = open(os.path.join(run, "args.txt")).read()
            assert f"/{os.path.basename(run)}" in at and ("_" + tag(ds, seed) + "+") in run
            files = {}
            for rel in ["args.txt", "log.csv"] + [f"epoch_ckpt/e{e:03d}/model_state_dict.pth{x}" for e in (P[ds], L) for x in ("", ".runtime.json")]:
                p = os.path.join(run, rel)
                files[rel] = {"path": p, "sha256": sha(p) if os.path.isfile(p) else None, "exists": os.path.isfile(p)}
            assert all(f["exists"] for f in files.values()), files
            t = tag(ds, seed, "RO")
            tok = set_value(btok, "--tag", tag(ds, seed), t) + RO_FLAGS
            bad = ops_problems(btok, tok, tag(ds, seed), t)
            assert not bad, (t, bad)
            a = validate(trainer_argv(tok))
            pd = pdiff(a, b_args)
            assert pd == dict(RO_PARSED, tag=[[tag(ds, seed)], [t]]), (t, pd)
            same_as_s42 = (normalise_seed(token_ops(btok, tok), seed) == normalise_seed(ref[ds]["ops"], 42)
                           and normalise_seed(pd, seed) == normalise_seed(ref[ds]["pdiff"], 42))
            assert same_as_s42, (t, "differs from the s42 RO vs base diff")
            if any(d.endswith("_" + t + "+bs+64+e+60+proj_lr+0.001") for d in os.listdir("/home/yschoi/GroundedDNA/result")):
                raise SystemExit(f"{t}: an arm run directory already exists")
            text = shlex.join(tok) + "\n"
            cpath = os.path.join(OUTDIR, "cmds", t + ".cmd")
            with open(cpath, "x") as f:
                f.write(text)
            ud = "".join(difflib.unified_diff([x + "\n" for x in btok], [x + "\n" for x in tok], fromfile=bpath, tofile=cpath, n=1))
            dpath = os.path.join(OUTDIR, "cmd_diffs", t + ".diff")
            with open(dpath, "x") as f:
                f.write(ud)
            entries.append({
                "arm": "RO", "base": BASE, "base_kind": BASES[BASE]["kind"], "dataset": ds, "seed": seed, "kind": "cell", "tag": t,
                "cmd": {"path": cpath, "sha256": sha(cpath)}, "diff": {"path": dpath, "sha256": sha(dpath), "token_ops": token_ops(btok, tok)},
                "parsed_args_diff": pd, "same_diff_as_s42": same_as_s42, "s42_reference": {"cmd": ref[ds]["cmd"], "base_cmd": ref[ds]["base_cmd"]},
                "base_cmd": {"path": bpath, "sha256": bsha, "tag": tag(ds, seed)}, "base_vs_s42_base_token_ops": bs,
                "base_lineage_record": record, "base_run": run, "base_files": files,
                "endpoints": {"primary": f"e{P[ds]:03d}", "longer": f"e{L:03d}"},
                "expected_args_txt_new_keys_vs_base": RO_NEW_KEYS, "validators_passed_under": TREE})
    # negative controls: the validators and the diff check must refuse broken commands
    e1 = entries[0]
    rk = shlex.split(open(e1["cmd"]["path"]).read())
    bk = shlex.split(open(e1["base_cmd"]["path"]).read())
    try:
        validate(set_value(trainer_argv(rk), "--free_router", "anchors", "none")); got = None
    except ValueError as ex:
        got = str(ex)
    negatives.append({"case": "validators: RO with --free_router none", "refused": got is not None and "requires --free_router anchors" in got,
                      "message": got})
    lr_i = rk.index("--epoch") + 1
    extra = list(rk); extra[lr_i] = str(int(extra[lr_i]) + 1)
    negatives.append({"case": "diff check: one extra changed token (--epoch)",
                      "refused": bool(ops_problems(bk, extra, e1["base_cmd"]["tag"], e1["tag"]))})
    negatives.append({"case": "diff check: RO rank flag missing",
                      "refused": bool(ops_problems(bk, rk[:-2], e1["base_cmd"]["tag"], e1["tag"]))})
    other = [e for e in entries if e["dataset"] == e1["dataset"] and e["seed"] != e1["seed"]][0]
    ok_ = shlex.split(open(other["base_cmd"]["path"]).read())
    negatives.append({"case": "diff check: the arm command against the other seed's base",
                      "refused": bool(ops_problems(ok_, rk, other["base_cmd"]["tag"], e1["tag"]))})
    if not applied_ok():
        print("shared tree changed during generation; refusing"); return 3
    man = {"version": 1, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "generator": [os.path.abspath(__file__), sha(os.path.abspath(__file__))], "validators_tree": TREE, "applied_sha256": APPLIED,
           "s42_cmd_manifest": [S42_MAN, S42_MAN_SHA],
           "rule": "arm = own seed-matched base command + tag change + RO flags; parsed-args diff == expected keys exactly; the same diff as s42",
           "arm_flags": RO_FLAGS, "P": P, "L": L, "seeds": list(SEEDS), "n_cells": len(entries),
           "negative_controls": negatives, "all_negatives_refused": all(n["refused"] for n in negatives), "entries": entries}
    with open(os.path.join(OUTDIR, "RO_SEED_CMD_MANIFEST.json"), "x") as f:
        json.dump(man, f, indent=1)
    print(f"cells {man['n_cells']}, same diff as s42 {all(e['same_diff_as_s42'] for e in entries)}, "
          f"negatives refused {man['all_negatives_refused']} ({len(negatives)})")
    return 0 if (man["n_cells"] == 6 and man["all_negatives_refused"] and all(e["same_diff_as_s42"] for e in entries)) else 1


if __name__ == "__main__":
    sys.exit(main())
