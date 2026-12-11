"""(2026-12-03) Static check of the real CPD + RO refit command files against the shared-tree trainer (no model build, no data, no GPU).
The validator block is copied from stageRO/gen_ro_tsot_cmds.py main() (same 13 startup validators, AST-checked to be the ones main() calls,
in order), pointed at the shared tree (RO source applied; config / model / train shas asserted). Each of the 4 commands must parse and
pass all 13; two negative controls from the RO report (RO with --free_router none; rank 0) must be refused.
Usage: GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES= static_validate_rotrf.py"""
import ast, hashlib, inspect, os, sys
WT = "/home/yschoi/gdna_textdiag"; CMDS = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageROT/refit/cmds"
SRC = {"config.py": "9d1600ba7b54aa6cb97883eb65f9187cbdf0c2b6215b966d9e4fb1f0ef76b3c4",
       "model_siglip2.py": "ff5c96138c479e69dac25ea14761f562ab6d4405c1ab0c386c4da5e03fe4198f",
       "train_siglip2.py": "b712251934f3f971569d1820e925613f36b906867cc3443826779358b23f968c"}


def main():
    assert os.environ.get("GDNA_NUM_SEMANTIC_PARTS") == "5"
    for f, h in SRC.items():
        assert hashlib.sha256(open(os.path.join(WT, f), "rb").read()).hexdigest() == h, f
    sys.path.insert(0, WT)
    import train_siglip2 as TR
    from config import Config
    assert os.path.realpath(TR.__file__) == os.path.join(WT, "train_siglip2.py"), TR.__file__
    validators = [TR._validate_path_consistency_args, TR._validate_train_routing_mode_args, TR._validate_anchor_source_args,
                  TR._validate_routing_key_source_args, TR._validate_routing_space_args, TR._validate_text_code_kl_share_args,
                  TR._validate_cibhash_path_args, TR._validate_free_router_args, TR._validate_r7_args,
                  TR._validate_epoch_checkpoint_args, TR._validate_ema_writer_args, TR._validate_u2_args,
                  TR.validate_codon_input_mix_args]
    called = [n.func.id for n in ast.walk(ast.parse(inspect.getsource(TR.main)))
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and "validate" in n.func.id]
    assert called == [v.__name__ for v in validators], called

    def validate(argv):
        a = Config.build_parser().parse_args(argv)
        for v in validators:
            v(a)
        return a

    ok = True
    for f in sorted(os.listdir(CMDS)):
        t = open(os.path.join(CMDS, f)).read().split(); argv = t[t.index("train_siglip2.py") + 1:]
        try:
            a = validate(argv)
            print(f"PASS {f}: 13 validators; free_router_readout={a.free_router_readout} rank={a.free_router_readout_rank} "
                  f"plan_detach={a.routing_plan_detach_pool} stop={a.stop_after_epoch} selection={a.selection_mode} val={a.val_split_ratio}")
        except (Exception, SystemExit) as ex:  # noqa: BLE001
            ok = False; print(f"FAIL {f}: {type(ex).__name__}: {ex}")
        if f.endswith("_N59_s42.cmd") and "coco" in f:
            for name, mut in (("free_router none", lambda x: [y if y != "anchors" else "none" for y in x]),
                              ("rank 0", lambda x: [y if y != "192" else "0" for y in x])):
                try:
                    validate(mut(argv)); ok = False; print(f"MISSED negative ({name}) on {f}")
                except (Exception, SystemExit) as ex:  # noqa: BLE001
                    print(f"REFUSED negative ({name}): {type(ex).__name__}: {str(ex)[:160]}")
    print("static_validate", "PASS" if ok else "FAIL"); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
