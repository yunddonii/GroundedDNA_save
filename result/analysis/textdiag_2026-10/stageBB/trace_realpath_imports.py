"""Stage BB (2026-11-25): the module set the real-path checks actually load (memory: pin the traced import set, not a hand list).
Run under the BIOG wrapper exactly like the checks:  stageRA/postbio_score.py --mode BIOG -- stageBB/trace_realpath_imports.py --out J
Builds real_path_checks.Env() (imports the shared model / loader / trainer / runtime / parser modules and verifies the wrapper), imports
check_bb and fz_oldcache_control and resolves fz_oldcache_control's runtime helpers. Calls the args parser on the FZ smoke run (args.txt / config.pt only); opens no checkpoint, cache or dataset. Writes the
sorted list of every loaded .py under the worktree or the main tree (the file sys.path actually resolved) with its sha256."""
import argparse, hashlib, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("real_path_checks", os.path.join(HERE, "real_path_checks.py"))
    RPC = importlib.util.module_from_spec(spec); spec.loader.exec_module(RPC)
    env = RPC.Env()
    # the scorers' args parser imports regen_viz_routing lazily (whichever tree sys.path then resolves) and loads
    # dna_utils/args_txt_sign.py by path; call it once on the FZ smoke run (reads args.txt / config.pt only, no checkpoint)
    import glob
    runs = glob.glob("/home/yschoi/GroundedDNA/result/*_td1_flickr_V6fK64apG0PSFZSMK_s42+bs+64+e+60+proj_lr+0.001")
    assert len(runs) == 1, runs
    env.args(runs[0])
    sys.path.insert(0, HERE)
    import check_bb  # noqa: F401
    import fz_oldcache_control as FC
    FC._runtime()
    roots = ("/home/yschoi/gdna_textdiag/", "/home/yschoi/GroundedDNA/")
    files = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values())
                    if getattr(m, "__file__", None) and os.path.isabs(m.__file__) and m.__file__.endswith(".py") and os.path.isfile(m.__file__)
                    and os.path.realpath(m.__file__).startswith(roots)})
    files = sorted(set(files) | {os.path.realpath(__file__), os.path.realpath(RPC.__file__)}
                   | {os.path.realpath(p) for p in RPC.loaded_by_path()})
    out = {"wrapper": env.wrapper, "files": {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}}
    json.dump(out, open(a.out, "w"), indent=1)
    print(len(files), "files")
    for f in files:
        print(f)


if __name__ == "__main__":
    main()
