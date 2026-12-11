"""(2026-12-03, NOT package) Copy of gdna_native_dev/native/run_traced.py with ONE addition: a sys.addaudithook 'open' hook that records,
in THIS process, every opened path that is an official split list (<root>/<DS>/setting1/test.txt or database.txt) or lies under /data.
They go to the record as "official_opens" / "data_opens"; not_check_imports.py refuses a record with either non-empty. The hook only
records (it never blocks). DataLoader worker processes are forks and record nothing (as in run_traced.py).
---- original header (run_traced.py) ----
Run one Python entry script as `python SCRIPT ARGS...` would, and record the module files it actually loaded.
The script runs with run_name '__main__', sys.argv = [SCRIPT, ARGS...] and sys.path[0] = the script's directory (as for a
direct `python SCRIPT`). When it ends -- normally, by SystemExit, or by an exception -- the realpaths of every module
file loaded in THIS process are written to OUT_JSON (exclusive create); the exit status is the script's own.

usage: python not_run_traced.py OUT_JSON SCRIPT [ARGS...]
"""
import json
import os
import runpy
import sys

_OFFICIAL, _DATA = [], []


def _classify(path):
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, str):
        return
    p = os.path.abspath(path)
    parts = p.split(os.sep)
    if len(parts) >= 3 and parts[-2] == "setting1" and parts[-1] in ("test.txt", "database.txt"):
        _OFFICIAL.append(p)
    if p == "/data" or p.startswith("/data/"):
        _DATA.append(p)


def _hook(event, args):
    if event == "open" and args:
        try:
            _classify(args[0])
        except Exception:
            pass


def loaded_files():
    return sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values())
                   if isinstance(getattr(m, "__file__", None), str) and os.path.isabs(m.__file__)})


def main():
    if len(sys.argv) < 3:
        print("usage: not_run_traced.py OUT_JSON SCRIPT [ARGS...]", file=sys.stderr)
        return 2
    out, script = os.path.abspath(sys.argv[1]), sys.argv[2]
    if os.path.exists(out):
        print(f"not_run_traced: {out} exists; refusing", file=sys.stderr)
        return 2
    sys.addaudithook(_hook)
    argv = [script] + sys.argv[3:]
    sys.argv = argv
    sys.path[0] = os.path.dirname(os.path.abspath(script))
    status = {"exit": None}
    try:
        runpy.run_path(script, run_name="__main__")
        status["exit"] = 0
    except SystemExit as error:
        status["exit"] = error.code
        raise
    except BaseException as error:
        status["exit"] = f"exception {type(error).__name__}"
        raise
    finally:
        with open(out, "x") as handle:
            json.dump({"script": os.path.realpath(script), "argv": argv, "pid": os.getpid(), "exit": status["exit"],
                       "files": loaded_files(), "official_opens": sorted(set(_OFFICIAL)), "data_opens": sorted(set(_DATA))},
                      handle, indent=0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
