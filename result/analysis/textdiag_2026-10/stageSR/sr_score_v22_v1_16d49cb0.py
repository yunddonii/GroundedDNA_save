"""SR scorer entry point for contract v2.2: the sr_score.py CLI, unchanged, after sr_contract_v22.apply().

Same arguments as sr_score.py. The scorer's own output file is not modified; a sidecar <out>.contract.json records the contract version,
the contract and entry-point sha256 and the sha256 of the output it describes.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sr_contract_v22 as C  # noqa: E402

C.apply()
import sr_score as S  # noqa: E402


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _out_arg(argv):
    for i, x in enumerate(argv):
        if x == "--out" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--out="):
            return x.split("=", 1)[1]
    return None


if __name__ == "__main__":
    out = _out_arg(sys.argv[1:])
    try:
        S.main()
        rc = 0
    except SystemExit as e:  # --compat exits with its pass status
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    if out and os.path.exists(out):
        side = {"sr_contract": C.VERSION, "decided": C.DECIDED, "contract_state": C.state(),
                "sr_contract_v22_sha256": _sha(C.__file__), "sr_score_v22_sha256": _sha(os.path.abspath(__file__)),
                "output": os.path.abspath(out), "output_sha256": _sha(out), "flickr_own_slot": C.OWN_SLOT["flickr"]}
        tmp = out + ".contract.json.tmp"
        with open(tmp, "x") as f:
            json.dump(side, f, indent=1)
        os.replace(tmp, out + ".contract.json")
    sys.exit(rc)
