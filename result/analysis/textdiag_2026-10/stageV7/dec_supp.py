"""Stage V7 U2 semantic supplement S2 (2026-11-13; PREREGISTRATION_U2_SUPP.md): run the UNCHANGED decoding reading
(stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py ...) with heldout_codon_decoding.decode_slot wrapped, so that every
call also computes u2_supp_lib.r2_decoder on exactly the same training / held-out units and word sets. The wrapped call returns the original
result, so the scorer's own output (--out) is unchanged and is compared with the pre-registered decoding output as a positive control.
Kept: codon level, slot m read on its own axis j = m, unshuffled (call order: level codon / codeword x axis x slot x {plain, shuffled}).
Usage (cwd = textdiag_2026-10, PYTHONHASHSEED=0 as the decoding reading):
  dec_supp.py --supp_out S.json -- --mode BIOG -- stagePD/codon_word_decoding.py <decoding args incl. --out>"""
import json, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"; V7 = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(V7)
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, V7)
import heldout_codon_decoding as HD                      # noqa: E402  the module object codon_word_decoding will import
from u2_supp_lib import r2_decoder, THETAS, MIN_SUPPORT, PRIMARY_THETA   # noqa: E402
assert HD.__file__.startswith(WT + "/"), HD.__file__
argv = sys.argv[1:]
assert argv[:1] == ["--supp_out"] and argv[2:3] == ["--"], "usage: dec_supp.py --supp_out S.json -- --mode BIOG -- <scorer> <args>"
SUPP_OUT, REST = argv[1], argv[3:]
assert os.environ.get("PYTHONHASHSEED") == "0", "run at PYTHONHASHSEED=0 like the decoding reading"
CALLS = []
_orig = HD.decode_slot


def _wrapped(train_units, train_labels, test_units, test_labels, n_units, alpha, min_support):
    CALLS.append(r2_decoder(train_units, train_labels, test_units, test_labels, n_units))
    return _orig(train_units, train_labels, test_units, test_labels, n_units, alpha, min_support)


HD.decode_slot = _wrapped
sys.argv = [os.path.join(TD, "stageRA", "postbio_score.py")] + REST
runpy.run_path(sys.argv[0], run_name="__main__")
assert len(CALLS) == 64, f"expected 2 levels x 4 axes x 4 slots x 2 = 64 decode_slot calls, got {len(CALLS)} (an empty vocabulary?)"
per_axis = [CALLS[j * 8 + j * 2] for j in range(4)]       # codon level (first 32 calls), slot m = axis j, unshuffled
json.dump({"definition": "r2 decoder on opt_train known images; held-out known images; codon level; slot = own axis",
           "min_support": MIN_SUPPORT, "thetas": list(THETAS), "primary_theta": PRIMARY_THETA, "decode_calls": len(CALLS),
           "scorer_args": REST, "per_axis": per_axis}, open(SUPP_OUT, "w"), indent=1)
print("[dec_supp] written", SUPP_OUT, [(a["by_theta"][f"{PRIMARY_THETA:.1f}"]["coverage"], a["by_theta"][f"{PRIMARY_THETA:.1f}"]["precision"]) for a in per_axis], flush=True)
