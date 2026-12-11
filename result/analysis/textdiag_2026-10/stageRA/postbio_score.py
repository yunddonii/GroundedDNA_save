"""Addendum PB (2026-10-30, branch A): run an UNCHANGED interpretability scorer on the bio-projected DNA instead of the raw bases.
The wrapper imports the worktree `model_siglip2` first (the module object every scorer imports) and wraps SigLIP2SemanticOTModel.forward:
on deployment forwards (not training, no caption input -- the criterion cwm_score.py uses) the output's 15-base sequence
`base_indices` [B, 5*3] is replaced by its DP projection (dna_utils.batch_project_to_valid, GC .40-.60, max homopolymer run 3 = the
evaluator's defaults and the runs' args), and `base_indices_per_codebook` [B, 5, 3] by the same projection reshaped. Codebook indices are
untouched (codeword-level readings stay pre-projection by construction). Usage:
  postbio_score.py --mode PASS|BIO -- <scorer.py> <scorer args...>
PASS = no change (positive control: must reproduce the existing scores). BIOG = global-first tie-break (same edit count). Prints the fraction of local-slot codons the projection changed.
"""
import os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np                                           # noqa: E402
import torch                                                 # noqa: E402
import model_siglip2 as MS                                   # noqa: E402  worktree module FIRST
from dna_utils.bio_constraints import batch_project_to_valid  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slot_aware_projection import batch_global_first          # noqa: E402
assert MS.__file__.startswith(WT + "/"), MS.__file__

argv = sys.argv[1:]
assert argv[:1] == ["--mode"] and argv[2:3] == ["--"] and argv[1] in ("PASS", "BIO", "BIOG", "BIOG_NOGLOBAL"), "usage: postbio_score.py --mode PASS|BIO|BIOG|BIOG_NOGLOBAL -- <scorer.py> <args...>"
MODE, SCORER, REST = argv[1], argv[3], argv[4:]
DUMP = os.environ.get("POSTBIO_DUMP"); RAW = []      # optional: save the raw (pre-projection) 15-base codes of every deployment forward
CNT = {"deploy_forwards": 0, "rows": 0, "codons_changed": np.zeros(4, dtype=np.int64), "rows_changed": 0, "edit_sum": 0}
_orig_forward = MS.SigLIP2SemanticOTModel.forward


def _forward(self, *a, **kw):
    out = _orig_forward(self, *a, **kw)
    if self.training or kw.get("cached_text_part_raw") is not None:
        return out
    bi = out.get("base_indices"); bpc = out.get("base_indices_per_codebook")
    if bi is None or bpc is None:
        return out
    B, M, Lc = bpc.shape
    assert (M, Lc) == (5, 3) and tuple(bi.shape) == (B, 15) and torch.equal(bpc.reshape(B, -1), bi), (bpc.shape, bi.shape)
    CNT["deploy_forwards"] += 1; CNT["rows"] += B
    if DUMP:
        RAW.append(bi.detach().cpu().numpy().astype(np.int8))
    if MODE == "PASS":
        return out
    raw = bi.detach().cpu().numpy().astype(np.int8)
    if MODE in ("BIOG", "BIOG_NOGLOBAL"):   # same constraints and minimum edit count; ties broken toward the global slot
        proj = batch_global_first(raw); ed = (proj != raw).sum(1)
        if MODE == "BIOG_NOGLOBAL":         # (addendum GATE G4a, diagnostic only) the global codon removed from every distance
            proj = proj.astype(np.int64).copy(); proj[:, :3] = 0
    else:
        res = batch_project_to_valid(raw, gc_min_frac=0.40, gc_max_frac=0.60, max_run=3, progress=False)
        proj = res["projected_codes"].astype(np.int64); ed = res["edit_distances"]
    assert (ed >= 0).all(), "a code could not be projected"
    pc = proj.reshape(B, M, Lc); rc = raw.reshape(B, M, Lc)
    CNT["codons_changed"] += (pc[:, 1:] != rc[:, 1:]).any(-1).sum(0); CNT["rows_changed"] += int((ed > 0).sum()); CNT["edit_sum"] += int(ed.sum())
    t = torch.from_numpy(proj).to(device=bi.device, dtype=bi.dtype)
    out = dict(out); out["base_indices"] = t; out["base_indices_per_codebook"] = t.reshape(B, M, Lc).to(bpc.dtype)
    return out


MS.SigLIP2SemanticOTModel.forward = _forward
sys.argv = [SCORER] + REST
try:
    g = runpy.run_path(SCORER, run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
    g = {}
if "MS" in g:
    assert g["MS"] is MS, "the scorer imported a different model_siglip2 module object"
assert sys.modules["model_siglip2"] is MS
if DUMP and RAW:
    np.save(DUMP, np.concatenate(RAW))
n = max(CNT["rows"], 1)
print(f"[postbio] mode {MODE}: deployment forwards {CNT['deploy_forwards']}, rows {CNT['rows']}; rows changed {CNT['rows_changed'] / n:.4f}, "
      f"mean edit {CNT['edit_sum'] / n:.3f}; local-slot codons changed per slot "
      f"{' / '.join(f'{x / n:.4f}' for x in CNT['codons_changed'])}", flush=True)
if CNT["deploy_forwards"] == 0:
    print("[postbio] the wrapper never saw a deployment forward", flush=True); sys.exit(3)
