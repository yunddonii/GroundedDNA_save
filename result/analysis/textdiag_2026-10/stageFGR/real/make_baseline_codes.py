"""(2026-12-01, user order 4: start the detail-condition evaluation) COCO baseline codes for FGR in the SR layout, projected by the
SAME global-first function as our final codes (user rule: same evaluation for every method). Source: the seed-42 E* validation code
files of the 9 baselines (stageLDC.ldc BASE / METHODS); native bits -> 15 bases (pair packing) -> gf_batch_project_to_valid.
Writes codes/<method>_s42_gf.npz (q_paths, g_paths, q_dna, g_dna, q_labels, g_labels) + .json sidecar. Refuses to overwrite."""
import hashlib, json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, os.path.join(TD, "stageRA")); sys.path.insert(0, os.path.join(TD, "stageLDC"))
from slot_aware_projection import gf_batch_project_to_valid, GLOBAL_FIRST_POLICY  # noqa: E402
from ldc import BASE, METHODS, pack  # noqa: E402
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "codes")
for m in METHODS:
    src = os.path.join(BASE["coco"], f"{m}_estar.npz"); z = np.load(src); o = os.path.join(OUT, f"{m}_s42_gf.npz")
    assert not os.path.exists(o), o
    rq, rg = gf_batch_project_to_valid(pack(z["q_bits"])), gf_batch_project_to_valid(pack(z["g_bits"]))
    assert rq["compliance_rate"] == 1.0 and rg["compliance_rate"] == 1.0
    np.savez(o, q_paths=z["q_paths"], g_paths=z["g_paths"], q_dna=rq["projected_codes"].astype(np.int8), g_dna=rg["projected_codes"].astype(np.int8),
             q_labels=z["q_labels"], g_labels=z["g_labels"])
    json.dump({"source": src, "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(), "projection": GLOBAL_FIRST_POLICY,
               "transform": "native bits -> 15 bases (pair packing) -> global-first projection", "seed": 42, "role": "E*"},
              open(o[:-4] + ".json", "x"), indent=1)
    print(m, "ok", flush=True)
