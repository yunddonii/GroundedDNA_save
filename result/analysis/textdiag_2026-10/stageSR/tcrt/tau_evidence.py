"""TCRT smoke evidence that the centered dynamic temperature is LIVE (supervision audit_TCSR_failure_TCRT_preparation 41f9502c, 3).
Reads one record of stageWD/fidelity_harness.py (the REAL trainer's first training forward + criterion call on the smoke checkpoint);
computes nothing on a model. Checks:
  T1 the trainer's own parsed args: cibhash_dynamic_tau True, cibhash_dynamic_tau_alpha 0.3, cibhash_dynamic_tau_space centered,
     cibhash_dynamic_tau_skip_global True, cibhash_ntxent_source visual_token;
  T2 the first training forward returned text_part_centered as a finite [B, 5, D] tensor (the loss reads exactly this key in the
     centered space; when it is None the loss silently falls back to the static temperature);
  T3 it is the raw caption feature minus ONE per-slot vector: centered - text_global_feat is the same row for every image of a slot
     (max deviation <= 1e-5) and not zero for the local slots;
  T4 the criterion's loss_cibhash_ntxent is present and finite.
Reported, not gated: per local slot, the temperature multiplier 1 + alpha * cos(caption_i, caption_j) over the batch pairs (p1 / p50 / p99)
in the centered space and in the raw space, and the harness seconds.
Usage: tau_evidence.py RECORD.pt OUT.json   (exit 0 all pass, 1 a check failed, 2 refused: OUT exists)"""
import ast
import json
import math
import os
import sys

import numpy as np
import torch


def spread(x, alpha):
    t = torch.nn.functional.normalize(x.float(), dim=-1)
    c = t @ t.T
    iu = torch.triu_indices(c.shape[0], c.shape[0], 1)
    v = c[iu[0], iu[1]].numpy()
    return [round(float(1 + alpha * q), 4) for q in np.percentile(v, [1, 50, 99])]


def evaluate(rec):
    ok, rep = {}, {}
    ta = rec.get("trainer_args") or {}
    ta = ta if isinstance(ta, dict) else vars(ta)

    def lit(x):                       # the harness stores repr() strings ("True", "'centered'", "0.3")
        try:
            return ast.literal_eval(x) if isinstance(x, str) else x
        except (ValueError, SyntaxError):
            return x
    ta = {k: lit(v) for k, v in ta.items()}
    want = {"cibhash_dynamic_tau": True, "cibhash_dynamic_tau_space": "centered", "cibhash_dynamic_tau_skip_global": True,
            "cibhash_ntxent_source": "visual_token"}
    for k, v in want.items():
        ok[f"T1 trainer args {k} = {v}"] = ta.get(k) == v
    alpha = ta.get("cibhash_dynamic_tau_alpha")
    ok["T1 trainer args cibhash_dynamic_tau_alpha = 0.3"] = isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and abs(float(alpha) - 0.3) < 1e-12
    fwd = rec.get("fwd") or []
    out = fwd[0]["out"] if fwd and isinstance(fwd[0], dict) else {}
    c, r = out.get("text_part_centered"), out.get("text_global_feat")
    good_c = torch.is_tensor(c) and c.dim() == 3 and c.shape[1] == 5 and bool(torch.isfinite(c).all())
    ok["T2 first training forward returned a finite [B, 5, D] text_part_centered"] = good_c
    if good_c and torch.is_tensor(r) and r.shape == c.shape:
        off = (c.float() - r.float())
        dev = float((off - off[:1]).abs().max())
        nz = [float(off[0, m].norm()) for m in range(1, 5)]
        ok["T3 centered = raw caption - one vector per slot (row deviation <= 1e-5)"] = dev <= 1e-5
        ok["T3 the per-slot offset is non-zero for the four local slots"] = all(v > 0 for v in nz)
        a = float(alpha) if isinstance(alpha, (int, float)) else 0.3
        rep["tau_multiplier_p1_p50_p99"] = {str(m): {"centered": spread(c[:, m], a), "raw": spread(r[:, m], a)} for m in range(1, 5)}
        rep["offset_row_max_deviation"] = dev
        rep["batch_rows"] = int(c.shape[0])
    else:
        ok["T3 raw caption feature present with the same shape"] = False
    loss = rec.get("loss") or {}
    v = loss.get("loss_cibhash_ntxent")
    ok["T4 loss_cibhash_ntxent present and finite"] = torch.is_tensor(v) and bool(torch.isfinite(v).all()) or \
        (isinstance(v, float) and math.isfinite(v))
    rep["harness_seconds"] = rec.get("seconds")
    return ok, rep


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    if os.path.exists(argv[2]):
        print(f"{argv[2]} exists; refusing")
        return 2
    rec = torch.load(argv[1], map_location="cpu", weights_only=False)
    ok, rep = evaluate(rec)
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    print(json.dumps(rep, indent=1))
    good = bool(ok) and all(ok.values())
    json.dump({"record": os.path.abspath(argv[1]), "checks": ok, "report": rep, "pass": good}, open(argv[2], "w"), indent=1)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
