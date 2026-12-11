"""(2026-12-03, RO score package verification) Arm wiring check, LOAD ONLY: for every arm entry of the manifest (12 arms x P, L = 24
checkpoints) build the model from the entry's args.txt exactly as sr_codes.py does (slot_role_probe.parse_args_txt, CPU, lambda_mec 0),
load the checkpoint with the extractor's rule (strict=False; the only missing keys may be backbone.*; no unexpected key; the model's own
readout-mismatch guard raises on a wrong readout) and assert:
  RO   : model.free_router.readout == per_slot_lowrank, rank 192; the checkpoint holds free_router.w_c [4, 192, 768] and
         free_router.w_o [4, 768, 192] and no free_router.w_v; the TSOT flag is off
  TSOT : model.free_router.readout == shared; free_router.w_v [768, 768] present, no w_c / w_o; model.routing_sparse_ot_teacher_only
         True and routing_sparse_ot_gamma_per_eps 400
  both : the checkpoint's tensor names / shapes equal the own base checkpoint's (same epoch), except RO: - w_v + w_c, w_o
NO forward pass, no data, no codes, no metric. Usage: ro_wiring_check.py MANIFEST OUT.json   (refuses to overwrite)"""
import json
import os
import sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT)
sys.path.insert(0, os.path.join(WT, "scripts"))
import torch  # noqa: E402
import model_siglip2 as MS  # noqa: E402
from slot_role_probe import parse_args_txt  # noqa: E402

assert MS.__file__.startswith(WT + "/"), MS.__file__


def shapes(sd):
    return {k: tuple(v.shape) for k, v in sd.items()}


def main():
    man, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    M = json.load(open(man))
    E = {e["name"]: e for e in M["entries"]}
    rec = {"manifest": man, "entries": {}, "pass": True, "note": "load only; no forward pass"}
    for e in M["entries"]:
        if e["arm_type"] == "BASE":
            continue
        b = E[e["reference"]["own_base"]]
        r = {"checkpoint": e["checkpoint"], "own_base_checkpoint": b["checkpoint"]}
        try:
            args = parse_args_txt(e["args"])
            args.device = "cpu"
            args.lambda_mec = 0.0
            torch.manual_seed(0)
            model = MS.SigLIP2SemanticOTModel(args)
            sd = torch.load(e["checkpoint"], map_location="cpu", weights_only=False)
            res = model.load_state_dict(sd, strict=False)
            r["missing_non_backbone"] = [k for k in res.missing_keys if "backbone." not in k]
            r["unexpected"] = list(res.unexpected_keys)
            fr = model.free_router
            r["readout"] = fr.readout
            r["rank"] = getattr(fr, "rank", None)
            r["tsot_teacher_only"] = bool(getattr(model, "routing_sparse_ot_teacher_only", False))
            r["gamma_per_eps"] = getattr(model, "routing_sparse_ot_gamma_per_eps", None)
            frk = {k: tuple(v.shape) for k, v in sd.items() if k.startswith("free_router.")}
            r["free_router_tensors"] = {k: list(v) for k, v in sorted(frk.items())}
            bsd = torch.load(b["checkpoint"], map_location="cpu", weights_only=False)
            sa, sb = shapes(sd), shapes(bsd)
            r["keys_added_vs_base"] = sorted(set(sa) - set(sb))
            r["keys_removed_vs_base"] = sorted(set(sb) - set(sa))
            r["shape_changes_vs_base"] = sorted(k for k in set(sa) & set(sb) if sa[k] != sb[k])
            if e["arm_type"] == "RO":
                exp_ok = (fr.readout == "per_slot_lowrank" and r["rank"] == 192 and not r["tsot_teacher_only"]
                          and frk.get("free_router.w_c") == (4, 192, 768) and frk.get("free_router.w_o") == (4, 768, 192)
                          and "free_router.w_v" not in frk
                          and r["keys_added_vs_base"] == ["free_router.w_c", "free_router.w_o"]
                          and r["keys_removed_vs_base"] == ["free_router.w_v"])
            else:
                exp_ok = (fr.readout == "shared" and r["tsot_teacher_only"] and float(r["gamma_per_eps"]) == 400.0
                          and frk.get("free_router.w_v") == (768, 768) and "free_router.w_c" not in frk and "free_router.w_o" not in frk
                          and not r["keys_added_vs_base"] and not r["keys_removed_vs_base"])
            r["ok"] = bool(exp_ok and not r["missing_non_backbone"] and not r["unexpected"] and not r["shape_changes_vs_base"])
            del model, sd, bsd
        except Exception as ex:  # noqa: BLE001 -- recorded as a failure
            r["ok"] = False
            r["error"] = f"{type(ex).__name__}: {ex}"
        rec["entries"][e["name"]] = r
        rec["pass"] &= r["ok"]
        print(f"{e['name']}: ok={r['ok']} readout={r.get('readout')} tsot={r.get('tsot_teacher_only')} "
              f"added={r.get('keys_added_vs_base')} removed={r.get('keys_removed_vs_base')} {r.get('error', '')}", flush=True)
    rec["n_checked"] = len(rec["entries"])
    with open(out, "x") as f:
        json.dump(rec, f, indent=1, default=str)
    print(f"PASS={rec['pass']} checked={rec['n_checked']}")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
