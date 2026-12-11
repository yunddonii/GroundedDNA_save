"""(2026-12-03, NOT package) Bind one finished refit as an official-stage endpoint (follows stageCPDT/cpdt_verify.expect: the operating
point a checkpoint must resolve to is fixed and hashed before any official step). CPU; reads no official list.

  not_bind_endpoint.py --method M --dataset DS --seed S --refit-dir DIR --stage1-record AUDIT_OR_REUSE.json --refit-trace TRACE.json
                       --smoke -|N --out ENDPOINT.json
Refuses (exit 2, nothing written) unless ALL hold:
  B1 stage-1 record: method / dataset / seed agree; real cells: selection_kind estar_sealed_verify_selection(_reused), is_estar true,
     no smoke horizon; smoke (--smoke N): selection_kind smoke_short_grid_not_estar, is_estar false, smoke_horizon N.
     E* = record["audit"]["best_epoch_zero_based"].
  B2 refit config.json passes the sealed driver's _verify_common_config(stage "refit": epochs = eval_period = E*+1, val ratio 0,
     --save_train_extract --save_soft_probs, the same cache / dataset root / out / predictor / seed / profile) and carries
     stop_before_test true.
  B3 refit dir: exactly epoch_{E*}.pth and no other checkpoint; no selection.json / val_split.json / eval_val_epoch_*.json; no
     evaluation_native_dna.json and no extract_*.npz (the run stopped before any test / database construction); log.csv rows are
     epochs 0..E* in order with finite losses.
  B4 checkpoint: payload epoch = E*; payload config equals config.json on every key it stores; model strict-loads into the frozen
     trainer's own builder (_build_model(loading=True)).
  B5 refit trace (not_run_traced.py): script = the gdna_native_off_dev trainer, exit 0, official_opens = data_opens = [], and its
     argv equals not_argv.refit_argv(M, DS, S, E*, DIR) minus the interpreter.
Record: run tag, method, dataset, seed, epoch = E*, refit epochs, checkpoint path / sha256 / bytes, config.json path / sha / content
(the effective args), log.csv sha, the stage-1 record path / sha / kind, source identity (trainer, driver, edit record, copy manifest
sha), labels. The endpoint record is what the official stage manifest binds.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

NOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NOT)
import not_argv  # noqa: E402

OFF = "/home/yschoi/gdna_native_off_dev"
TRAINER = OFF + "/scripts/train_native_dna_baseline.py"


class BindError(Exception):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bind(a):
    rec = json.load(open(a.stage1_record))
    smoke = None if a.smoke == "-" else int(a.smoke)
    if (rec.get("method"), rec.get("dataset"), int(rec.get("seed", -1))) != (a.method, a.dataset, a.seed):
        raise BindError("B1 stage-1 record method / dataset / seed differ")
    if smoke is None:
        if rec.get("selection_kind") not in ("estar_sealed_verify_selection", "estar_sealed_verify_selection_reused") \
                or rec.get("is_estar") is not True or rec.get("smoke_horizon") is not None:
            raise BindError("B1 stage-1 record is not a sealed E* record")
    elif not (rec.get("selection_kind") == "smoke_short_grid_not_estar" and rec.get("is_estar") is False
              and rec.get("smoke_horizon") == smoke):
        raise BindError("B1 smoke run needs a smoke stage-1 record of the same horizon")
    E = int(rec["audit"]["best_epoch_zero_based"])
    rdir = Path(a.refit_dir).resolve()
    drv = not_argv.load_driver(OFF, "not_bind_driver_off")
    cfg = json.load(open(rdir / "config.json"))
    try:
        drv._verify_common_config(cfg, stage="refit", method=a.method, dataset=a.dataset, setting="setting1", seed=a.seed,
                                  cache_dir=Path(not_argv.CACHE[a.dataset]).resolve(), dataset_root=Path(not_argv.DS_ROOT).resolve(),
                                  output=rdir, epochs=E + 1, eval_period=E + 1, val_ratio=0.0,
                                  predictor=Path(not_argv.PRED).resolve() if a.method == "bee2021" else None,
                                  save_train_extract=True, save_soft_probs=True, protocol=15)
    except ValueError as e:
        raise BindError(f"B2 {e}")
    if cfg.get("stop_before_test") is not True:
        raise BindError("B2 refit config lacks stop_before_test true")
    names = sorted(os.listdir(rdir))
    ckpts = [n for n in names if n.startswith("epoch_") and n.endswith(".pth")]
    if ckpts != [f"epoch_{E:03d}.pth"]:
        raise BindError(f"B3 checkpoints {ckpts} != [epoch_{E:03d}.pth]")
    forbidden = [n for n in names if n in ("selection.json", "val_split.json", "evaluation_native_dna.json")
                 or n.startswith("eval_val_epoch_") or n.startswith("extract_")]
    if forbidden:
        raise BindError(f"B3 refit dir holds {forbidden}")
    rows = list(csv.DictReader(open(rdir / "log.csv")))
    if [int(r["epoch"]) for r in rows] != list(range(E + 1)):
        raise BindError("B3 log.csv epochs are not 0..E*")
    for r in rows:
        for k, v in r.items():
            if k != "epoch" and not math.isfinite(float(v)):
                raise BindError(f"B3 non-finite {k} in log.csv")
    import torch
    ck = rdir / f"epoch_{E:03d}.pth"
    blob = open(ck, "rb").read(); ck_sha = hashlib.sha256(blob).hexdigest()
    payload = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    if int(payload.get("epoch", -1)) != E:
        raise BindError("B4 checkpoint epoch differs from E*")
    pc = json.loads(json.dumps(payload["config"]))
    diff = sorted(k for k in pc if cfg.get(k, "<absent>") != pc[k])
    if diff:
        raise BindError(f"B4 checkpoint config differs from config.json on {diff}")
    import importlib.util
    spec = importlib.util.spec_from_file_location("not_bind_trainer_off", TRAINER)
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    try:
        model = tr._build_model(Namespace(**pc), int(cfg["input_dim"]), loading=True)
        model.load_state_dict(payload["model"], strict=True)
    except (RuntimeError, KeyError, TypeError, ValueError) as e:
        raise BindError(f"B4 checkpoint does not strict-load into the frozen trainer's model: {e}")
    trace = json.load(open(a.refit_trace))
    want = [str(x) for x in not_argv.refit_argv(a.method, a.dataset, a.seed, E, str(rdir))]
    if trace.get("script") != os.path.realpath(TRAINER) or trace.get("exit") not in (0, "0"):
        raise BindError("B5 refit trace script / exit")
    if trace.get("official_opens") != [] or trace.get("data_opens") != []:
        raise BindError(f"B5 refit opened official lists or /data: {trace.get('official_opens')} {trace.get('data_opens')}")
    if [str(x) for x in trace.get("argv", [])] != want[1:]:
        raise BindError("B5 refit argv differs from not_argv.refit_argv")
    labels = {"bee2018": "DNA24-15 (bee2018, paper-based reimplementation on cached CLIP features, 15 nt)",
              "bee2021": "PRIMO-15 (bee2021, frozen 80-nt predictor length-transfer adaptation, 15 nt)"}
    return {
        "tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)), "created": time.strftime("%F %T %Z"),
        "run_tag": f"{a.method}_{a.dataset.lower()}_s{a.seed}", "method": a.method, "dataset": a.dataset, "seed": a.seed,
        "label": labels[a.method], "is_smoke": smoke is not None, "smoke_horizon": smoke,
        "epoch": E, "refit_epochs": E + 1,
        "checkpoint": {"path": str(ck), "sha256": ck_sha, "bytes": len(blob)},
        "config_json": {"path": str(rdir / "config.json"), "sha256": sha(rdir / "config.json")},
        "effective_args": cfg,
        "log_csv": {"path": str(rdir / "log.csv"), "sha256": sha(rdir / "log.csv"), "rows": len(rows)},
        "stage1_record": {"path": os.path.realpath(a.stage1_record), "sha256": sha(a.stage1_record), "kind": rec["selection_kind"],
                          "selected_stage1_checkpoint_sha256": rec["audit"]["selected_stage1_checkpoint"]["sha256"],
                          "best_val_raw_mAP_at_R": rec["audit"]["best_val_raw_mAP_at_R"]},
        "refit_trace": {"path": os.path.realpath(a.refit_trace), "sha256": sha(a.refit_trace)},
        "source_identity": {"trainer": TRAINER, "trainer_sha256": sha(TRAINER),
                            "driver_sha256": sha(OFF + "/scripts/run_native_dna_p0.py"),
                            "edit_record_sha256": sha(OFF + "/EDIT_RECORD.json"), "copy_manifest_sha256": sha(OFF + "/COPY_MANIFEST.json"),
                            "stage1_trainer": "/home/yschoi/gdna_native_dev/scripts/train_native_dna_baseline.py",
                            "stage1_trainer_sha256": sha("/home/yschoi/gdna_native_dev/scripts/train_native_dna_baseline.py")},
        "blockers": (["primo_frozen_predictor_length_transfer"] if a.method == "bee2021" else []) + (["smoke_not_a_result"] if smoke else []),
        "official_codes": "not produced here; the refit stopped before any test / database construction (stageNOT/official)",
    }


def main():
    ap = argparse.ArgumentParser()
    for k in ("--method", "--dataset", "--refit-dir", "--stage1-record", "--refit-trace", "--smoke", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        print(f"refusing: {a.out} exists", file=sys.stderr); return 2
    try:
        out = bind(a)
    except (BindError, KeyError, FileNotFoundError) as e:
        print(f"[not-bind] REFUSED: {type(e).__name__}: {e}", file=sys.stderr); return 2
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("run_tag", "epoch", "is_smoke")} | {"checkpoint_sha256": out["checkpoint"]["sha256"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
