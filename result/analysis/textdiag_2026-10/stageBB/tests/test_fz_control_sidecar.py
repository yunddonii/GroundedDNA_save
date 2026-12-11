"""(2026-11-25, stage BB; supervision audit_WD_results_SR_identity_BB_control §4) The FZ old-cache control directory must be readable by
the scorers' real resolver dna_utils.runtime_state.resolve_inference_epoch. Synthetic files only (no torch model, no real checkpoint):
  (a) a byte copy of the source sidecar next to the control file fails (it names the source file's hash);
  (b) the control sidecar written by fz_oldcache_control.write_control_sidecar resolves to the source's epoch / epsilon / horizon;
  (c) tampering the control file afterwards fails again."""
import importlib.util, json, os, shutil, sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); WT = "/home/yschoi/gdna_textdiag"
spec = importlib.util.spec_from_file_location("fzc_under_test", os.path.join(HERE, "fz_oldcache_control.py"))
FZC = importlib.util.module_from_spec(spec); spec.loader.exec_module(FZC)
sys.path.insert(0, WT)
from dna_utils import runtime_state as RS  # noqa: E402

ARGS = ["epoch---------------60", "stop_after_epoch----9", "lr_schedule_horizon---60", "sinkhorn_schedule_horizon---10",
        "sinkhorn_epsilon_init---1.0", "sinkhorn_epsilon_final---0.1", "sinkhorn_temperature---0.05", "lr_scheduler---cosine"]


def _source(tmp_path):
    d = tmp_path / "src" / "e009"; d.mkdir(parents=True)
    ck = d / "model_state_dict.pth"; ck.write_bytes(b"source state with suffix tensors")
    (d / "args.txt").write_text("\n".join(ARGS) + "\n")
    RS.write_checkpoint_metadata(str(ck), checkpoint_epoch_zero_based=9, training_epoch_budget=60, stop_after_epoch=9, lr_schedule_horizon=60,
                                 sinkhorn_schedule_horizon=10, sinkhorn_epsilon_init=1.0, sinkhorn_epsilon_final=0.1, lr_scheduler="cosine",
                                 extra={"checkpoint_role": "epoch_checkpoint_slim"})
    return d, ck


def _control(tmp_path):
    d = tmp_path / "ctl"; d.mkdir()
    ck = d / "model_state_dict.pth"; ck.write_bytes(b"control state without suffix tensors")
    (d / "args.txt").write_text("\n".join(ARGS) + "\n")
    return d, ck


def test_copied_source_sidecar_is_refused(tmp_path):
    sd, sck = _source(tmp_path); cd, cck = _control(tmp_path)
    shutil.copy2(str(sck) + ".runtime.json", str(cck) + ".runtime.json")
    with pytest.raises(RS.InferenceEpochUnresolved, match="sha mismatch"):
        FZC.resolution(str(cck), str(cd / "args.txt"))


def test_written_control_sidecar_resolves_like_the_source_and_tamper_fails(tmp_path):
    sd, sck = _source(tmp_path); cd, cck = _control(tmp_path)
    src_json = json.load(open(str(sck) + ".runtime.json"))
    FZC.write_control_sidecar(src_json, str(cck), str(sck), RS.sha256_file(str(sck)))
    r_src = FZC.resolution(str(sck), str(sd / "args.txt")); r_ctl = FZC.resolution(str(cck), str(cd / "args.txt"))
    for k in ("epoch", "effective_sinkhorn_epsilon", "sinkhorn_schedule_horizon", "source"):
        assert r_src[k] == r_ctl[k], k
    assert r_ctl["epoch"] == 9 and r_ctl["checkpoint_sha256"] == RS.sha256_file(str(cck)) != r_src["checkpoint_sha256"]
    side = json.load(open(str(cck) + ".runtime.json"))
    assert side["extra"]["control_of"] == str(sck) and side["extra"]["control_of_sha256"] == RS.sha256_file(str(sck))
    cck.write_bytes(b"control state tampered after the sidecar")
    with pytest.raises(RS.InferenceEpochUnresolved, match="sha mismatch"):
        FZC.resolution(str(cck), str(cd / "args.txt"))
