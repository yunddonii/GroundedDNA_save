"""tau_evidence.py on synthetic harness records (repr-string trainer args, as fidelity_harness stores them)."""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import tau_evidence as T  # noqa: E402


def record(space="'centered'", alpha="0.3", dyn="True", skip="True", src="'visual_token'", centered=True, offset_const=True,
           loss=1.0, shape=(8, 5, 16)):
    torch.manual_seed(0)
    raw = torch.randn(*shape)
    mu = torch.randn(shape[1], shape[2])
    c = raw - mu.unsqueeze(0)
    if not offset_const:
        c[3, 2] += 0.1
    out = {"text_global_feat": raw}
    if centered:
        out["text_part_centered"] = c
    return {"trainer_args": {"cibhash_dynamic_tau": dyn, "cibhash_dynamic_tau_alpha": alpha, "cibhash_dynamic_tau_space": space,
                             "cibhash_dynamic_tau_skip_global": skip, "cibhash_ntxent_source": src},
            "fwd": [{"out": out}], "loss": {"loss_cibhash_ntxent": torch.tensor(loss)}, "seconds": 9.0}


def test_pass_and_report():
    ok, rep = T.evaluate(record())
    assert all(ok.values()), ok
    assert set(rep["tau_multiplier_p1_p50_p99"]) == {"1", "2", "3", "4"}


@pytest.mark.parametrize("kw", [dict(space="'raw'"), dict(space="'transformed'"), dict(alpha="0.0"), dict(alpha="True"),
                                dict(dyn="False"), dict(skip="False"), dict(src="'continuous_code'"), dict(centered=False),
                                dict(offset_const=False), dict(loss=float("nan")), dict(shape=(8, 4, 16))])
def test_fail(kw):
    ok, _ = T.evaluate(record(**kw))
    assert not all(ok.values()), kw


def test_zero_offset_fails():
    r = record()
    r["fwd"][0]["out"]["text_part_centered"] = r["fwd"][0]["out"]["text_global_feat"].clone()
    ok, _ = T.evaluate(r)
    assert not all(ok.values())


def test_cli_refuses_existing_out(tmp_path):
    rp, op = tmp_path / "r.pt", tmp_path / "o.json"
    torch.save(record(), rp)
    assert T.main(["x", str(rp), str(op)]) == 0
    assert T.main(["x", str(rp), str(op)]) == 2
    torch.save(record(space="'raw'"), tmp_path / "r2.pt")
    assert T.main(["x", str(tmp_path / "r2.pt"), str(tmp_path / "o2.json")]) == 1
