"""Synthetic tests for d3_shift.py (no real checkpoint, cache or snapshot is read)."""
import hashlib
import json
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import d3_shift as D  # noqa: E402

H = 8  # tiny hidden size


def block_sd(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    sd = {}
    for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
        sd[f"self_attn.{p}.weight"], sd[f"self_attn.{p}.bias"] = r(H, H), r(H)
    sd["layer_norm1.weight"], sd["layer_norm1.bias"] = torch.ones(H) + 0.1 * r(H), 0.1 * r(H)
    sd["mlp.fc1.weight"], sd["mlp.fc1.bias"] = r(4 * H, H), r(4 * H)
    sd["mlp.fc2.weight"], sd["mlp.fc2.bias"] = r(H, 4 * H), r(H)
    sd["layer_norm2.weight"], sd["layer_norm2.bias"] = torch.ones(H) + 0.1 * r(H), 0.1 * r(H)
    return sd


REF = {"vision": {10: block_sd(1), 11: block_sd(2)}, "text": {10: block_sd(3), 11: block_sd(4)}}
IDENT = {"identity_sha256": "a" * 64, "revision": "57c216476eef", "weight_sha256": "b" * 64, "snapshot_dir": "/fake/snap",
         "weight_file": "pytorch_model.bin"}


def fake_ref(ident_by_cache=None, ref=REF):
    def idf(cache_dir):
        return dict((ident_by_cache or {}).get(cache_dir, IDENT))
    return D.Reference(identity_fn=idf, text_identity_fn=idf,
                       vision_loader=lambda ident, blocks: {b: dict(ref["vision"][b]) for b in blocks},
                       text_loader=lambda ident, blocks: {b: dict(ref["text"][b]) for b in blocks})


def suffix_sd(part, ref=REF, scale=0.0, extra=None):
    sd = {}
    for i, b in enumerate(D.BLOCKS):
        for k, v in ref[part][b].items():
            sd[f"{D.PREFIX[part]}{i}.{k}"] = (v.double() * (1 + scale)).float() if scale else v.clone()
    sd.update(extra or {})
    return sd


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


ARGS = {"FZ": {"clip_vision_suffix": "True", "train_clip_vision_blocks": ""},
        "VB2": {"clip_vision_suffix": "True", "train_clip_vision_blocks": "10,11"},
        "VTB2": {"clip_vision_suffix": "True", "train_clip_vision_blocks": "10,11", "clip_text_suffix": "True",
                 "train_clip_text_blocks": "10,11"}}


def make_row(tmp, arm, ds, epoch, sd, role="endpoint", args_extra=None, cache="/fake/cache"):
    d = tmp / f"{arm}_{ds}_e{epoch:03d}"
    d.mkdir()
    ck = d / "model_state_dict.pth"
    torch.save({"codebook.x": torch.zeros(3), **sd}, ck)
    rt = d / "model_state_dict.pth.runtime.json"
    rt.write_text(json.dumps({"checkpoint_epoch_zero_based": epoch, "checkpoint_path": str(ck), "checkpoint_sha256": sha(ck)}))
    a = {"siglip2_feature_cache_dir": cache, "clip_suffix_lr": "1e-05", "weight_decay": "0.06", "batch_size": "64",
         "stop_after_epoch": str(epoch), **ARGS[arm], **(args_extra or {})}
    ap = d / "args.txt"
    ap.write_text("".join(f"{k}{'-' * (40 - len(k))}{v}\n" for k, v in a.items()))
    return {"arm": arm, "dataset": ds, "epoch": epoch, "role": role, "run_dir": str(d), "ckpt_path": str(ck),
            "ckpt_sha256_record": sha(ck), "args_path": str(ap), "args_sha256": sha(ap), "runtime_path": str(rt),
            "runtime_sha256": sha(rt), "cache_dir": cache}


def write_manifest(tmp, rows):
    p = tmp / "m.json"
    p.write_text(json.dumps({"schema": "d3_manifest/1", "rows": rows}))
    return str(p), sha(p)


def standard_rows(tmp):
    return [make_row(tmp, "FZ", "flickr25k", 9, suffix_sd("vision")),
            make_row(tmp, "VB2", "flickr25k", 9, suffix_sd("vision", scale=0.02)),
            make_row(tmp, "VTB2", "flickr25k", 9, {**suffix_sd("vision", scale=0.03), **suffix_sd("text", scale=-0.01)})]


# ------------------------------------------------------------------------------------------------ arithmetic
def test_arithmetic_controls_pass():
    assert all(D.arithmetic_controls().values())


def test_tensor_stats_known_values():
    t0 = torch.tensor([3.0, 4.0])
    s = D.tensor_stats(t0 * 1.1, t0)
    assert math.isclose(s["rel"], 0.1, rel_tol=1e-6) and math.isclose(s["radial"], 0.1, rel_tol=1e-6) and s["orth_rel"] < 1e-6
    s = D.tensor_stats(t0 + 0.05 * torch.tensor([4.0, -3.0]), t0)
    assert abs(s["radial"]) < 1e-7 and math.isclose(s["orth_rel"], 0.05, rel_tol=1e-6)
    s = D.tensor_stats(t0 * 0.9, t0)
    assert s["radial"] < 0 and s["shrink_sign_frac"] == 1.0 and s["n_changed"] == 2


def test_zero_reference_is_na():
    s = D.tensor_stats(torch.ones(3), torch.zeros(3))
    assert s["rel"] is None and s["radial"] is None and s["orth_rel"] is None and s["delta_norm"] > 0


@pytest.mark.parametrize("t,t0", [(torch.ones(3), torch.ones(4)), (torch.ones(3, dtype=torch.float64), torch.ones(3)),
                                  (torch.tensor([1.0, float("nan"), 1.0]), torch.ones(3)),
                                  (torch.ones(3), torch.tensor([1.0, float("inf"), 1.0]))])
def test_shape_dtype_finite_refused(t, t0):
    with pytest.raises(D.D3Error):
        D.tensor_stats(t, t0)


def test_fp16_reference_allowed():
    s = D.tensor_stats(torch.ones(3), torch.ones(3, dtype=torch.float16))
    assert s["delta_norm"] == 0.0


def test_aggregate_pools_sums():
    a = D.tensor_stats(torch.tensor([1.1, 0.0]), torch.tensor([1.0, 0.0]))
    b = D.tensor_stats(torch.tensor([0.0, 2.0]), torch.tensor([0.0, 2.0]))
    g = D.aggregate([a, b])
    assert math.isclose(g["rel"], 0.1 / math.sqrt(5), rel_tol=1e-6) and g["n_tensors"] == 2


# ------------------------------------------------------------------------------------------------ mapping
def test_mapping_one_to_one():
    m = D.map_keys(suffix_sd("vision"), "vision", REF["vision"], "VB2")
    assert len(m) == 32 and len(set(m.values())) == 32 and m["clip_vision_suffix.1.mlp.fc1.weight"] == (11, "mlp.fc1.weight")


def test_mapping_missing_key_refused():
    sd = suffix_sd("vision")
    sd.pop("clip_vision_suffix.0.self_attn.q_proj.bias")
    with pytest.raises(D.D3Error, match="missing"):
        D.map_keys(sd, "vision", REF["vision"], "VB2")


def test_mapping_extra_key_refused():
    sd = suffix_sd("vision", extra={"clip_vision_suffix.2.mlp.fc1.weight": torch.ones(2)})
    with pytest.raises(D.D3Error, match="extra"):
        D.map_keys(sd, "vision", REF["vision"], "VB2")


def test_stray_text_suffix_refused_for_vb2():
    sd = {**suffix_sd("vision"), "clip_text_suffix.0.mlp.fc1.weight": torch.ones(2)}
    with pytest.raises(D.D3Error, match="unexpected text"):
        D.map_keys(sd, "vision", REF["vision"], "VB2")


def test_unknown_family_refused():
    with pytest.raises(D.D3Error):
        D.family_of("embeddings.position_embedding.weight")


def test_family_assignment():
    assert D.family_of("self_attn.v_proj.bias") == "attn_qkv" and D.family_of("self_attn.out_proj.weight") == "attn_out"
    assert D.family_of("layer_norm2.bias") == "ln2" and D.family_of("mlp.fc2.weight") == "mlp_fc2"


# ------------------------------------------------------------------------------------------------ args / bytes
def test_arm_args_checked():
    assert D.check_arm_args("FZ", {"clip_vision_suffix": "True", "train_clip_vision_blocks": ""})["clip_text_suffix"] is False
    with pytest.raises(D.D3Error):
        D.check_arm_args("FZ", {"clip_vision_suffix": "True", "train_clip_vision_blocks": "10,11"})
    with pytest.raises(D.D3Error):
        D.check_arm_args("VTB2", {"clip_vision_suffix": "True", "train_clip_vision_blocks": "10,11"})
    with pytest.raises(D.D3Error):
        D.check_arm_args("VB2", {"clip_vision_suffix": "yes", "train_clip_vision_blocks": "10,11"})


def test_parse_args_txt_empty_value():
    a = D.parse_args_txt("train_clip_vision_blocks------------\nclip_suffix_lr-------1e-05\n")
    assert a["train_clip_vision_blocks"] == "" and a["clip_suffix_lr"] == "1e-05"


def test_read_checked(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert D.read_checked(str(p), sha(p), "f") == b"abc"
    with pytest.raises(D.D3Error):
        D.read_checked(str(p), "0" * 64, "f")
    with pytest.raises(D.D3Error):
        D.read_checked(str(p), "short", "f")


def test_forbidden_path_refused(tmp_path):
    d = tmp_path / "refit"
    d.mkdir()
    p = d / "f"
    p.write_bytes(b"x")
    with pytest.raises(D.D3Error, match="forbidden"):
        D.read_checked(str(p), sha(p), "f")


# ------------------------------------------------------------------------------------------------ end to end
def test_end_to_end(tmp_path):
    rows = standard_rows(tmp_path)
    m, s = write_manifest(tmp_path, rows)
    out = tmp_path / "out"
    res = D.run(m, s, str(out), threads=1, ref=fake_ref())
    by = {r["arm"]: r for r in res["rows"]}
    agg = lambda r, part: next(a for a in r["parts"][part]["aggregates"] if a["block"] == "all" and a["family"] == "all")  # noqa: E731
    assert agg(by["FZ"], "vision")["delta_norm"] == 0.0
    assert math.isclose(agg(by["VB2"], "vision")["rel"], 0.02, rel_tol=1e-4)
    assert math.isclose(agg(by["VTB2"], "vision")["radial"], 0.03, rel_tol=1e-4)
    assert math.isclose(agg(by["VTB2"], "text")["radial"], -0.01, rel_tol=1e-4)
    assert "text" not in by["VB2"]["parts"] and res["controls"]["block_swap"]["rel_block0_vs_ref11"] > 0
    assert res["excluded_tensors"] == [] and len(by["VB2"]["parts"]["vision"]["per_tensor"]) == 32
    assert (out / "D3_shift.json").exists() and (out / "D3_TABLE.md").exists()
    json.loads((out / "D3_shift.json").read_text())   # strict JSON (allow_nan False)
    with pytest.raises(D.D3Error, match="exists"):
        D.run(m, s, str(out), threads=1, ref=fake_ref())


def test_fz_negative_control_fails_on_moved_frozen_copy(tmp_path):
    rows = [make_row(tmp_path, "FZ", "flickr25k", 9, suffix_sd("vision", scale=1e-6))]
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="FZ negative control"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())
    assert not (tmp_path / "out").exists()


def test_block_swap_control_fails_when_blocks_identical(tmp_path):
    same = {"vision": {10: REF["vision"][10], 11: REF["vision"][10]}, "text": REF["text"]}
    rows = [make_row(tmp_path, "FZ", "flickr25k", 9, suffix_sd("vision", ref=same))]
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="block-swap"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref(ref=same))


def test_identity_mismatch_refused(tmp_path):
    rows = [make_row(tmp_path, "FZ", "flickr25k", 9, suffix_sd("vision"), cache="/c1"),
            make_row(tmp_path, "VB2", "nuswide", 9, suffix_sd("vision", scale=0.01), cache="/c2")]
    m, s = write_manifest(tmp_path, rows)
    other = dict(IDENT, identity_sha256="c" * 64)
    with pytest.raises(D.D3Error, match="another pretrained identity"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref({"/c2": other}))


def test_checkpoint_changed_after_manifest_refused(tmp_path):
    rows = standard_rows(tmp_path)
    torch.save({"x": torch.ones(1)}, rows[1]["ckpt_path"])
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="sha256"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_runtime_record_mismatch_refused(tmp_path):
    rows = standard_rows(tmp_path)
    rows[1]["ckpt_sha256_record"] = rows[2]["ckpt_sha256_record"]
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_runtime_epoch_mismatch_refused(tmp_path):
    rows = standard_rows(tmp_path)
    rt = json.loads(open(rows[1]["runtime_path"]).read())
    rt["checkpoint_epoch_zero_based"] = 4
    open(rows[1]["runtime_path"], "w").write(json.dumps(rt))
    rows[1]["runtime_sha256"] = sha(rows[1]["runtime_path"])
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="epoch"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_args_cache_dir_mismatch_refused(tmp_path):
    rows = standard_rows(tmp_path)
    rows[1]["cache_dir"] = "/other/cache"
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="cache dir"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_arm_args_mismatch_refused_end_to_end(tmp_path):
    rows = [make_row(tmp_path, "FZ", "flickr25k", 9, suffix_sd("vision"), args_extra={"train_clip_vision_blocks": "10,11"})]
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="flags differ"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_nonfinite_checkpoint_refused_end_to_end(tmp_path):
    sd = suffix_sd("vision", scale=0.01)
    sd["clip_vision_suffix.1.mlp.fc2.bias"][0] = float("nan")
    rows = [make_row(tmp_path, "FZ", "flickr25k", 9, suffix_sd("vision")), make_row(tmp_path, "VB2", "flickr25k", 9, sd)]
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="non-finite"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_manifest_first_row_must_be_fz(tmp_path):
    rows = standard_rows(tmp_path)
    rows = [rows[1], rows[0], rows[2]]          # FZ present but not first
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="first manifest row"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_manifest_duplicate_rows_refused(tmp_path):
    rows = standard_rows(tmp_path)
    m, s = write_manifest(tmp_path, rows + [rows[1]])
    with pytest.raises(D.D3Error, match="duplicate"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_manifest_sha_required(tmp_path):
    m, s = write_manifest(tmp_path, standard_rows(tmp_path))
    with pytest.raises(D.D3Error):
        D.run(m, "0" * 64, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_cli_refusal_rc1(tmp_path, capsys):
    rc = D.main(["run", "--manifest", str(tmp_path / "missing.json"), "--manifest_sha256", "0" * 64, "--out", str(tmp_path / "o")])
    assert rc == 1 and "refused" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ added for the mutation battery
def _rewrite_runtime(row, **kv):
    rt = json.loads(open(row["runtime_path"]).read())
    rt.update(kv)
    open(row["runtime_path"], "w").write(json.dumps(rt))
    row["runtime_sha256"] = sha(row["runtime_path"])


def test_runtime_sidecar_sha_alone_differs_refused(tmp_path):
    rows = standard_rows(tmp_path)
    _rewrite_runtime(rows[1], checkpoint_sha256="d" * 64)       # manifest record still equals the checkpoint bytes
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="runtime sidecar record"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_runtime_sidecar_path_differs_refused(tmp_path):
    rows = standard_rows(tmp_path)
    _rewrite_runtime(rows[1], checkpoint_path="/elsewhere/model_state_dict.pth")
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="another checkpoint path"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_manifest_missing_field_refused(tmp_path):
    rows = standard_rows(tmp_path)
    del rows[1]["cache_dir"]
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="lacks"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_manifest_invalid_role_refused(tmp_path):
    rows = standard_rows(tmp_path)
    rows[1]["role"] = "best"
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="role"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_non_dict_checkpoint_refused(tmp_path):
    rows = standard_rows(tmp_path)
    torch.save([torch.ones(1)], rows[1]["ckpt_path"])
    rows[1]["ckpt_sha256_record"] = sha(rows[1]["ckpt_path"])
    _rewrite_runtime(rows[1], checkpoint_sha256=rows[1]["ckpt_sha256_record"])
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="not a state dict"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())


def test_arithmetic_controls_detect_broken_stats(monkeypatch):
    real = D.tensor_stats

    def broken(t, t0, name="tensor"):
        s = real(t, t0, name)
        if s["rel"] is not None:
            s["rel"] = s["rel"] * 2
        return s
    monkeypatch.setattr(D, "tensor_stats", broken)
    with pytest.raises(D.D3Error, match="arithmetic control"):
        D.arithmetic_controls()


def test_unloadable_checkpoint_refused(tmp_path):
    rows = standard_rows(tmp_path)
    open(rows[1]["ckpt_path"], "wb").write(b"not a pickle")
    rows[1]["ckpt_sha256_record"] = sha(rows[1]["ckpt_path"])
    _rewrite_runtime(rows[1], checkpoint_sha256=rows[1]["ckpt_sha256_record"])
    m, s = write_manifest(tmp_path, rows)
    with pytest.raises(D.D3Error, match="could not be loaded"):
        D.run(m, s, str(tmp_path / "out"), threads=1, ref=fake_ref())
