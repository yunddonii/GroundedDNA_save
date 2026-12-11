"""(2026-11-25, stage BB D-b) The verdict through the WHOLE builder path: main() --full / --pc_rows on a fake source cache whose text_part
was computed by a tiny random CLIP from a deterministic fake tokenizer (CPU; no real weights, no real data). The positive case must pass
and write the stored arrays exactly (first 16 positions of hidden_states[10], mask, eos, ids, row-major (row, slot)); one changed
text_part value, a slot swap or a T0 token failure must fail with FAILED_REPORT, .partial / nothing kept and no meta.json."""
import json, os, sys, types, zlib

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tp_fixtures as FX  # noqa: E402

B = FX.builder()


class FakeTok:
    """Deterministic CLIP-like tokenizer: BOS, one id per word, EOS; pads with EOS to max_length when padding='max_length'."""
    bos_token_id, eos_token_id, pad_token_id = 49406, 49407, 49407

    def __init__(self, extra_words=0):
        self.extra = extra_words

    def _ids(self, t):
        return [49406] + [1000 + zlib.crc32(w.encode()) % 39000 for w in (t.split() + ["pad"] * self.extra)] + [49407]

    def __call__(self, texts, padding=False, truncation=False, max_length=None, return_attention_mask=False):
        ids, att = [], []
        for t in texts:
            x = self._ids(t)
            if truncation and max_length and len(x) > max_length:
                x = x[:max_length - 1] + [49407]
            m = [1] * len(x)
            if padding == "max_length":
                x = x + [49407] * (max_length - len(x)); m = m + [0] * (max_length - len(m))
            ids.append(x); att.append(m)
        return {"input_ids": ids, "attention_mask": att}


def _setup(tmp_path, monkeypatch, tok=None, n_donor=10, n=8):
    src, donor = FX.fake_tree(tmp_path, n_donor=n_donor, n=n)
    model = FX.tiny_clip("sdpa"); tok = tok or FakeTok()
    caps = {c["image_id"]: c["codebook_texts"] for c in FX.captions(n_donor)}
    ids_all = json.load(open(os.path.join(donor, "image_ids.json")))
    texts = B.caption_strings(ids_all, caps, FX.FIELDS)
    enc = tok(texts, padding="max_length", truncation=True, max_length=64)
    with torch.no_grad():
        g = model.get_text_features(input_ids=torch.tensor(enc["input_ids"]), attention_mask=torch.tensor(enc["attention_mask"]))
    g = (g if isinstance(g, torch.Tensor) else g.pooler_output).numpy().astype(np.float16).reshape(n_donor, 4, -1)
    assert g.shape[-1] == 16                                         # tiny projection_dim; D_TXT is patched to match
    tp = np.zeros((n_donor, 5, 16), np.float16); tp[:, 1:] = g
    np.save(os.path.join(donor, "text_part.f16.npy"), tp); np.save(os.path.join(src, "text_part.f16.npy"), tp[:n])
    ident = {"snapshot_dir": "/fake/snap", "revision": "r" * 40, "weight_sha256": "w" * 64}
    FX.set_meta(src, positive_controls={"model_identity": dict(ident)}, hf_provenance={"tokenizer_files_sha256": {}})
    monkeypatch.setattr(B, "D_TXT", 16)
    monkeypatch.setattr(B, "ARRAYS", {"text_prefix_l10.f16.npy": (np.float16, (4, 16, 32)), "text_prefix_mask.bool.npy": (np.bool_, (4, 16)),
                                      "text_prefix_eos.i16.npy": (np.int16, (4,)), "text_prefix_ids.i32.npy": (np.int32, (4, 16))})
    monkeypatch.setattr(B, "SOURCE", {"flickr25k": src})
    # main() hashes the visual builder it imports; a mutated COPY of this builder lives in a temp dir, where the relative path does not
    # exist (battery run 1 failed its baseline for this reason), so point it at the real file explicitly.
    monkeypatch.setattr(B, "VISUAL_BUILDER", os.path.join(os.path.dirname(os.path.dirname(FX.REAL)), "build_prefix_cache.py"))
    LOADS.clear()

    def fake_load(meta, dev):
        LOADS.append(dev); return types.SimpleNamespace(model=model), dict(ident)
    monkeypatch.setattr(B, "_visual_builder", lambda: types.SimpleNamespace(load_pinned_clip=fake_load))
    monkeypatch.setattr(B, "snapshot_dir_from_provenance", lambda hf: "/fake/snap")
    monkeypatch.setattr(B, "load_pinned_tokenizer", lambda snap, hf: (tok, {"fake": True, "snap": snap}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return src, donor, model, tok, enc


LOADS = []                                                       # calls of the (fake) weight loader


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["build_text_prefix.py", "--dataset", "flickr25k", *argv])
    B.main()


def _patch_check_source(monkeypatch):
    """No-op kept for call-site symmetry: D_TXT is patched to the tiny projection width, so check_source runs unmodified."""
    return None


def test_full_mode_passes_and_stores_exactly(tmp_path, monkeypatch):
    src, donor, model, tok, enc = _setup(tmp_path, monkeypatch); _patch_check_source(monkeypatch)
    out = tmp_path / "out"; _run(monkeypatch, "--full", "--out_dir", str(out), "--batch", "3")
    meta = json.load(open(out / "meta.json"))
    v = meta["text_positive_controls"]["verdict"]; assert v["pass"] is True, meta["text_positive_controls"]
    ids = torch.tensor(enc["input_ids"][:8 * 4]); att = torch.tensor(enc["attention_mask"][:8 * 4])
    with torch.no_grad():
        h10, _ = B.forward_full(model, ids, att)
    assert np.array_equal(np.load(out / "text_prefix_l10.f16.npy"), h10[:, :16].half().numpy().reshape(8, 4, 16, 32))
    assert np.array_equal(np.load(out / "text_prefix_mask.bool.npy"), att[:, :16].numpy().astype(bool).reshape(8, 4, 16))
    eos = att.sum(-1).numpy() - 1
    assert np.array_equal(np.load(out / "text_prefix_eos.i16.npy"), eos.reshape(8, 4).astype(np.int16))
    assert np.array_equal(np.load(out / "text_prefix_ids.i32.npy"), ids[:, :16].numpy().reshape(8, 4, 16).astype(np.int32))
    assert meta["text_positive_controls"]["PC_sentinel"]["bidirectional_prefix_maxabs"] > B.SENT_DIFF
    assert meta["text_positive_controls"]["get_text_features_vs_reference_maxabs"] == 0.0


def test_pc_mode_writes_only_a_report(tmp_path, monkeypatch):
    src, *_ = _setup(tmp_path, monkeypatch); _patch_check_source(monkeypatch)
    rd = tmp_path / "rep"; _run(monkeypatch, "--pc_rows", "5", "--report_dir", str(rd))
    r = json.load(open(rd / "pc_text_flickr25k.json"))
    assert r["verdict"]["pass"] is True and r["rows"] == 5 and r["P1_n"] == 20 and r["T0_tokens"]["sequences"] == 32   # T0 over ALL rows
    assert os.listdir(rd) == ["pc_text_flickr25k.json"]


def test_one_changed_text_part_value_fails_p1(tmp_path, monkeypatch):
    src, donor, *_ = _setup(tmp_path, monkeypatch); _patch_check_source(monkeypatch)
    for d in (src, donor):
        a = np.load(os.path.join(d, "text_part.f16.npy")); a[5, 2] = -a[5, 2]; np.save(os.path.join(d, "text_part.f16.npy"), a)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="FAILED"):
        _run(monkeypatch, "--full", "--out_dir", str(out))
    r = json.load(open(out / "FAILED_REPORT.json"))
    assert r["verdict"]["P1_pass"] is False and r["verdict"]["pass"] is False and not (out / "meta.json").exists()
    assert all((out / (f + ".partial")).exists() for f in B.ARRAYS)


def test_swapped_slots_fail_p1(tmp_path, monkeypatch):
    src, donor, *_ = _setup(tmp_path, monkeypatch); _patch_check_source(monkeypatch)
    for d in (src, donor):
        a = np.load(os.path.join(d, "text_part.f16.npy")); a[:, [1, 2]] = a[:, [2, 1]]; np.save(os.path.join(d, "text_part.f16.npy"), a)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="FAILED"):
        _run(monkeypatch, "--full", "--out_dir", str(out))
    assert json.load(open(out / "FAILED_REPORT.json"))["verdict"]["P1_pass"] is False and not (out / "meta.json").exists()


def test_token_failure_stops_before_any_device_work(tmp_path, monkeypatch):
    src, *_ = _setup(tmp_path, monkeypatch, tok=FakeTok(extra_words=20)); _patch_check_source(monkeypatch)   # eos >= 16
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="T0 FAILED"):
        _run(monkeypatch, "--full", "--out_dir", str(out))
    r = json.load(open(out / "FAILED_REPORT.json"))
    assert r["T0_tokens"]["checks"]["eos_lt_store"] is False and os.listdir(out) == ["FAILED_REPORT.json"]
    assert LOADS == []                                          # the token T0 finished before any weight was loaded


def test_weights_load_once_after_t0_on_the_good_path(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch); rd = tmp_path / "rep"
    _run(monkeypatch, "--pc_rows", "3", "--report_dir", str(rd))
    assert LOADS == ["cpu"]


def _wrap_gtf(model, f):
    orig = model.get_text_features

    def g(**kw):
        o = orig(**kw); t = o if isinstance(o, torch.Tensor) else o.pooler_output
        return f(t)
    model.get_text_features = g


@pytest.mark.parametrize("how,flag", [("offset", "P0_pass"), ("nan", "P2_pass")])
def test_wrong_get_text_features_fails_the_whole_run(tmp_path, monkeypatch, how, flag):
    """G1: the independent get_text_features reference is part of the gate (it was only recorded before)."""
    src, donor, model, *_ = _setup(tmp_path, monkeypatch)
    _wrap_gtf(model, (lambda t: t + 1e-2) if how == "offset" else (lambda t: t * float("nan")))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="FAILED"):
        _run(monkeypatch, "--full", "--out_dir", str(out))
    r = json.load(open(out / "FAILED_REPORT.json"))
    assert r["verdict"][flag] is False and r["verdict"]["pass"] is False and not (out / "meta.json").exists()


@pytest.mark.parametrize("val", [float("inf"), float("nan")])
def test_nonfinite_sentinel_fails_the_whole_run(tmp_path, monkeypatch, val):
    """G2 through main: a non-finite control reading fails PC and P2 even when every other check passes."""
    _setup(tmp_path, monkeypatch); real = B.causal_sentinel

    def bad(*a, **k):
        s = real(*a, **k); s["bidirectional_prefix_maxabs"] = val; return s
    monkeypatch.setattr(B, "causal_sentinel", bad)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="FAILED"):
        _run(monkeypatch, "--full", "--out_dir", str(out))
    v = json.load(open(out / "FAILED_REPORT.json"))["verdict"]
    assert v["PC_pass"] is False and v["P2_pass"] is False and v["P0_pass"] and v["P1_pass"] and not (out / "meta.json").exists()


def test_weight_snapshot_must_be_the_tokenizer_snapshot(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch); monkeypatch.setattr(B, "snapshot_dir_from_provenance", lambda hf: "/other/snap")
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="identity"):
        _run(monkeypatch, "--full", "--out_dir", str(out))
    r = json.load(open(out / "FAILED_REPORT.json"))
    assert any("metadata snapshot" in p for p in r["T0_source_problems"]) and os.listdir(out) == ["FAILED_REPORT.json"]


def test_identity_must_match_the_visual_prefix_build(tmp_path, monkeypatch):
    src, *_ = _setup(tmp_path, monkeypatch)
    FX.set_meta(src, positive_controls={"model_identity": {"revision": "x" * 40, "weight_sha256": "w" * 64}})
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="identity"):
        _run(monkeypatch, "--full", "--out_dir", str(out))
    r = json.load(open(out / "FAILED_REPORT.json"))
    assert any("visual prefix build" in p for p in r["T0_source_problems"]) and os.listdir(out) == ["FAILED_REPORT.json"]
