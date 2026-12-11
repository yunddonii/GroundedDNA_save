"""(2026-11-25, stage BB D-b) load_pinned_tokenizer: the tokenizer loads ONLY from the revision snapshot after every tokenizer file resolves
to a donor-recorded blob with its hash. Synthetic HF cache tree; AutoTokenizer.from_pretrained is replaced by a recorder."""
import copy, hashlib, os, sys

import pytest
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tp_fixtures as FX  # noqa: E402

B = FX.builder()
REV = "57c216476eefef5ab752ec549e440a49ae4ae5f3"


def _tree(tmp_path):
    repo = tmp_path / "models--openai--clip-vit-base-patch16"; blobs = repo / "blobs"; snap = repo / "snapshots" / REV
    blobs.mkdir(parents=True); snap.mkdir(parents=True); rec = {}
    for f in B.TOKENIZER_FILES:
        data = f"content of {f}".encode(); h = hashlib.sha256(data).hexdigest(); p = str(blobs / h[:40]); open(p, "wb").write(data)
        os.symlink(p, snap / f); rec[p] = h
    return {"tokenizer_files_sha256": rec}, str(snap)


class _Tok:
    bos_token_id, eos_token_id, pad_token_id = 49406, 49407, 49407


@pytest.fixture
def recorder(monkeypatch):
    calls = []

    def fake(cls, path, **kw):
        calls.append((path, kw)); return _Tok()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(fake))
    return calls


def test_loads_from_the_snapshot_path_only(tmp_path, recorder):
    hf, snap = _tree(tmp_path)
    tok, ident = B.load_pinned_tokenizer(snap, hf)
    assert recorder == [(snap, {"local_files_only": True})] and set(ident["files"]) == set(B.TOKENIZER_FILES)


def test_hash_mismatch_raises_before_loading(tmp_path, recorder):
    hf, snap = _tree(tmp_path); h = copy.deepcopy(hf); k = next(iter(h["tokenizer_files_sha256"])); h["tokenizer_files_sha256"][k] = "0" * 64
    with pytest.raises(RuntimeError, match="hash differs"):
        B.load_pinned_tokenizer(snap, h)
    assert recorder == []


def test_unrecorded_blob_raises(tmp_path, recorder):
    hf, snap = _tree(tmp_path); os.remove(os.path.join(snap, "vocab.json"))
    other = os.path.join(os.path.dirname(os.path.dirname(snap)), "blobs", "other"); open(other, "w").write("x"); os.symlink(other, os.path.join(snap, "vocab.json"))
    with pytest.raises(RuntimeError, match="not a donor-recorded"):
        B.load_pinned_tokenizer(snap, hf)
    assert recorder == []


def test_missing_file_or_record_raises(tmp_path, recorder):
    hf, snap = _tree(tmp_path); os.remove(os.path.join(snap, "merges.txt"))
    with pytest.raises(RuntimeError, match="missing"):
        B.load_pinned_tokenizer(snap, hf)
    hf, snap = _tree(tmp_path / "b"); h = copy.deepcopy(hf); h["tokenizer_files_sha256"]["/extra/blob"] = "0" * 64
    with pytest.raises(RuntimeError, match="differ"):
        B.load_pinned_tokenizer(snap, h)
    with pytest.raises(RuntimeError, match="missing"):
        B.load_pinned_tokenizer(snap, {})
    assert recorder == []


def _prov(tmp_path):
    repo = tmp_path / "models--openai--clip-vit-base-patch16"; (repo / "blobs").mkdir(parents=True); snap = repo / "snapshots" / REV; snap.mkdir(parents=True)
    w = repo / "blobs" / ("e" * 64); w.write_bytes(b"weights")
    return {"checkpoint": "openai/clip-vit-base-patch16", "model_revision": REV, "model_weight_file": str(w)}, str(snap)


def test_snapshot_dir_from_metadata_only(tmp_path):
    hf, snap = _prov(tmp_path)
    assert B.snapshot_dir_from_provenance(hf) == snap


@pytest.mark.parametrize("change,match", [
    (lambda h: h.pop("model_weight_file"), "incomplete"), (lambda h: h.update(model_revision="main"), "40-hex"),
    (lambda h: h.update(checkpoint="openai/other"), "not a blob"), (lambda h: h.update(model_revision="f" * 40), "snapshot directory missing"),
])
def test_snapshot_dir_refusals(tmp_path, change, match):
    hf, _ = _prov(tmp_path); change(hf)
    with pytest.raises(RuntimeError, match=match):
        B.snapshot_dir_from_provenance(hf)


def test_wrong_special_ids_raise(tmp_path, monkeypatch):
    hf, snap = _tree(tmp_path)

    class Bad(_Tok):
        eos_token_id = 2
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, p, **kw: Bad()))
    with pytest.raises(RuntimeError, match="BOS / EOS"):
        B.load_pinned_tokenizer(snap, hf)
