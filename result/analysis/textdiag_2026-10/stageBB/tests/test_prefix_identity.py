"""(2026-11-25, stage BB; supervision prefix review P3) load_pinned_clip: CLIP is loaded only from the donor revision's local snapshot,
after the weight / tokenizer / transformers identity checks; any missing field, path or hash mismatch raises. Synthetic HF cache tree;
CLIPModel.from_pretrained is replaced by a recorder (no real weights)."""
import copy, hashlib, importlib.util, os

import pytest
import torch
import transformers

REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build_prefix_cache.py")
PATH = os.environ.get("BUILDER_PATH", REAL)
spec = importlib.util.spec_from_file_location("bpc_identity_under_test", PATH); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
REV = "57c216476eefef5ab752ec549e440a49ae4ae5f3"


def _blob(root, data):
    h = hashlib.sha256(data).hexdigest(); p = os.path.join(root, h[:40]); open(p, "wb").write(data); return p, h


def _tree(tmp_path):
    repo = tmp_path / "models--openai--clip-vit-base-patch16"; blobs = repo / "blobs"; snap = repo / "snapshots" / REV
    blobs.mkdir(parents=True); snap.mkdir(parents=True)
    w, wh = _blob(str(blobs), b"weights")
    c, _ = _blob(str(blobs), b'{"config": 1}')
    t, th = _blob(str(blobs), b"tokenizer")
    os.symlink(w, snap / "pytorch_model.bin"); os.symlink(c, snap / "config.json")
    meta = {"hf_provenance": {"checkpoint": "openai/clip-vit-base-patch16", "model_revision": REV, "model_weight_file": w,
                              "model_weight_sha256": wh, "tokenizer_files_sha256": {t: th}, "transformers_version": transformers.__version__}}
    return meta, str(snap)


class _Dummy(torch.nn.Module):
    def __init__(self, path, kw):
        super().__init__(); self.path, self.kw = path, kw; self.w = torch.nn.Parameter(torch.zeros(1))


@pytest.fixture
def recorder(monkeypatch):
    calls = []

    def fake(cls, path, **kw):
        calls.append((path, kw)); return _Dummy(path, kw)
    monkeypatch.setattr(transformers.CLIPModel, "from_pretrained", classmethod(fake))
    return calls


def test_loads_the_revision_snapshot_by_path(tmp_path, recorder):
    meta, snap = _tree(tmp_path)
    bb, ident = B.load_pinned_clip(meta, "cpu")
    assert recorder == [(snap, {"local_files_only": True})]
    assert ident["snapshot_dir"] == snap and ident["revision"] == REV and ident["weight_sha256"] == meta["hf_provenance"]["model_weight_sha256"]
    assert len(ident["config_sha256_recorded_not_in_donor"]) == 64 and not any(p.requires_grad for p in bb.model.parameters())


@pytest.mark.parametrize("field", ["checkpoint", "model_revision", "model_weight_file", "model_weight_sha256", "tokenizer_files_sha256", "transformers_version"])
def test_missing_provenance_field_raises(tmp_path, recorder, field):
    meta, _ = _tree(tmp_path); m = copy.deepcopy(meta); del m["hf_provenance"][field]
    with pytest.raises(RuntimeError):
        B.load_pinned_clip(m, "cpu")
    assert recorder == []


def test_mismatches_raise(tmp_path, recorder):
    meta, snap = _tree(tmp_path)
    m = copy.deepcopy(meta); m["hf_provenance"]["model_weight_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="weight sha256"):
        B.load_pinned_clip(m, "cpu")
    m = copy.deepcopy(meta); m["hf_provenance"]["transformers_version"] = "0.0.0"
    with pytest.raises(RuntimeError, match="transformers"):
        B.load_pinned_clip(m, "cpu")
    m = copy.deepcopy(meta); m["hf_provenance"]["tokenizer_files_sha256"] = {k: "0" * 64 for k in m["hf_provenance"]["tokenizer_files_sha256"]}
    with pytest.raises(RuntimeError, match="tokenizer"):
        B.load_pinned_clip(m, "cpu")
    m = copy.deepcopy(meta); m["hf_provenance"]["model_revision"] = "main"
    with pytest.raises(RuntimeError, match="40-hex"):
        B.load_pinned_clip(m, "cpu")
    assert recorder == []


def test_snapshot_not_resolving_to_the_donor_blob_raises(tmp_path, recorder):
    meta, snap = _tree(tmp_path)
    os.remove(os.path.join(snap, "pytorch_model.bin"))
    other, _ = _blob(os.path.dirname(meta["hf_provenance"]["model_weight_file"]), b"other weights")
    os.symlink(other, os.path.join(snap, "pytorch_model.bin"))
    with pytest.raises(RuntimeError, match="does not resolve to the donor weight blob"):
        B.load_pinned_clip(meta, "cpu")
    assert recorder == []
