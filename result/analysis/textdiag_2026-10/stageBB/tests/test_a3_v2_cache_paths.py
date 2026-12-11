"""(2026-11-25, stage BB smoke near failure; supervision 07:1x item 3) a3_v2.py direct cache reads. Synthetic only: tiny arrays and a mock
dataset under tmp_path; no real cache, image or checkpoint. The module under test is A3_UNDER_TEST (default: the fixed a3_v2.py of the tree
once applied, else the reviewed copy near_fix_20261125/a3_v2.patched.py).
  (a) no extra rows: nothing in the cache is opened (prefix or final-token cache); validation rows come from the dataset items unchanged
  (b) final-token cache with extra rows: the cache rows named by cache_rows, fp16 -> fp32, in order, mixed with validation rows
  (c) a prefix cache with extra rows is refused explicitly
  (d) batch_inputs equals the ORIGINAL inline _batch code (copied below and checked against a3_v2.orig.py) on the same inputs"""
import importlib.util, json, os, sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(HERE, "near_fix_20261125")
TREE = os.path.join(os.path.dirname(HERE), "a3_v2.py")
PATCHED_SHA = None   # recorded in the submission; the test does not pin bytes, the runner does


def _target():
    t = os.environ.get("A3_UNDER_TEST")
    if t:
        return t
    with open(TREE) as f:
        return TREE if "def direct_cache_arrays(" in f.read() else os.path.join(FIX, "a3_v2.patched.py")


def _mod():
    spec = importlib.util.spec_from_file_location("a3_v2_under_test", _target()); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


ORIG_BLOCK = '''    def _batch(k0, k1):
        vts, vgs = [], []
        for k in range(k0, k1):
            if k < n_val:
                s = tr[idx[k]]; vts.append(s["cached_visual_tokens_raw"]); vgs.append(s["cached_visual_global"])
            else:   # same fp16 -> fp32 conversion as _SigLIP2FeatureCache.get
                r = cache_rows[k]
                vts.append(torch.from_numpy(np.asarray(vt_np[r], dtype=np.float32))); vgs.append(torch.from_numpy(np.asarray(vg_np[r], dtype=np.float32)))
        return torch.stack(vts), torch.stack(vgs)
'''


def _orig_batch(k0, k1, n_val, tr, idx, cache_rows, vt_np, vg_np):
    ns = {"np": np, "torch": torch, "n_val": n_val, "tr": tr, "idx": idx, "cache_rows": cache_rows, "vt_np": vt_np, "vg_np": vg_np}
    exec(compile("\n".join(l[4:] for l in ORIG_BLOCK.splitlines()), "orig_batch", "exec"), ns)
    return ns["_batch"](k0, k1)


def test_reference_copy_is_the_original_code():
    assert ORIG_BLOCK in open(os.path.join(FIX, "a3_v2.orig.py")).read()


def _cache(d, prefix, with_files=True, n=6, t=4, h=5):
    os.makedirs(d, exist_ok=True)
    meta = {"N": n}
    if prefix:
        meta.update({"visual_input": "clip_prefix_l10", "num_tokens": 197, "H_v": 768})
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    if with_files:
        rng = np.random.default_rng(0)
        np.save(os.path.join(d, "visual_tokens.f16.npy"), rng.standard_normal((n, t, h)).astype(np.float16))
        np.save(os.path.join(d, "visual_global.f16.npy"), rng.standard_normal((n, 3)).astype(np.float16))
    return d


def _tr(n=5, t=197, h=8):
    g = torch.Generator().manual_seed(1)
    return [{"cached_visual_tokens_raw": torch.randn(t, h, generator=g), "cached_visual_global": torch.randn(3, generator=g)} for _ in range(n)]


@pytest.mark.parametrize("prefix,with_files", [(True, False), (False, True)])
def test_a_no_extra_rows_opens_nothing(tmp_path, prefix, with_files):
    m = _mod(); d = _cache(str(tmp_path / "c"), prefix, with_files)
    opened = []
    hook = lambda ev, args: opened.append(str(args[0])) if ev == "open" and args and isinstance(args[0], str) and args[0].startswith(d) else None  # noqa: E731
    sys.addaudithook(hook)
    assert m.direct_cache_arrays(d, []) == (None, None)
    assert [p for p in opened if p.startswith(d)] == []


def test_a_validation_rows_come_from_the_dataset_unchanged():
    m = _mod(); tr = _tr(); idx = [3, 0, 2]
    vt, vg = m.batch_inputs(0, 3, 3, tr, idx, [9, 9, 9], None, None)
    assert torch.equal(vt, torch.stack([tr[i]["cached_visual_tokens_raw"] for i in idx]))
    assert torch.equal(vg, torch.stack([tr[i]["cached_visual_global"] for i in idx]))
    assert vt.shape == (3, 197, 8)                     # prefix-shaped tensors pass through untouched


def test_b_final_cache_extra_rows_rows_and_dtype(tmp_path):
    m = _mod(); d = _cache(str(tmp_path / "c"), prefix=False)
    vt_np, vg_np = m.direct_cache_arrays(d, [4, 1])
    raw_t, raw_g = np.load(os.path.join(d, "visual_tokens.f16.npy")), np.load(os.path.join(d, "visual_global.f16.npy"))
    tr = [{"cached_visual_tokens_raw": torch.zeros(4, 5), "cached_visual_global": torch.zeros(3)} for _ in range(3)]
    idx, cache_rows = [2, 0], [7, 7, 4, 1]          # 2 validation rows, then extra cache rows 4 and 1
    vt, vg = m.batch_inputs(0, 4, 2, tr, idx, cache_rows, vt_np, vg_np)
    assert vt.dtype == torch.float32 and vg.dtype == torch.float32
    assert torch.equal(vt[2], torch.from_numpy(raw_t[4].astype(np.float32))) and torch.equal(vt[3], torch.from_numpy(raw_t[1].astype(np.float32)))
    assert torch.equal(vg[2], torch.from_numpy(raw_g[4].astype(np.float32))) and torch.equal(vg[3], torch.from_numpy(raw_g[1].astype(np.float32)))
    assert torch.equal(vt[0], tr[2]["cached_visual_tokens_raw"]) and torch.equal(vt[1], tr[0]["cached_visual_tokens_raw"])


def test_c_prefix_cache_with_extra_rows_is_refused(tmp_path):
    m = _mod(); d = _cache(str(tmp_path / "c"), prefix=True, with_files=True)
    with pytest.raises(SystemExit, match="layer-10 prefix"):
        m.direct_cache_arrays(d, [5])


@pytest.mark.parametrize("k0,k1,n_val", [(0, 4, 2), (1, 3, 2), (2, 4, 2), (0, 2, 2)])
def test_d_equals_the_original_code(tmp_path, k0, k1, n_val):
    m = _mod(); d = _cache(str(tmp_path / "c"), prefix=False)
    vt_np, vg_np = m.direct_cache_arrays(d, [4, 1])
    tr = _tr(n=3, t=4, h=5); idx, cache_rows = [2, 0], [7, 7, 4, 1]
    a = m.batch_inputs(k0, k1, n_val, tr, idx, cache_rows, vt_np, vg_np)
    b = _orig_batch(k0, k1, n_val, tr, idx, cache_rows, vt_np, vg_np)
    assert all(torch.equal(x, y) and x.dtype == y.dtype for x, y in zip(a, b))


def test_main_uses_the_helpers():
    s = open(_target()).read()
    assert "vt_np, vg_np = direct_cache_arrays(cache, extra_rows)" in s
    assert "return batch_inputs(k0, k1, n_val, tr, idx, cache_rows, vt_np, vg_np)" in s
    assert 'np.load(os.path.join(cache, "visual_tokens.f16.npy")' not in s.split("def main():", 1)[1]
