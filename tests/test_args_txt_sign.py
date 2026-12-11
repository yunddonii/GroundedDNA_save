"""(2026-10-27) args.txt minus-sign repair: dna_utils/args_txt_sign.py and its two readers.

The real writers make the fixtures: Config.print_info (args.txt, value right-aligned with '-' fill, so '-1' == '1' in the file) and
Config.save_arg (config.pt, exact values). Pinned:
  (1) the writer really loses the sign (the fixture can show the defect);
  (2) scripts/regen_viz_routing._parse_args_txt restores the negative int and float from config.pt, keeps positives, keeps a positive
      value whose absolute value equals another key's negative, and leaves values alone without config.pt;
  (3) an epoch_ckpt/eNNN[_cb]/args.txt copy borrows its run's config.pt; an unrelated grandparent config.pt is not used;
  (4) build_cmd.build no longer emits '--codebook_freeze_after_epoch 1' for a default -1 (the parser then sees -1), and a non-default
      negative is emitted as '--flag=-N', which the real parser reads back as -N;
  (5) an unreadable config.pt repairs nothing.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys

import pytest
import torch

from config import Config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from regen_viz_routing import _parse_args_txt  # noqa: E402


def _build_cmd_module():
    spec = importlib.util.spec_from_file_location("_td_build_cmd", os.path.join(ROOT, "result", "analysis", "textdiag_2026-10", "build_cmd.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _write_run(d, **over):
    """Real writers on a Config-shaped object holding the parser defaults + overrides."""
    os.makedirs(d, exist_ok=True)
    obj = Config.__new__(Config)
    obj.__dict__.update(vars(Config.build_parser().parse_args([])))
    obj.__dict__.update(over)
    obj.save_log_path = d + "/"; obj.save_model_state_path = d
    Config.print_info(obj); Config.save_arg(obj)
    return d


def _line(d, key):
    return [l for l in open(os.path.join(d, "args.txt")).read().splitlines() if l.startswith(key + "-")][0]


# ------------------------------------------------------------------ (1)
def test_the_writer_loses_the_sign(tmp_path):
    a = _write_run(str(tmp_path / "a"), codebook_freeze_after_epoch=-1)
    b = _write_run(str(tmp_path / "b"), codebook_freeze_after_epoch=1)
    assert _line(a, "codebook_freeze_after_epoch") == _line(b, "codebook_freeze_after_epoch")


# ------------------------------------------------------------------ (2)
def test_parser_restores_negatives_from_config_pt(tmp_path):
    d = _write_run(str(tmp_path / "r"), codebook_freeze_after_epoch=-1, global_gate_init_logit=-3.0, sinkhorn_epsilon_init=1.0,
                   vq_bypass_epochs=1)
    ns = _parse_args_txt(os.path.join(d, "args.txt"))
    assert ns.codebook_freeze_after_epoch == -1 and isinstance(ns.codebook_freeze_after_epoch, int)
    assert ns.global_gate_init_logit == -3.0
    assert ns.sinkhorn_epsilon_init == 1.0 and ns.vq_bypass_epochs == 1                      # positives untouched


def test_parser_without_config_pt_is_unchanged(tmp_path):
    d = _write_run(str(tmp_path / "r"), codebook_freeze_after_epoch=-1)
    os.remove(os.path.join(d, "config.pt"))
    assert _parse_args_txt(os.path.join(d, "args.txt")).codebook_freeze_after_epoch == 1    # documented: no source of truth


def test_a_positive_value_is_never_flipped(tmp_path):
    d = _write_run(str(tmp_path / "r"), codebook_freeze_after_epoch=3, global_gate_init_logit=-3.0)
    ns = _parse_args_txt(os.path.join(d, "args.txt"))
    assert ns.codebook_freeze_after_epoch == 3 and ns.global_gate_init_logit == -3.0


def test_a_mismatched_value_is_not_overwritten(tmp_path):
    a = _write_run(str(tmp_path / "a"), codebook_freeze_after_epoch=-1)
    b = _write_run(str(tmp_path / "b"), codebook_freeze_after_epoch=2)
    shutil.copy(os.path.join(a, "config.pt"), os.path.join(b, "config.pt"))               # config.pt says -1, args.txt says 2
    assert _parse_args_txt(os.path.join(b, "args.txt")).codebook_freeze_after_epoch == 2    # replaced only when the two differ by sign


# ------------------------------------------------------------------ (3)
def test_epoch_checkpoint_copy_borrows_the_run_config(tmp_path):
    d = _write_run(str(tmp_path / "run"), codebook_freeze_after_epoch=-1)
    for sub in ("e009", "e009_cb"):
        e = os.path.join(d, "epoch_ckpt", sub); os.makedirs(e)
        shutil.copy(os.path.join(d, "args.txt"), os.path.join(e, "args.txt"))
        assert _parse_args_txt(os.path.join(e, "args.txt")).codebook_freeze_after_epoch == -1, sub


def test_an_unrelated_grandparent_config_is_not_used(tmp_path):
    d = _write_run(str(tmp_path / "run"), codebook_freeze_after_epoch=-1)
    e = os.path.join(d, "other", "x"); os.makedirs(e)
    shutil.copy(os.path.join(d, "args.txt"), os.path.join(e, "args.txt"))
    assert _parse_args_txt(os.path.join(e, "args.txt")).codebook_freeze_after_epoch == 1


# ------------------------------------------------------------------ (4)
def test_build_cmd_no_longer_freezes_the_codebook(tmp_path):
    B = _build_cmd_module()
    d = _write_run(str(tmp_path / "r"), codebook_freeze_after_epoch=-1)
    cmd = B.build(os.path.join(d, "args.txt"), {})
    assert not any("codebook_freeze_after_epoch" in t for t in cmd)                          # default -1 -> omitted
    assert Config.build_parser().parse_args(cmd).codebook_freeze_after_epoch == -1


def test_build_cmd_emits_a_non_default_negative_with_equals(tmp_path):
    B = _build_cmd_module()
    assert Config.build_parser().parse_args([]).global_gate_init_logit != -2.5             # must differ from the default, or build() omits it
    d = _write_run(str(tmp_path / "r"), global_gate_init_logit=-2.5)
    cmd = B.build(os.path.join(d, "args.txt"), {})
    assert "--global_gate_init_logit=-2.5" in cmd
    assert Config.build_parser().parse_args(cmd).global_gate_init_logit == -2.5


# ------------------------------------------------------------------ (6)
def _unrepaired_parse(path):
    """Stand-in for the main-tree regen_viz_routing._parse_args_txt, which keeps the dash-padding loss (no config.pt repair)."""
    import re
    from types import SimpleNamespace
    ns = SimpleNamespace()
    for line in open(path):
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*?)-+(.*)$", line.rstrip("\n"))
        if not m:
            continue
        v = m.group(2).strip()
        for cast in (int, float):
            try:
                v = cast(v); break
            except ValueError:
                pass
        setattr(ns, m.group(1), v)
    return ns


def test_scoring_parser_restores_the_sign_even_through_the_main_tree_regen(tmp_path, monkeypatch):
    import types
    monkeypatch.setattr(sys, "path", list(sys.path))        # slot_role_probe prepends the MAIN tree on import; keep that out of later tests
    import slot_role_probe
    monkeypatch.setitem(sys.modules, "regen_viz_routing", types.SimpleNamespace(_parse_args_txt=_unrepaired_parse))
    d = _write_run(str(tmp_path / "run"), codebook_freeze_after_epoch=-1, global_gate_init_logit=-2.5)
    e = os.path.join(d, "epoch_ckpt", "e009"); os.makedirs(e)
    shutil.copy(os.path.join(d, "args.txt"), os.path.join(e, "args.txt"))
    assert _unrepaired_parse(os.path.join(e, "args.txt")).codebook_freeze_after_epoch == 1          # the stand-in really loses the sign
    ns = slot_role_probe.parse_args_txt(os.path.join(e, "args.txt"))
    assert ns.codebook_freeze_after_epoch == -1 and ns.global_gate_init_logit == -2.5


# ------------------------------------------------------------------ (5)
def test_an_unreadable_config_repairs_nothing(tmp_path):
    d = _write_run(str(tmp_path / "r"), codebook_freeze_after_epoch=-1)
    open(os.path.join(d, "config.pt"), "wb").write(b"not a torch file")
    assert _parse_args_txt(os.path.join(d, "args.txt")).codebook_freeze_after_epoch == 1
