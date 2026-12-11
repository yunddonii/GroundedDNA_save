"""Restore the sign of negative values read back from a run's args.txt (2026-10-27, text-path line).

`Config.print_info` writes each line as ``f"{k:-<30s}{str(v):->70s}"``: the value is right-aligned with '-' as the fill, so a
negative value's minus sign is indistinguishable from the padding (``-1`` and ``1`` produce the same 100 characters) and every
dash-splitting reader recovers the absolute value. The trainer also saves the exact settings with ``Config.save_arg`` as
``config.pt`` in the run directory. This helper finds that file next to the args.txt (or, for ``epoch_ckpt/eNNN[_cb]/args.txt``
copies, two levels up) and returns the negative numeric values it holds; the readers replace a parsed value with it only when the
two differ by sign alone. Without a readable config.pt nothing is repaired and the caller can warn.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional


def find_config_pt(args_txt_path: str) -> Optional[str]:
    d = os.path.dirname(os.path.abspath(args_txt_path))
    for cand in (d, os.path.dirname(os.path.dirname(d))):
        p = os.path.join(cand, "config.pt")
        if os.path.isfile(p):
            if cand != d and os.path.basename(os.path.dirname(d)) != "epoch_ckpt":
                continue                                    # only the epoch_ckpt/eNNN layout may borrow its run's config.pt
            return p
    return None


def negative_values(args_txt_path: str) -> Optional[Dict[str, float]]:
    """{key: value < 0} from the run's config.pt, or None when no readable config.pt is found."""
    p = find_config_pt(args_txt_path)
    if p is None:
        return None
    try:
        import torch
        cfg = torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return None
    d = cfg if isinstance(cfg, dict) else getattr(cfg, "__dict__", {})
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0}


def _as_number(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def repair(parsed: Dict[str, Any], args_txt_path: str) -> Dict[str, Any]:
    """Return a copy of `parsed` (values as numbers or as strings) with every value that equals |x| for a negative x in
    config.pt replaced by x (same representation: int/float stay numeric, strings become str(x))."""
    neg = negative_values(args_txt_path)
    out = dict(parsed)
    if not neg:
        return out
    for k, t in neg.items():
        if k not in out:
            continue
        v = out[k]; x = _as_number(v)
        if x is None or x != -float(t):
            continue
        if isinstance(v, str):
            out[k] = str(t)
        elif isinstance(v, int):
            out[k] = int(t)
        else:
            out[k] = float(t)
    return out
