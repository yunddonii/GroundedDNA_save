"""Compact final / best checkpoint saving for the 2026-11-03 SIB / PEV screens (directive_sib_pev_20261103 section 3: save only the needed
final checkpoint; ~13 GB free). install() wraps torch.save in the calling process: a state dict saved to <run>/model_state_dict.pth or
<run>/model_state_dict_best.pth that still contains backbone.* tensors is written WITHOUT every tensor sharing storage with a backbone.*
tensor -- exactly train_siglip2._slim_state_dict, the format of the epoch checkpoints the scorers already read (the frozen CLIP is rebuilt
from its pretrained weights and a strict=False load restores the full state). Every other save is unchanged. The slimmed paths are listed
in STATE["slimmed"]. Reload equivalence: equal(final_slim, epoch_ckpt/e<last>) is checked by check_equal()."""
import os

import torch

ORIG_SAVE = torch.save
STATE = {"slimmed": [], "installed": False}
NAMES = ("model_state_dict.pth", "model_state_dict_best.pth")


def slim(sd):
    bb = {v.untyped_storage().data_ptr() for k, v in sd.items() if k.startswith("backbone.") and torch.is_tensor(v)}
    return {k: v for k, v in sd.items() if not (torch.is_tensor(v) and v.untyped_storage().data_ptr() in bb)}


def _save(obj, f, *a, **kw):
    if (isinstance(f, (str, os.PathLike)) and os.path.basename(str(f)) in NAMES and isinstance(obj, dict)
            and any(isinstance(k, str) and k.startswith("backbone.") for k in obj)):
        obj = slim(obj); STATE["slimmed"].append(str(f))
    return ORIG_SAVE(obj, f, *a, **kw)


def install():
    torch.save = _save; STATE["installed"] = True


def check_equal(final_path, epoch_path):
    """True iff the two saved state dicts have the same keys and bit-identical tensors."""
    x = torch.load(final_path, map_location="cpu", weights_only=False); y = torch.load(epoch_path, map_location="cpu", weights_only=False)
    return set(x) == set(y) and all((torch.equal(x[k], y[k]) if torch.is_tensor(x[k]) else x[k] == y[k]) for k in x)
