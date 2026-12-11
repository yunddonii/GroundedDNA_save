"""RGS8 role dispatch (stageRGS8/rgs8_entry.py logic, re-created here on a fresh router class attribute): a call without a role raises;
student / image_only go to the region forward, teacher / ground to the patch forward; the overlay differs from the pinned model only by the
role import and the three wrapped call sites."""
import difflib, os, sys

import pytest
import torch

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(WT, "result/analysis/textdiag_2026-10/stageRGS8")
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "result/analysis/textdiag_2026-10/stageRG8")); sys.path.insert(0, D)
import region_router as RR                                   # noqa: E402
import rgs8_role                                             # noqa: E402
from models.semantic_router import SemanticSinkhornRouter    # noqa: E402

KW = dict(epsilon_override=0.1, uot_lambda_a=1.0, uot_lambda_b=1.0, adaptive_topp_min=0.6, adaptive_topp_max=0.95)


def _dispatch(self, **kw):
    r = rgs8_role.ROLE.get()
    if r not in ("student", "image_only", "teacher", "ground"):
        raise RuntimeError("no role")
    return (RR.region_forward if r in ("student", "image_only") else RR.ORIG_FORWARD)(self, **kw)


def test_roles():
    g = torch.Generator().manual_seed(0); v = torch.randn(2, 30, 16, generator=g, dtype=torch.float64); t = torch.randn(2, 4, 16, generator=g, dtype=torch.float64)
    r = SemanticSinkhornRouter(epsilon=0.1); RR.STATE["K"] = 8
    with pytest.raises(RuntimeError):
        _dispatch(r, visual_tokens=v, text_part_tokens=t, **KW)
    with rgs8_role.role("teacher"):
        a = _dispatch(r, visual_tokens=v, text_part_tokens=t, **KW)
    b = RR.ORIG_FORWARD(r, visual_tokens=v, text_part_tokens=t, **KW)
    assert torch.equal(a["routing_matrix"], b["routing_matrix"])
    for role in ("student", "image_only"):
        with rgs8_role.role(role):
            c = _dispatch(r, visual_tokens=v, text_part_tokens=t, **KW)
        assert torch.equal(c["routing_matrix"], RR.region_forward(r, visual_tokens=v, text_part_tokens=t, **KW)["routing_matrix"])
        assert not torch.allclose(c["routing_matrix"], b["routing_matrix"])
    assert rgs8_role.ROLE.get() is None


def test_overlay_differs_only_at_role_sites():
    a = open(os.path.join(WT, "model_siglip2.py")).read().splitlines(); b = open(os.path.join(D, "overlay/model_siglip2.py")).read().splitlines()
    added = [l for l in difflib.ndiff(a, b) if l.startswith("+ ")]; removed = [l for l in difflib.ndiff(a, b) if l.startswith("- ")]
    assert len(added) == 7 and len(removed) == 3, (added, removed)
    assert sum("_rgs8_role(" in l for l in added) == 3 and sum("import role as _rgs8_role" in l for l in added) == 1
    assert all("self.router(" in l for l in removed)
