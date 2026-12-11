"""RGS8 router role context (2026-11-03; decision_rg8_completed_rgs8_20261103.txt). The RGS8 overlay of model_siglip2.py wraps each
SemanticSinkhornRouter call site in `with role(<name>):`; the RGS8 router dispatch reads ROLE and refuses a call without one."""
import contextlib, contextvars

ROLE = contextvars.ContextVar("rgs8_router_role", default=None)


@contextlib.contextmanager
def role(name):
    tok = ROLE.set(name)
    try:
        yield
    finally:
        ROLE.reset(tok)
