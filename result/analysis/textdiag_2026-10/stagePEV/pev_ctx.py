"""PEV image-call context (2026-11-03; directive_sib_pev_20261103.txt section 2). The PEV overlay of model_siglip2.py wraps the ONE image
quantizer call site (`q_out = self.quantizer(quant_input)` in SigLIP2SemanticOTModel.forward) in `with image_call(visual_tokens,
local_routing_matrix):`. The PEV quantizer reads IMAGE_CALL; the text-only quantizer call has no context and keeps the original path.
No image / text decision is inferred from training / caption / grad flags. Without the PEV entry, image_call is a plain no-op context."""
import contextlib, contextvars

IMAGE_CALL = contextvars.ContextVar("pev_image_call", default=None)


@contextlib.contextmanager
def image_call(visual_tokens, local_routing_matrix):
    tok = IMAGE_CALL.set({"patches": visual_tokens, "plan": local_routing_matrix})
    try:
        yield
    finally:
        IMAGE_CALL.reset(tok)
