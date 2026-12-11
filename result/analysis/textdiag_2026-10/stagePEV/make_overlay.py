"""Build / verify the PEV overlay of the pinned model_siglip2.py (2026-11-03). Two documented hunks, nothing else:
  H1  after `import torch.nn.functional as F` (first occurrence): `from pev_ctx import image_call as _pev_image_call  # (PEV overlay)`
  H2  the image quantizer call `        q_out = self.quantizer(quant_input)` (unique) becomes
          with _pev_image_call(visual_tokens, local_routing_matrix):   # (PEV overlay) explicit image-call context
              q_out = self.quantizer(quant_input)
The base must be the pinned file (sha256 6084153384d0...). expected_overlay() returns the overlay text from the base; pev_entry.py asserts
the on-disk overlay equals it byte for byte.   make_overlay.py  (writes stagePEV/overlay/model_siglip2.py)"""
import hashlib, os

WT = "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(WT, "model_siglip2.py"); OVL = os.path.join(HERE, "overlay", "model_siglip2.py")
BASE_SHA = "6084153384d059f612535ebb0980f23836f825d45cb15c3a1675172ebe970a89"
H1_KEY = "import torch.nn.functional as F\n"
H1_ADD = "from pev_ctx import image_call as _pev_image_call  # (PEV overlay)\n"
H2_OLD = "        q_out = self.quantizer(quant_input)\n"
H2_NEW = ("        with _pev_image_call(visual_tokens, local_routing_matrix):   # (PEV overlay) explicit image-call context\n"
          "            q_out = self.quantizer(quant_input)\n")


def expected_overlay():
    b = open(BASE, "rb").read()
    assert hashlib.sha256(b).hexdigest() == BASE_SHA, "the base model_siglip2.py is not the pinned file"
    s = b.decode()
    assert s.count(H2_OLD) == 1 and H1_KEY in s
    i = s.index(H1_KEY) + len(H1_KEY)
    s = s[:i] + H1_ADD + s[i:]
    return s.replace(H2_OLD, H2_NEW)


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OVL), exist_ok=True)
    open(OVL, "w").write(expected_overlay())
    print("overlay", OVL, hashlib.sha256(open(OVL, "rb").read()).hexdigest())
