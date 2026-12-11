"""Import diag tools from DIAG_SRC (default: the real stageSR/diag) and the SR modules from SR_SRC (default: real stageSR)."""
import os
import sys

REAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIAG = os.environ.get("DIAG_SRC", REAL)
SR = os.environ.get("SR_SRC", os.path.dirname(REAL))
os.environ.setdefault("SR_SRC", SR)
for p in (SR, DIAG):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
