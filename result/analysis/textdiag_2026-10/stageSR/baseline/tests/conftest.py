"""Import the SRB modules from SRB_SRC (default: the real stageSR/baseline directory) and the SR modules from SR_SRC
(default: the real stageSR directory). The SRB mutant runner points SRB_SRC at a mutated COPY in a temporary directory;
the real files are never modified."""
import os
import sys

REAL_SRB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRB = os.environ.get("SRB_SRC", REAL_SRB)
SR = os.environ.get("SR_SRC", os.path.dirname(REAL_SRB))
os.environ.setdefault("SR_SRC", SR)
for p in (SR, SRB):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def pytest_report_header(config):
    return f"SRB_SRC={SRB} SR_SRC={SR}"
