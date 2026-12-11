"""Import the NF modules from NF_SRC (default: the real dna_nf directory). The NF mutant runner points NF_SRC at a mutated
COPY in the scratchpad; the real files are never modified. srb_* / sr_* modules always come from the real production dirs."""
import os
import sys

REAL_NF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NF = os.environ.get("NF_SRC", REAL_NF)
if NF in sys.path:
    sys.path.remove(NF)
sys.path.insert(0, NF)


def pytest_report_header(config):
    return f"NF_SRC={NF}"
