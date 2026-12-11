"""Import the SR modules from SR_SRC (default: the real stageSR directory). The mutant runner points SR_SRC at a mutated
COPY in a temporary directory; the real files are never modified."""
import os
import sys

REAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("SR_SRC", REAL)
sys.path.insert(0, SRC)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: reads the large annotation / caption JSON files")


def pytest_report_header(config):
    return f"SR_SRC={SRC}"
