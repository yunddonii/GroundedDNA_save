"""Synthetic-only independent audit. Never loads datasets, checkpoints or scores."""
import hashlib
import importlib.util
import itertools
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path('/home/yschoi/gdna_textdiag')
SOURCES = {
    'bc': ROOT / 'dna_utils/bio_constraints.py',
    'gf': ROOT / 'result/analysis/textdiag_2026-10/stageRA/slot_aware_projection.py',
}

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

BC = load('bc_audit', SOURCES['bc'])
GF = load('gf_audit', SOURCES['gf'])
# Isolate NumPy algorithms from the unrelated model/tokenizer package imports.
package = types.ModuleType('dna_utils')
package.bio_constraints = BC
sys.modules['dna_utils'] = package

def valid_independent(seq, lo, hi, limit):
    gc = sum(int(b) in (1, 2) for b in seq)
    runs = [len(list(group)) for _, group in itertools.groupby(seq)]
    return lo <= gc <= hi and max(runs) <= limit

def exhaustive_case(length, lo, hi, limit, stride=1):
    all_codes = np.array(list(itertools.product(range(4), repeat=length)), dtype=np.int8)
    allowed = np.array([c for c in all_codes if valid_independent(c, lo, hi, limit)])
    assert len(allowed), 'oracle set must be feasible'
    count = 0
    for c in all_codes[::stride]:
        p = GF.project_global_first(c, lo, hi, limit)[0]  # r1 returns (code, edits) like the DP
        differences = allowed != c
        distance = differences.sum(axis=1)
        best_distance = distance.min()
        best_global = differences[distance == best_distance, :3].sum(axis=1).max()
        assert valid_independent(p, lo, hi, limit)
        assert int((p != c).sum()) == int(best_distance)
        assert int((p[:3] != c[:3]).sum()) == int(best_global)
        assert np.array_equal(GF.project_global_first(p, lo, hi, limit)[0], p)
        count += 1
    result = dict(length=length, gc_range=[lo, hi], max_run=limit,
                  checked_inputs=count, enumerated_feasible_outputs=len(allowed))
    print(json.dumps(result), flush=True)
    return result

def main():
    start = time.monotonic()
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in SOURCES.items()}
    cases = []
    for length in range(1, 7):
        lo, hi = int(np.ceil(.4*length)), int(np.floor(.6*length))
        if lo > hi:  # The 40--60% window has no integer count at L=1 or L=3.
            lo, hi = length // 2, (length + 1) // 2
        cases.append(exhaustive_case(length, lo, hi, 3))
    for lo, hi, limit in [(0, 0, 1), (5, 5, 2), (2, 3, 1), (0, 5, 2)]:
        cases.append(exhaustive_case(5, lo, hi, limit, stride=4))
    rng = np.random.default_rng(20261030)
    inputs = np.concatenate([rng.integers(0, 4, (192, 15), dtype=np.int8),
                             np.full((1, 15), 0, dtype=np.int8),
                             np.full((1, 15), 1, dtype=np.int8),
                             np.full((1, 15), 2, dtype=np.int8),
                             np.full((1, 15), 3, dtype=np.int8)])
    saved = inputs.copy()
    projected = GF.gf_batch_project_to_valid(inputs)
    old = BC.batch_project_to_valid(inputs, progress=False)
    output = projected['projected_codes']
    assert np.array_equal(inputs, saved), 'input mutation'
    assert all(valid_independent(c, 6, 9, 3) for c in output)
    assert np.array_equal(projected['edit_distances'], old['edit_distances'])
    assert ((output[:, :3] != inputs[:, :3]).sum(1) >=
            (old['projected_codes'][:, :3] != inputs[:, :3]).sum(1)).all()
    assert np.array_equal(GF.gf_batch_project_to_valid(output)['projected_codes'], output)
    assert np.array_equal(GF.gf_batch_project_to_valid(inputs[::-1])['projected_codes'], output[::-1])
    for key, path in SOURCES.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[key], 'source changed during audit'
    report = dict(status='PASS', sources={key: str(path) for key, path in SOURCES.items()},
                  sha256=hashes, exhaustive_cases=cases,
                  exhaustive_inputs=sum(c['checked_inputs'] for c in cases),
                  default_15mer_inputs=len(inputs),
                  default_checks=['independent constraint validity', 'same minimum Hamming as original DP',
                                  'at least as many global edits', 'idempotent', 'batch order invariant',
                                  'input unchanged'], elapsed_seconds=time.monotonic()-start)
    Path('/tmp/gdna_bio_projection_audit_20261030.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()
