"""V1 smoke input probe (decision_d1_completed_v1_conditional_20261105 section 3B). Observation only, around an UNCHANGED entry and trainer:
  smoke_probe.py --expect clean|aug0 --out probe.json -- <entry.py> --route ... -- train_siglip2.py <args...>
Wraps SigLIP2SemanticOTModel.forward (the postbio_score.py precedent) and DataLoader.__iter__ (passes each batch through and keeps a reference).
On every train-mode forward it counts; on the first train batch it compares the actual model kwargs with the batch's clean, aug0 and aug1 tensors.
It never calls the model, draws no random number and writes no codebook state. It only records what it saw; the verdict is summarize_v1.py --check-smoke."""
import atexit, hashlib, json, os, runpy, sys
import torch

WT = "/home/yschoi/gdna_textdiag"
KEYS = {"clean": ("cached_visual_tokens_raw", "cached_visual_global"), "aug0": ("cached_visual_tokens_aug0", "cached_visual_global_aug0"), "aug1": ("cached_visual_tokens_aug1", "cached_visual_global_aug1")}


def fp(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()[:16]


def rng_state():
    s = [fp(torch.get_rng_state())]
    if torch.cuda.is_available():
        s.append(fp(torch.cuda.get_rng_state()))
    return s


class Probe:
    def __init__(self, out, expect):
        self.out, self.expect = out, expect; self.batch = None; self.new_batch = False
        self.train_forwards = self.train_batches = self.eval_forwards = 0; self.per_batch = []; self.batch_fp = []
        self.first = {"forwards": []}; self.rng_ok = True; self.revive = []

    def on_batch(self, b):
        self.batch = b; self.new_batch = True

    def on_forward(self, model, kw):
        if not model.training:
            self.eval_forwards += 1; return
        b = self.batch
        assert isinstance(b, dict) and all(k in b for ks in KEYS.values() for k in ks), "train forward without a cached paired-view batch"
        if self.new_batch:
            self.new_batch = False; self.train_batches += 1; self.per_batch.append(0); self.batch_fp.append(fp(b[KEYS["clean"][1]]))
            if self.train_batches == 2:
                self.revive.append(self._rev(model)); self.dump()
        self.per_batch[-1] += 1; self.train_forwards += 1
        if self.train_batches == 1:
            r0 = rng_state(); self.revive.append(self._rev(model))
            tk, gl = kw["cached_visual_tokens_raw"].detach().cpu(), kw["cached_visual_global"].detach().cpu()
            self.first["forwards"].append({"eq": {v: {"tokens": torch.equal(tk, b[ks[0]]), "global": torch.equal(gl, b[ks[1]])} for v, ks in KEYS.items()},
                                           "tokens_shape": list(tk.shape), "global_shape": list(gl.shape), "pixel_values_none": kw.get("pixel_values") is None})
            if "rows" not in self.first:
                ne = lambda x, y: int((b[x] != b[y]).reshape(b[x].shape[0], -1).any(1).sum())
                self.first.update(rows=int(b[KEYS["clean"][0]].shape[0]), rows_clean_ne_aug0={"tokens": ne(KEYS["clean"][0], KEYS["aug0"][0]), "global": ne(KEYS["clean"][1], KEYS["aug0"][1])},
                                  rows_clean_ne_aug1={"tokens": ne(KEYS["clean"][0], KEYS["aug1"][0]), "global": ne(KEYS["clean"][1], KEYS["aug1"][1])},
                                  rows_aug0_ne_aug1={"tokens": ne(KEYS["aug0"][0], KEYS["aug1"][0]), "global": ne(KEYS["aug0"][1], KEYS["aug1"][1])},
                                  fingerprints={v: {"tokens": fp(b[ks[0]]), "global": fp(b[ks[1]])} for v, ks in KEYS.items()}, batch_keys=sorted(b))
            self.rng_ok = self.rng_ok and rng_state() == r0

    @staticmethod
    def _rev(model):
        q = getattr(model, "quantizer", None); r = getattr(q, "_revive_step", None)
        return None if r is None else int(r.item())

    def dump(self):
        d = {"expect": self.expect, "first_batch": self.first, "train_forwards": self.train_forwards, "train_batches": self.train_batches, "eval_forwards": self.eval_forwards,
             "forwards_per_batch_set": sorted(set(self.per_batch)), "train_batch_fp": self.batch_fp, "revive_step_before_f1_f2_and_next_batch": self.revive, "rng_unchanged_by_probe": self.rng_ok}
        tmp = self.out + ".tmp"; json.dump(d, open(tmp, "w"), indent=0); os.replace(tmp, self.out)


def install(cls, probe):
    from torch.utils.data import DataLoader
    of, oi = cls.forward, DataLoader.__iter__

    def forward(self, *a, **k):
        probe.on_forward(self, k)
        return of(self, *a, **k)

    def _iter(self):
        it = oi(self)                      # same eager construction and RNG draw as the unwrapped call

        def gen():
            for b in it:
                probe.on_batch(b)
                yield b
        return gen()
    cls.forward = forward; DataLoader.__iter__ = _iter

    def uninstall():
        cls.forward = of; DataLoader.__iter__ = oi
    return uninstall


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a[0] == "--expect" and a[1] in ("clean", "aug0") and a[2] == "--out" and a[4] == "--", "usage: see docstring"
    expect, out, rest = a[1], a[3], a[5:]
    assert os.path.basename(rest[0]) in ("v1_entry.py", "storage_entry.py") and (os.path.basename(rest[0]) == "v1_entry.py") == (expect == "clean"), rest[0]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sys.path.insert(0, WT)
    import model_siglip2                                     # same module object the trainer imports by name
    p = Probe(out, expect); install(model_siglip2.SigLIP2SemanticOTModel, p); atexit.register(p.dump)
    sys.argv = rest
    runpy.run_path(rest[0], run_name="__main__")
