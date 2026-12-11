"""Addendum PB-NEAR (2026-10-31): element sharing as a function of the base-Hamming distance between two images' slot codons, on the adopted
global-first DNA. Runs the unchanged precheck/global_stratified.py (pair rules, rows, captions) with (1) the deployed bases replaced by their
global-first projection (as postbio_score.py --mode BIOG) and captured in forward order, and (2) the reader extended at the codon-level lexical
reading: per slot m and d in {0,1,2,3}, pairs n_d, sharing pairs s_d, P(share|d), lift_d = P(share|d)/P(share), P(d|share), P(d); all pairs and
the global-codeword-differs stratum. Usage: codon_distance_sharing.py --dist_out D.json -- <global_stratified args (incl. --out)>"""
import json, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, HERE); sys.path.insert(0, TD); sys.path.insert(0, os.path.join(TD, "precheck"))
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
import model_siglip2 as MS                                    # noqa: E402
from slot_aware_projection import batch_global_first          # noqa: E402
assert MS.__file__.startswith(WT + "/"), MS.__file__
argv = sys.argv[1:]
assert argv[:1] == ["--dist_out"] and argv[2:3] == ["--"], "usage: codon_distance_sharing.py --dist_out D.json -- <global_stratified args>"
DIST_OUT, GS_ARGS = argv[1], argv[3:]
LOCAL = []
_orig = MS.SigLIP2SemanticOTModel.forward


def _forward(self, *a, **kw):
    out = _orig(self, *a, **kw)
    if self.training or kw.get("cached_text_part_raw") is not None or out.get("base_indices_per_codebook") is None:
        return out
    bpc = out["base_indices_per_codebook"]; B, M, Lc = bpc.shape; assert (M, Lc) == (5, 3)
    raw = out["base_indices"].detach().cpu().numpy().astype(np.int8)
    proj = torch.from_numpy(batch_global_first(raw).astype(np.int64)).to(device=bpc.device)
    out = dict(out); out["base_indices"] = proj.to(out["base_indices"].dtype); out["base_indices_per_codebook"] = proj.reshape(B, M, Lc).to(bpc.dtype)
    LOCAL.append(proj.reshape(B, M, Lc)[:, 1:].cpu())
    return out


MS.SigLIP2SemanticOTModel.forward = _forward      # patched BEFORE global_stratified wraps forward, so its capture sees the projected output
import global_stratified as GS                    # noqa: E402  (sets a3_v2.Reader = SReader)
A = GS.A
RES = {}


class DReader(GS.SReader):
    lexical_calls = 0

    def reading(self, same_list, rules, rule_name):
        if rule_name == "lexical":
            DReader.lexical_calls += 1
            if DReader.lexical_calls == 2:          # codeword level = 1st lexical call, codon level = 2nd
                self._distance(rules)
        return super().reading(same_list, rules, rule_name)

    def _distance(self, rules):
        bases = torch.cat(LOCAL); N = bases.shape[0]
        assert N == self.iu.shape[0], (N, self.iu.shape)
        g = torch.cat(GS._GLOB); assert g.shape[0] == N
        strata = {"all_pairs": self.iu, "global_differs": (g[:, None] != g[None, :]) & self.iu}
        for m in range(bases.shape[1]):
            ax = A.AXES[m + 1]; b = bases[:, m]                                   # [N, 3]
            dist = (b[:, None, :] != b[None, :, :]).sum(-1)                       # [N, N] 0..3
            share = rules[ax]["lexical"]
            RES[ax] = {}
            for sn, st in strata.items():
                tot = int(st.sum()); sh = int((share & st).sum()); p = sh / max(tot, 1)
                r = {"pairs": tot, "share_pairs": sh, "p_share": p, "by_distance": {}}
                for d in range(4):
                    md = (dist == d) & st; n = int(md.sum()); s = int((share & md).sum())
                    r["by_distance"][d] = {"n": n, "share": s, "p_share_given_d": (s / n) if n else None,
                                           "lift": ((s / n) / p) if (n and p) else None,
                                           "p_d_given_share": (s / sh) if sh else None, "p_d": n / max(tot, 1)}
                RES[ax][sn] = r


A.Reader = DReader
sys.argv = [os.path.join(TD, "precheck", "global_stratified.py")] + GS_ARGS
GS.main()
assert RES, "the codon-level reading was never reached"
json.dump({"rows": int(torch.cat(LOCAL).shape[0]), "projection": "global_first_v1", "per_axis": RES}, open(DIST_OUT, "w"), indent=1)
print("[near] written", DIST_OUT, {ax: [round(v["all_pairs"]["by_distance"][d]["lift"] or 0, 2) for d in range(4)] for ax, v in RES.items()}, flush=True)
