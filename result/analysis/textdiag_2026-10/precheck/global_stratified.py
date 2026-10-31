"""K1' pre-check 2 — global-stratified codon S (no training, CPU; user approval 2026-10-10).

Each local codon head reads `own codeword + sigmoid(alpha_m) * global codeword` (gate ~.99 after training). Two images that
share an axis element often share the global codeword too, and that identical addition can make their local codons match
regardless of the slot's own content. This wrapper runs the UNCHANGED A3 v2 scorer (optionally with the S2 or scene axis
tables, `--axes s2|scene`) and, from the same deployment forward, keeps each image's global codeword. For the lexical rule
at the codeword and codon level it adds a reading restricted to pairs whose global codewords DIFFER (numerator AND
baseline restricted to that stratum), a stricter reading on the half of pairs whose global codewords are least alike (codebook-0 cosine below its median over all pairs; the gate adds the codeword VECTOR, so similar codewords also push codons together), the share of rule pairs that share the global codeword, and a positive control:
slot 1's code replaced by (global codeword mod 64) — the stratified reading must remove most of the slot-1 / primary-axis
R that this copy creates. Unstratified values must equal the values recorded earlier for the same run (bit-identical
point estimates; the bootstrap size only changes the interval). Usage: global_stratified.py --axes plain|s2|scene <a3_v2 args>
"""
import os, sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, TD)
sys.path.insert(0, os.path.join(TD, "stageS2")); sys.path.insert(0, os.path.join(TD, "stageS2r"))
import torch  # noqa: E402
import model_siglip2 as MS  # noqa: E402  (the same module object a3_v2.main() imports)
import a3_v2 as A  # noqa: E402

_GLOB = []
_CB0 = []   # the global codebook (codebook 0) of the scored model, captured once from the deployment forward
_orig_forward = MS.SigLIP2SemanticOTModel.forward


def _forward(self, *args, **kw):
    o = _orig_forward(self, *args, **kw)
    if (not self.training) and kw.get("cached_text_part_raw") is None and "codebook_indices" in o:
        _GLOB.append(o["codebook_indices"][:, 0].detach().cpu().long())
        if not _CB0:
            _CB0.append(self.quantizer.codebooks[0].detach().cpu().float())
    return o


MS.SigLIP2SemanticOTModel.forward = _forward


class SReader(A.Reader):
    calls = 0

    def _strat_lifts(self, same_list, mask, stratum):
        m = (mask & stratum & self.iu).float()
        n_pairs = A.quad(self.W, m)
        if float(n_pairs[0]) < 5:
            return None, 0
        nb = A.quad(self.W, (stratum & self.iu).float())
        out = []
        for s in same_list:
            p = A.quad(self.W, (s & mask & stratum & self.iu).float()) / n_pairs.clamp_min(1)
            b = A.quad(self.W, (s & stratum & self.iu).float()) / nb.clamp_min(1)
            out.append(p / b.clamp_min(1e-9))
        return torch.stack(out, 1), int(n_pairs[0])

    def _strat_reading(self, same_list, rules, rule_name, stratum):
        M = len(same_list); out = {"per_axis": {}, "S": None}; Rs = []
        for m in range(M):
            ax = A.AXES[m + 1]
            L, n = self._strat_lifts(same_list, rules[ax][rule_name], stratum)
            if L is None:
                out["per_axis"][ax] = None; continue
            others = torch.stack([L[:, k] for k in range(M) if k != m], 1).mean(1)
            R = torch.log(L[:, m].clamp_min(1e-9) / others.clamp_min(1e-9))
            out["per_axis"][ax] = {"pairs": n, "lift_own": round(float(L[0, m]), 3), "lift_other_mean": round(float(others[0]), 3),
                                   "R": round(float(R[0]), 4),
                                   "R_ci95": [round(float(torch.quantile(R[1:], .025)), 4), round(float(torch.quantile(R[1:], .975)), 4)]}
            Rs.append(R)
        if Rs:
            S = torch.stack(Rs, 1).mean(1)
            out["S"] = {"value": round(float(S[0]), 4), "axes": len(Rs),
                        "ci95": [round(float(torch.quantile(S[1:], .025)), 4), round(float(torch.quantile(S[1:], .975)), 4)]}
        return out

    def reading(self, same_list, rules, rule_name):
        out = super().reading(same_list, rules, rule_name)
        if rule_name != "lexical":
            return out
        SReader.calls += 1
        if SReader.calls > 2:            # 1 = codeword level, 2 = codon level; later calls are a3_v2's calibration
            return out
        g = torch.cat(_GLOB)
        assert g.shape[0] == self.iu.shape[0], (g.shape, self.iu.shape)
        diff = g[:, None] != g[None, :]
        out["global_differs"] = self._strat_reading(same_list, rules, rule_name, diff)
        out["share_rule_pairs_same_global"] = {
            A.AXES[m + 1]: round(float((rules[A.AXES[m + 1]][rule_name] & ~diff & self.iu).sum()) /
                                 max(1.0, float((rules[A.AXES[m + 1]][rule_name] & self.iu).sum())), 4) for m in range(len(same_list))}
        out["share_all_pairs_same_global"] = round(float((~diff & self.iu).sum()) / float(self.iu.sum()), 5)
        cb = torch.nn.functional.normalize(_CB0[0], dim=-1)[g]                 # [N, D] each image's global codeword
        gsim = cb @ cb.t()
        thr = torch.quantile(gsim[self.iu], .5)
        dissim = gsim < thr                                                    # the half of pairs with the least alike global codewords
        out["global_dissimilar_half"] = self._strat_reading(same_list, rules, rule_name, dissim)
        out["global_dissimilar_threshold_cos"] = round(float(thr), 4)
        gm = g % 64
        fake = [gm[:, None] == gm[None, :]] + list(same_list[1:])
        out["control_slot1_copies_global"] = {"plain": super().reading(fake, rules, rule_name),
                                              "global_differs": self._strat_reading(fake, rules, rule_name, diff),
                                              "global_dissimilar_half": self._strat_reading(fake, rules, rule_name, dissim)}
        return out


A.Reader = SReader


def main():
    argv = sys.argv
    if "--axes" not in argv:
        raise SystemExit("--axes plain|s2|scene|s2c|s2l|v6c|v6o is required")
    k = argv.index("--axes"); mode = argv[k + 1]; del argv[k:k + 2]
    if mode == "plain":
        A.main()
    elif mode == "s2":
        import a3_v2_s2 as W
        W.main()
    elif mode == "scene":
        import a3_v2_scene as W
        W.main()
    elif mode == "s2c":                     # addendum P (2026-10-20): slot 2 = C_condition
        import a3_v2_s2c as W
        W.main()
    elif mode == "s2l":                     # addendum P (2026-10-20): slot 2 = C_other_things
        import a3_v2_s2l as W
        W.main()
    elif mode == "v6c":                     # stageV6 (2026-10-22): axes_v6 caches, NUS / Flickr (slot 3 = C_action)
        import a3_v2_v6c as W
        W.main()
    elif mode == "v6o":                     # stageV6 (2026-10-22): axes_v6 COCO caches, slot 2 = one object (C1 / C2)
        import a3_v2_v6o as W
        W.main()
    else:
        raise SystemExit(f"unknown --axes {mode}")


if __name__ == "__main__":
    main()
