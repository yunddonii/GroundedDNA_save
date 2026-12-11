"""U2S mutation battery (2026-11-14): each mutant disables one whole condition in a COPY of the sources (never the worktree).
Usage: mutants.py NAME COPY_DIR   -> applies mutant NAME in COPY_DIR (exact-once replacement)."""
import sys
M = {
 "M1_vq_reads_raw": ("loss_siglip2.py", '        if self.u2_sphere_local:\n            z_vq = outputs.get("quantizer_input")', '        if False:\n            z_vq = outputs.get("quantizer_input")'),
 "M2_xmodal_reads_raw": ("loss_siglip2.py", '            if self.u2_sphere_local:\n                # (2026-11-14, U2S) both directions', '            if False:\n                # (2026-11-14, U2S) both directions'),
 "M3_text_not_projected": ("model_siglip2.py", '        if self.quantizer.sphere_local:\n            # (2026-11-14, U2S) the text quantiser', '        if False:\n            # (2026-11-14, U2S) the text quantiser'),
 "M4_image_not_projected": ("model_siglip2.py", '        if self.quantizer.sphere_local:\n            # (2026-11-14, U2S) the quantiser consumes', '        if False:\n            # (2026-11-14, U2S) the quantiser consumes'),
 "M5_bank_scale_missing": ("model_siglip2.py", '        return banks * self.rigid_scale if self.sphere_local else banks', '        return banks'),
 "M6_slot0_projected": ("model_siglip2.py", '        return torch.cat([tokens[:, :1, :], u], dim=1)\n', '        return tokens * (self.rigid_scale / tokens.norm(dim=-1, keepdim=True).clamp_min(self.SPHERE_EPS))\n'),
 "M7_projection_detached": ("model_siglip2.py", '        loc = tokens[:, 1:, :]\n        u = loc * (self.rigid_scale', '        loc = tokens[:, 1:, :].detach()\n        u = loc * (self.rigid_scale'),
 "M8_xmodal_text_side_raw": ("loss_siglip2.py", '                    t_v = outputs.get("codeword_text_tokens")\n', '                    t_v = outputs.get("text_part_tokens")\n'),
 "M9_validator_allows_sphere_without_npz": ("train_siglip2.py", '        if sphere:\n            raise ValueError("--u2_sphere_local needs --u2_local_codebook_npz")', '        if False:\n            raise ValueError("--u2_sphere_local needs --u2_local_codebook_npz")'),
 "M10_no_epsilon": ("model_siglip2.py", 'loc.norm(dim=-1, keepdim=True).clamp_min(self.SPHERE_EPS))\n        return torch.cat', 'loc.norm(dim=-1, keepdim=True))\n        return torch.cat'),
}
if __name__ == "__main__":
    name, d = sys.argv[1], sys.argv[2]
    if name == "LIST":
        print(" ".join(M)); sys.exit(0)
    f, a, b = M[name]; p = f"{d}/{f}"; s = open(p).read()
    assert s.count(a) == 1, (name, s.count(a)); open(p, "w").write(s.replace(a, b)); print("applied", name)
