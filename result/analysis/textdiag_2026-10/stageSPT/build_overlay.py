"""Build stageSPT/overlay/loss_siglip2.py from the worktree file (2026-11-08). Exact-match hunks; each anchor must occur exactly once; the source digest is asserted. The worktree file is not edited.
Hunk 1: a module-level counter of which form ran. Hunk 2: in the axis_soft branch the visual logits use the tau_ij of the instance branch when use_dyn holds. Target, masks and the queue line stay as they are."""
import hashlib, os
WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay")
LO = "cc99c367d7715161bace6c71ed8e531a548bc240e8286809dd7a711b54cc1b99"
ANCHOR_C = "class DNACodonHashLoss(nn.Module):\n"
H1 = (ANCHOR_C, "SPT_COUNTS = {\"dyn\": 0, \"static\": 0}   # (SPT overlay, 2026-11-08) local soft-target terms by temperature form\n\n\n" + ANCHOR_C)
H2 = ("                v_logit = (sim_raw.float() / T).masked_fill(eye_ax, -1e9)\n",
      "                if use_dyn:   # (SPT overlay) the tau_ij of the instance branch below; m > 0 here, so skip_global does not apply\n"
      "                    _t_m_n = F.normalize(text_part_raw[:, m, :].float(), dim=-1)\n"
      "                    _tau_ij = T * (1.0 + alpha * (_t_m_n @ _t_m_n.T).clamp(-1.0, 1.0).repeat(2, 2)).clamp_min(1e-4)\n"
      "                    v_logit = (sim_raw.float() / _tau_ij).masked_fill(eye_ax, -1e9)\n"
      "                    SPT_COUNTS[\"dyn\"] += 1\n"
      "                else:\n"
      "                    v_logit = (sim_raw.float() / T).masked_fill(eye_ax, -1e9)\n"
      "                    SPT_COUNTS[\"static\"] += 1\n")


def build(src):
    for a, b in (H1, H2):
        assert src.count(a) == 1, ("anchor not unique / missing", a[:70]); src = src.replace(a, b)
    return src


if __name__ == "__main__":
    src = open(os.path.join(WT, "loss_siglip2.py")).read(); assert hashlib.sha256(src.encode()).hexdigest() == LO, "worktree loss_siglip2.py changed"
    new = build(src); os.makedirs(OVL, exist_ok=True); compile(new, "loss_siglip2.py", "exec")
    open(os.path.join(OVL, "loss_siglip2.py"), "w").write(new); print(hashlib.sha256(new.encode()).hexdigest())
