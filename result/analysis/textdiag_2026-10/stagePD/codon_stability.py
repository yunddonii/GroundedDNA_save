"""Stage PD addendum K readout: the codeword-only codon map at every epoch checkpoint of one run.

Per checkpoint and codebook: distinct codons among the active codewords (codeword-only decode, the head's own greedy path), the
share of codewords whose codon changed since the previous checkpoint (same codeword index), per-position base entropy and the
mutual information between positions (bits), and the global gate value (None when the gate is disabled). CPU is enough.
Usage: codon_stability.py --result_dir RUN --out OUT.json
"""
import argparse, collections, json, math, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import torch                                                # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules FIRST
from slot_role_probe import parse_args_txt                  # noqa: E402

assert MS.__file__.startswith(WT + "/"), MS.__file__


def H(c):
    n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args).eval()
    eds = sorted(d for d in os.listdir(os.path.join(a.result_dir, "epoch_ckpt")) if d.startswith("e") and len(d) == 4)
    out = {"result_dir": a.result_dir, "structure": getattr(model, "codon_head_structure", "shared"),
           "gate_disabled": bool(model.disable_global_gate), "epochs": {}}
    prev = None
    for ed in eds:
        res = model.load_state_dict(torch.load(os.path.join(a.result_dir, "epoch_ckpt", ed, "model_state_dict.pth"), map_location="cpu",
                                               weights_only=False), strict=False)
        assert all("backbone." in k for k in res.missing_keys), [k for k in res.missing_keys if "backbone." not in k][:5]
        cb = model.quantizer.get_effective_codebooks().detach(); act = model.quantizer.get_effective_active_mask().detach()
        codes = []
        with torch.no_grad():
            for m in range(cb.shape[0]):
                codes.append([tuple(r) for r in model.codon_heads[m].decode_codeword(cb[m]).argmax(-1).tolist()])
        per = []
        for m, cm in enumerate(codes):
            ks = [k for k in range(len(cm)) if bool(act[m, k])]
            pos = [collections.Counter(cm[k][p] for k in ks) for p in range(3)]
            hp = [H(c) for c in pos]
            mi = [hp[x] + hp[y] - H(collections.Counter((cm[k][x], cm[k][y]) for k in ks)) for x, y in ((0, 1), (0, 2), (1, 2))]
            ch = None if prev is None else sum(cm[k] != prev[m][k] for k in ks) / max(len(ks), 1)
            per.append({"distinct": len({cm[k] for k in ks}), "active": len(ks), "changed_vs_prev": ch, "H_pos": hp, "MI_pairs": mi})
        gate = None if model.disable_global_gate else torch.sigmoid(model.global_gate_logits.detach()).tolist()
        out["epochs"][int(ed[1:])] = {"per_codebook": per, "gate": gate}
        prev = codes
        print(ed, "distinct", [p["distinct"] for p in per], "changed", [None if p["changed_vs_prev"] is None else round(p["changed_vs_prev"], 3) for p in per],
              "gate", None if gate is None else round(sum(gate) / len(gate), 4), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
