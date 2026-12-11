"""stageED0/ed0_ties.py -- supplement for the 6 primary states (s42, P and L): per local slot, on route B (fixed bank, freeze, view 1,
no_grad; the same route_b / seeds / batches as ed0.py): non-finite and zero-norm image / text tokens, exact and near ties of the
cosine top-1 / top-2 and of the Euclidean top-1 / top-2 over the active support, and a reproduction of ed0.py's k_img_all /
k_txt_valid (must be equal). Adds no decision variable. Usage: ed0_ties.py --ckpt_dir D --epoch E --batches F --ref OUT_ed0.json --out O"""
import argparse, json, os, sys
import torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ed0
W = ed0.W

def top2(x, a, largest):
    fill = float("-inf") if largest else float("inf")
    v = torch.where(a.unsqueeze(0), x, torch.full_like(x, fill)).topk(2, dim=-1, largest=largest).values
    return (v[:, 0] - v[:, 1]).abs(), v[:, 0].abs()

def main():
    ap = argparse.ArgumentParser()
    for k in ("ckpt_dir", "batches", "ref", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--epoch", type=int, required=True)
    a = ap.parse_args()
    assert not os.path.lexists(a.out)
    ref = json.load(open(a.ref))
    args = W.load_args(os.path.abspath(a.ckpt_dir)); ed0.check_args(args)
    bat = json.load(open(a.batches)); tr, _, _, _ = W.build_trainset(args)
    mp = os.path.join(a.ckpt_dir, "model_state_dict.pth")
    assert ed0.sha256(mp) == ref["model_sha256"]
    pristine = W.pristine_model(args, mp)
    acc = {}
    for b in ref["batch_ids"]:
        rows = bat["trainset_index_batches"][b]; W.assert_rows_opt(tr, rows, args)
        f1, f2, ck = W.trainer_inputs(W.collate(tr, rows), pristine)
        out, bank, act, crit, g3 = ed0.route_b(pristine, args, a.epoch, f1, 1000 + b)
        assert not g3["quantizer_buffers_changed"] and g3["bank_equals_pristine"]
        ht = f1.get("cached_has_text"); has_text = torch.ones(len(rows), dtype=torch.bool) if ht is None else ht.bool().reshape(-1)
        zv, zt, cb = out["semantic_visual_tokens"].double(), out["text_part_tokens"].double(), bank.double()
        for m in range(1, zv.shape[1]):
            am = act[m].bool(); d = acc.setdefault(str(m), {k: 0 for k in (
                "nonfinite_img", "nonfinite_txt", "zero_norm_img", "zero_norm_txt", "cos_tie_exact_img", "cos_tie_exact_txt",
                "cos_near_tie_img", "cos_near_tie_txt", "euc_tie_exact_img", "euc_tie_exact_txt", "euc_near_tie_img",
                "euc_near_tie_txt", "k_img_all", "k_txt_valid")})
            for side, z, mask in (("img", zv[:, m], torch.ones_like(has_text)), ("txt", zt[:, m], has_text)):
                nf = ~torch.isfinite(z).all(-1); zn = z.norm(dim=-1) < 1e-12
                d["nonfinite_" + side] += int((nf & mask).sum()); d["zero_norm_" + side] += int((zn & mask).sum())
                c = F.normalize(z, dim=-1) @ F.normalize(cb[m], dim=-1).T
                gap, _ = top2(c, am, True)
                e = ((z.unsqueeze(1) - cb[m].unsqueeze(0)) ** 2).sum(-1)
                egap, emag = top2(e, am, False)
                d["cos_tie_exact_" + side] += int(((gap == 0) & mask).sum())
                d["cos_near_tie_" + side] += int(((gap < 1e-6) & mask).sum())
                d["euc_tie_exact_" + side] += int(((egap == 0) & mask).sum())
                d["euc_near_tie_" + side] += int(((egap < 1e-9 * emag.clamp_min(1.0)) & mask).sum())
            cos_v = torch.where(am.unsqueeze(0), F.normalize(zv[:, m], dim=-1) @ F.normalize(cb[m], dim=-1).T, torch.tensor(float("-inf"), dtype=torch.float64)).argmax(-1)
            cos_t = torch.where(am.unsqueeze(0), F.normalize(zt[:, m], dim=-1) @ F.normalize(cb[m], dim=-1).T, torch.tensor(float("-inf"), dtype=torch.float64)).argmax(-1)
            d["k_img_all"] += int((cos_v != out["codebook_indices"][:, m]).sum())
            d["k_txt_valid"] += int(((cos_t != out["text_codebook_indices"][:, m]) & has_text).sum())
    rep = {m: (acc[m]["k_img_all"] == ref["route_B"][m]["k_img_all"] and acc[m]["k_txt_valid"] == ref["route_B"][m]["k_txt_valid"]) for m in acc}
    res = {"ckpt_dir": os.path.abspath(a.ckpt_dir), "epoch": a.epoch, "tool_sha256": ed0.sha256(__file__),
           "ed0_sha256": ed0.sha256(ed0.__file__), "ref": os.path.abspath(a.ref), "slots": acc, "reproduces_ed0_counts": rep}
    W.dump_json(res, a.out)
    print(json.dumps(rep))
    if not all(rep.values()):
        raise SystemExit(6)

if __name__ == "__main__":
    main()
