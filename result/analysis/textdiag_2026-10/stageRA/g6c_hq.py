"""Addendum G6c (2026-11-01): the HQ r1.1 assignment metric on frozen v6 base tokens, with the model's own codon heads.
  build:  g6c_hq.py build --alpha A --result_dir E --caption_file C --slot2_field F --out FIT.pt     (opt_train rows only)
  score:  g6c_hq.py score --fit FIT.pt|--current [--merge_out M.json] -- postbio_score.py --mode BIOG -- <scorer.py> <args>
Metric (local slots m = 1..4): d(z, k) = ||u(z) - u(c_k)||^2 / D + alpha^2 ||w(z) - w(c_k)||^2 / V; u, w = per-dimension standardisation with the mean
and population std of the slot's active centres (floor max(std, .01 x median std, 1e-6)); s(x)_v = cos(x, a_v); anchors a_v = the caption pipeline
(model._local_raw_to_anchor_tokens) on the frozen CLIP text feature of each vocabulary word, encoded bare like the caption phrases. alpha 0 skips the
word block. Fit: 10 fixed mean-update steps from the trained codewords (empty cell keeps its centre; not a Lloyd algorithm, no monotonicity claim).
Score: a patched quantizer forward assigns every local token to the fitted centres with the same metric and returns them as the quantized tokens, so
the model's codon heads make the codons; the global slot keeps the model's own assignment. --current = no patch (control); --merge_out records
codewords per codon on the pre-projection codes."""
import json, os, runpy, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TD, "stagePD")); sys.path.insert(0, HERE)
import numpy as np, torch                                    # noqa: E402
import codon_word_decoding as CWD                            # noqa: E402  (worktree model module first)
MS = CWD.MS
ITERS = 10


def _stats(X):
    mu = X.mean(0); sd = X.std(0, unbiased=False)
    sd = torch.maximum(sd, torch.maximum(0.01 * sd.median(), torch.tensor(1e-6, dtype=sd.dtype)))
    return mu, sd


def hq_assign(z, C, A, alpha):
    """z [N, D], C [K, D] active centres, A [V, D] anchors or None; returns indices into C. Raises on non-finite values."""
    mu, sd = _stats(C); dv = torch.cdist((z - mu) / sd, (C - mu) / sd) ** 2 / z.shape[1]
    if alpha > 0:
        An = torch.nn.functional.normalize(A, dim=-1)
        sz = torch.nn.functional.normalize(z, dim=-1) @ An.T; sc = torch.nn.functional.normalize(C, dim=-1) @ An.T
        nu, sg = _stats(sc); dw = torch.cdist((sz - nu) / sg, (sc - nu) / sg) ** 2 / A.shape[0]
        dv = dv + alpha ** 2 * dw
    if not torch.isfinite(dv).all():
        raise FloatingPointError("non-finite HQ distance")
    return dv.argmin(1)


def load_model(rd):
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    ck = os.path.join(rd, "model_state_dict.pth"); model = MS.SigLIP2SemanticOTModel(args)
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    return args, model


def word_features(words, cache):
    from models.pretrained_backbone import coerce_pooled_to_tensor
    from models.pretrained_backbone_clip import CLIPBackbone
    from dna_utils import build_clip_text_tokenizer
    meta = json.load(open(os.path.join(cache, "meta.json")))
    bb = CLIPBackbone(meta["backbone"]).eval(); tok = build_clip_text_tokenizer(meta["tokenizer"])
    with torch.no_grad():
        enc = tok(words, padding="max_length", truncation=True, max_length=int(meta["text_max_length"]), return_tensors="pt", return_attention_mask=True)
        f = coerce_pooled_to_tensor(bb.model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]))
    return f.float()


def build(a):
    CWD.AXES[1] = a["slot2_field"]; CWD.AXES[2] = "C_action"
    args, model = load_model(a["result_dir"]); cache = args.siglip2_feature_cache_dir
    opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
    tr, _, _ = CWD.DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"), train_transform=None,
                                   test_transform=None, load_train=True, load_database=False, load_test=False, return_index=True,
                                   qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    rows = np.asarray(tr._feat_cache_rows); image_ids = json.load(open(os.path.join(cache, "image_ids.json")))
    captions = {}
    for line in open(a["caption_file"]):
        r = json.loads(line); captions[str(r["image_id"])] = r.get("descriptions") or r.get("codebook_texts") or {}
    idx = [i for i in range(len(tr)) if int(rows[i]) in opt and str(image_ids[int(rows[i])]) in captions]
    Z = []; q = model.quantizer; orig = q.forward
    q.forward = lambda x: (Z.append(x.detach().float().cpu()), orig(x))[1]          # the quantizer's actual input
    with torch.no_grad():
        for s0 in range(0, len(idx), 64):
            b = [tr[i] for i in idx[s0:s0 + 64]]
            model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                  cached_visual_tokens_raw=torch.stack([x["cached_visual_tokens_raw"] for x in b]),
                  cached_visual_global=torch.stack([x["cached_visual_global"] for x in b]), cached_text_part_raw=None, cached_has_text=None)
    q.forward = orig; Z = torch.cat(Z); assert Z.shape[0] == len(idx) and Z.shape[1] == 5, Z.shape
    caps = [captions[str(image_ids[int(rows[i])])] for i in idx]; vocab = CWD.distinctive_vocab(caps)
    CB = q.get_effective_codebooks().detach().float(); AM = q.get_effective_active_mask().detach()
    fit = {"alpha": float(a["alpha"]), "vocab": {}, "slots": {}, "n_fit_rows": len(idx)}
    for m in range(1, 5):
        ax = CWD.AXES[m - 1]; words = vocab[ax]; fit["vocab"][m] = words
        A = None
        if a["alpha"] > 0:
            raw = word_features(words, cache)                                          # [V, 512]
            with torch.no_grad():
                A = model._local_raw_to_anchor_tokens(raw.unsqueeze(1).expand(-1, 4, -1).contiguous())[:, m - 1, :].float()
        act = torch.nonzero(AM[m]).flatten()
        if len(act) == 0:
            raise RuntimeError(f"slot {m}: no active codeword")
        C = CB[m, act].clone(); z = Z[:, m]; fb = 0; empty = 0
        for _ in range(ITERS):
            if len(act) == 1:
                lab = torch.zeros(len(z), dtype=torch.long); fb += 1
            else:
                lab = hq_assign(z, C, A, a["alpha"])
            for k in range(len(act)):
                sel = lab == k
                if sel.any():
                    C[k] = z[sel].mean(0)
                else:
                    empty += 1
        lab = hq_assign(z, C, A, a["alpha"]) if len(act) > 1 else torch.zeros(len(z), dtype=torch.long)
        full = CB[m].clone(); full[act] = C
        fit["slots"][m] = {"centres": full, "active": AM[m].clone(), "anchors": A, "fallback_steps": fb, "empty_cell_steps": empty,
                           "cells_used_final": int(lab.unique().numel()), "n_active": int(len(act)), "V": len(words)}
    torch.save(fit, a["out"])
    print("[g6c] fitted", a["out"], {m: (v["n_active"], v["cells_used_final"], v["V"], v["empty_cell_steps"]) for m, v in fit["slots"].items()}, flush=True)


def score(fit_path, merge_out, rest):
    cnt = {"q": 0, "fw": 0}; pairs = {m: set() for m in range(1, 5)}
    if fit_path is not None:
        fit = torch.load(fit_path, weights_only=False); alpha = fit["alpha"]; qorig = MS.SemanticCodebookQuantizer.forward

        def qfwd(self, z):
            out = qorig(self, z)
            if self.training:
                raise RuntimeError("G6c patch must only see evaluation forwards")
            out = dict(out); idx = out["codebook_indices"].clone(); qt = out["quantized_tokens_raw"].clone()
            for m, f in fit["slots"].items():
                act = torch.nonzero(f["active"].to(z.device)).flatten(); C = f["centres"].to(z.device)[act]
                if len(act) == 1:
                    j = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
                else:
                    A = None if f["anchors"] is None else f["anchors"].to(z.device)
                    j = hq_assign(z[:, m].float(), C.float(), A, alpha)
                idx[:, m] = act[j]; qt[:, m] = C[j].to(qt.dtype)
            out["codebook_indices"] = idx; out["quantized_tokens_raw"] = qt; out["quantized_tokens"] = qt; cnt["q"] += 1
            return out
        MS.SemanticCodebookQuantizer.forward = qfwd
    morig = MS.SigLIP2SemanticOTModel.forward

    def mfwd(self, *a, **kw):
        out = morig(self, *a, **kw)
        if not self.training and kw.get("cached_text_part_raw") is None and out.get("base_indices_per_codebook") is not None:
            cw = out["codebook_indices"].cpu().numpy(); bc = out["base_indices_per_codebook"].long().cpu().numpy()
            cod = bc[:, :, 0] * 16 + bc[:, :, 1] * 4 + bc[:, :, 2]; cnt["fw"] += 1
            for m in range(1, 5):
                pairs[m].update(zip(cw[:, m].tolist(), cod[:, m].tolist()))
        return out
    MS.SigLIP2SemanticOTModel.forward = mfwd                  # installed before postbio_score wraps the same method
    sys.argv = list(rest)
    try:
        runpy.run_path(rest[0], run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    merge = {m: {"codewords_used": len({c for c, _ in p}), "codons": len({d for _, d in p}),
                 "codewords_per_codon": len({c for c, _ in p}) / max(1, len({d for _, d in p}))} for m, p in pairs.items()}
    if merge_out:
        json.dump({"fit": fit_path, "patched_quantizer_calls": cnt["q"], "deployment_forwards": cnt["fw"], "merge": merge}, open(merge_out, "w"), indent=1)
    print(f"[g6c] {'HQ fit ' + fit_path if fit_path else 'CURRENT (no patch)'}: patched quantizer calls {cnt['q']}, deployment forwards {cnt['fw']}", flush=True)
    if cnt["fw"] == 0 or (fit_path is not None and cnt["q"] == 0):
        sys.exit(3)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build({"alpha": float(a[a.index("--alpha") + 1]), "result_dir": a[a.index("--result_dir") + 1], "caption_file": a[a.index("--caption_file") + 1],
               "slot2_field": a[a.index("--slot2_field") + 1], "out": a[a.index("--out") + 1]})
    else:
        k = a.index("--"); o = a[1:k]
        fp = None if "--current" in o else o[o.index("--fit") + 1]
        mo = o[o.index("--merge_out") + 1] if "--merge_out" in o else None
        score(fp, mo, a[k + 1:])
