"""T2CT G-mech harness (2026-11-29; PREREGISTRATION_T2CT §3 G-mech + AMEND1 F1). CPU, offline, read-only on the run. Runs AFTER the
G-mech training cell and AFTER the production SR extraction of its e004 (stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py,
launched by the runner with POSTBIO_DUMP so the extraction's own raw pre-projection codes are saved).

  gmech_harness.py --run RUN --cmd CMD_FILE --sr_npz SR.npz --sr_dump RAW.npy --old_args OLD_ARGS.txt --pins PINS --out OUT.json

Items (all must hold; JSON records every one; exit 0 pass, 1 fail, 2 refused):
  F flags   F1 args.txt line, F2 config.pt dict, F3 the extraction loader (scripts/slot_role_probe.parse_args_txt) -> model + quantizer,
            F4 the trainer parser on the run's command argv -> model + quantizer: all top2_weighted / codon_top2_mix True;
            F5 a real OLD args.txt without the key read by the extraction loader -> model top1, quantizer False.
  R rows    the harness's validation / gallery rows (val_split carve, seed 42) = the SR npz q_rows / g_rows.
  R raw     raw <-> raw: a CPU mid-eval-style encoding of the RECONSTRUCTED e004 (model built from the COMMAND argv, e004 weights,
            eval, no BIOG wrapper, extraction_siglip2.encode_split -- the same encoder train_siglip2._mid_train_eval uses) = the SR
            extraction's dumped raw codes, query then gallery, every row and base. This is NOT a comparison with the original GPU
            training trace or with one_epoch's validation-loss loop.
  B BIOG    BIOG(raw) <-> BIOG extraction: slot_aware_projection.batch_global_first(harness raw) = SR q_dna / g_dna.
            (raw and projected DNA are never required to be equal to each other.)
  W w=(1,0) offline, fixed at the LOGIT level (w10_items): on the query pass, the shared head's logits on the captured top-1 STE
            token (= the mix at w = (1, 0)) are finite and bit-identical between the top2 model and a second model built with
            --codon_input_mix top1 and the same e004 weights, and their argmax = that top1 model's raw codons; the logits on the captured
            mixed token are finite and their argmax = the top2 model's own raw codons.
  D obs     per local slot over the query rows (n recorded): mean w1 and the share of rows whose raw codon differs from top-1; finite,
            w1 in [.5, 1]. Reported, not a separate threshold (the mix-active gate is the training log's img changed > 0).
  I imports every module file imported from outside the Python environment is in --pins with the same sha.
"""
import argparse
import hashlib
import json
import os
import shlex
import sys

WT = "/home/yschoi/gdna_textdiag"
TD = WT + "/result/analysis/textdiag_2026-10"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def imported_sources():
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        rf = os.path.realpath(f)
        if rf.startswith(("/home/yschoi/.conda/", "/usr/", "/tmp/")) or not os.path.isfile(rf):
            continue
        out[rf] = sha(rf)
    return out


def pins_map(p):
    d = {}
    for line in open(p):
        h, f = line.rstrip("\n").split(None, 1)
        d[os.path.realpath(f.strip())] = h
    return d


def w10_items(heads_top2, heads_top1, top1_tok, mix_tok, raw_top1_codons, raw_top2_codons):
    """(supervision ea G1-FINITE-HEAD) the w = (1, 0) claim, fixed at the LOGIT level of the shared codon head, local slots 1-4:
      - logits of the top2 model's head on the captured top-1 STE token, of the top1 model's head on the same token, and of the top2
        model's head on the captured mixed token are all finite;
      - the two models' head logits on the top-1 token are bit-identical (torch.equal; same e004 weights) and their difference is finite;
      - argmax of the top-1-token logits = the top1 model's forward raw codons; argmax of the mixed-token logits = the top2 model's raw.
    heads_*: sequences indexable by slot with .decode_codeword; *_tok: [N, 5, D] tensors; raw_*: int arrays [N, 5, 3]. Returns (ok, info)."""
    import numpy as np
    import torch
    fin = eq = am1 = am2 = True
    dmax = 0.0
    with torch.no_grad():
        for m in range(1, 5):
            l1 = heads_top2[m].decode_codeword(top1_tok[:, m, :])
            l1b = heads_top1[m].decode_codeword(top1_tok[:, m, :])
            lm = heads_top2[m].decode_codeword(mix_tok[:, m, :])
            d = (l1 - l1b).abs()
            fin &= bool(torch.isfinite(l1).all() and torch.isfinite(l1b).all() and torch.isfinite(lm).all() and torch.isfinite(d).all())
            eq &= bool(torch.equal(l1, l1b))
            dmax = max(dmax, float(d.max())) if torch.isfinite(d).all() else float("nan")
            am1 &= np.array_equal(l1.argmax(-1).cpu().numpy().astype(np.int8), np.asarray(raw_top1_codons)[:, m])
            am2 &= np.array_equal(lm.argmax(-1).cpu().numpy().astype(np.int8), np.asarray(raw_top2_codons)[:, m])
    ok = {"W logits finite (top-1 token in both models, mixed token, and their difference)": fin,
          "W w=(1,0): the two models' head logits on the top-1 token are bit-identical": eq,
          "W w=(1,0): argmax of those logits = the top1 model's local raw codons (query)": am1,
          "W argmax of the mixed-token logits = the top2 model's own local raw codons (query)": am2}
    return ok, {"W max |logit difference| (reported; equality is the gate)": dmax}


def argv_of(cmd_file):
    tok = shlex.split(open(cmd_file).read().strip())
    return tok[tok.index("train_siglip2.py") + 1:]


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--run", "--cmd", "--sr_npz", "--sr_dump", "--old_args", "--pins", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    assert os.environ.get("GDNA_NUM_SEMANTIC_PARTS") == "5" and os.environ.get("CUDA_VISIBLE_DEVICES", "x") == "", "env"
    sys.path.insert(0, WT)
    sys.path.insert(0, os.path.join(WT, "scripts"))
    sys.path.insert(0, os.path.join(TD, "stageRA"))
    import numpy as np
    import torch
    import model_siglip2 as MS
    import dataloaders as DL
    import train_siglip2 as TR
    import extraction_siglip2 as EX
    from config import Config
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    from slot_aware_projection import batch_global_first
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    for m in (MS, DL, TR, EX):
        assert m.__file__.startswith(WT + "/"), m.__file__
    torch.set_num_threads(8)
    ok, info = {}, {}
    e004 = os.path.join(a.run, "epoch_ckpt", "e004")
    ckpt = os.path.join(e004, "model_state_dict.pth")
    info["e004_sha256"] = sha(ckpt)

    # ---- F flags
    al = [ln.rstrip("\n") for ln in open(os.path.join(a.run, "args.txt")) if ln.startswith("codon_input_mix-")]
    ok["F1 args.txt codon_input_mix = top2_weighted"] = len(al) == 1 and al[0][len("codon_input_mix"):].lstrip("-") == "top2_weighted"
    cfg = torch.load(os.path.join(a.run, "config.pt"), map_location="cpu", weights_only=False)
    cfgd = cfg if isinstance(cfg, dict) else vars(cfg)
    ok["F2 config.pt codon_input_mix = top2_weighted"] = cfgd.get("codon_input_mix") == "top2_weighted"

    def build(args):
        args.device = "cpu"
        args.lambda_mec = 0.0
        return MS.SigLIP2SemanticOTModel(args)

    args_sr = parse_args_txt(os.path.join(e004, "args.txt"))
    m_sr = build(args_sr)
    ok["F3 extraction loader -> model top2_weighted, quantizer flag True"] = \
        getattr(args_sr, "codon_input_mix", None) == "top2_weighted" and m_sr.codon_input_mix == "top2_weighted" and m_sr.quantizer.codon_top2_mix is True
    del m_sr
    args_cmd = Config.build_parser().parse_args(argv_of(a.cmd))
    model = build(args_cmd)
    ok["F4 trainer parser on the command -> model top2_weighted, quantizer flag True"] = \
        args_cmd.codon_input_mix == "top2_weighted" and model.codon_input_mix == "top2_weighted" and model.quantizer.codon_top2_mix is True
    args_old = parse_args_txt(a.old_args)
    m_old = build(args_old)
    ok["F5 old args without the key -> model top1, quantizer flag False"] = \
        not hasattr(args_old, "codon_input_mix") and m_old.codon_input_mix == "top1" and m_old.quantizer.codon_top2_mix is False
    del m_old

    # ---- load e004 (as sr_codes does)
    def load(m, args):
        res = m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
        bad = [k for k in res.missing_keys if "backbone." not in k]
        assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
        r = apply_inference_epoch(m, ckpt, args)
        m.to("cpu").eval()
        return r
    resolved = load(model, args_cmd)
    info["resolved_epoch"] = getattr(resolved, "epoch", None)
    ok["e004 resolved epoch = 4"] = getattr(resolved, "epoch", None) == 4

    # ---- R rows
    trainset, _, _ = DL.load_dataset(
        args_cmd.dataset_dir, args_cmd.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
        return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args_cmd, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args_cmd.siglip2_feature_cache_dir, force_pixel_decode=False)
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args_cmd.val_split_ratio),
                                            seed=int(getattr(args_cmd, "val_split_seed", 42)))
    z = np.load(a.sr_npz)
    ok["R rows: query / gallery rows = SR npz q_rows / g_rows"] = \
        np.array_equal(val_idx, z["q_rows"]) and np.array_equal(opt_idx, z["g_rows"])
    mk = lambda idx: torch.utils.data.DataLoader(Subset(trainset, idx.tolist()), batch_size=args_cmd.batch_size,  # noqa: E731
                                                 shuffle=False, num_workers=0, drop_last=False)

    # ---- capture the image-call quantiser outputs on the query pass
    cap = []
    orig_q = model.quantizer.forward

    def rec(x):
        o = orig_q(x)
        cap.append({k: o[k].detach().clone() for k in ("quantized_tokens", "quantized_tokens_codon", "codon_mix_w1")})
        return o
    model.quantizer.forward = rec
    q = EX.encode_split(model, mk(val_idx), "cpu", split_name="gmech-query")
    model.quantizer.forward = orig_q
    g = EX.encode_split(model, mk(opt_idx), "cpu", split_name="gmech-gallery")
    raw_q, raw_g = q["base_indices"].astype(np.int8), g["base_indices"].astype(np.int8)

    # ---- R raw <-> raw, B BIOG <-> BIOG
    dump = np.load(a.sr_dump)
    nq, ng = len(val_idx), len(opt_idx)
    ok["R dump shape = (query + gallery, 15)"] = dump.shape == (nq + ng, 15)
    ok["R raw <-> raw: harness query raw = SR dump[:n_query]"] = dump.shape[0] >= nq and np.array_equal(raw_q, dump[:nq])
    ok["R raw <-> raw: harness gallery raw = SR dump[n_query:]"] = dump.shape[0] == nq + ng and np.array_equal(raw_g, dump[nq:])
    ok["B BIOG(harness raw) = SR q_dna"] = np.array_equal(batch_global_first(raw_q).astype(np.int8), z["q_dna"])
    ok["B BIOG(harness raw) = SR g_dna"] = np.array_equal(batch_global_first(raw_g).astype(np.int8), z["g_dna"])

    # ---- W offline w = (1, 0)
    args_t1 = Config.build_parser().parse_args(argv_of(a.cmd))
    args_t1.codon_input_mix = "top1"
    m_t1 = build(args_t1)
    load(m_t1, args_t1)
    q1 = EX.encode_split(m_t1, mk(val_idx), "cpu", split_name="gmech-query-top1")
    raw_q1 = q1["base_indices"].astype(np.int8).reshape(-1, 5, 3)
    top1_tok = torch.cat([c["quantized_tokens"] for c in cap], 0)
    mix_tok = torch.cat([c["quantized_tokens_codon"] for c in cap], 0)
    w1 = torch.cat([c["codon_mix_w1"] for c in cap], 0).float()
    ok["W captured rows = query rows"] = top1_tok.shape[0] == nq
    rq = raw_q.reshape(-1, 5, 3)
    wok, winfo = w10_items(model.codon_heads, m_t1.codon_heads, top1_tok, mix_tok, raw_q1, rq)
    ok.update(wok)
    info.update(winfo)
    ok["W global slot raw equal in the top1 and top2 models"] = np.array_equal(raw_q1[:, 0], rq[:, 0])

    # ---- D observed diagnostics (query, deployment forward)
    chg = (rq[:, 1:] != raw_q1[:, 1:]).any(-1).mean(0)
    info["D n_query_rows"] = int(nq)
    info["D mean_w1_per_slot"] = [float(x) for x in w1.mean(0)]
    info["D changed_vs_top1_per_slot"] = [float(x) for x in chg]
    ok["D w1 finite and in [.5, 1]"] = bool(torch.isfinite(w1).all()) and float(w1.min()) >= 0.5 - 1e-6 and float(w1.max()) <= 1.0 + 1e-6
    ok["D captured tokens finite"] = bool(torch.isfinite(top1_tok).all() and torch.isfinite(mix_tok).all())

    # ---- I imports
    imp = imported_sources()
    pm = pins_map(a.pins)
    unpinned = sorted(f for f in imp if f not in pm)
    bad = sorted(f for f in imp if f in pm and pm[f] != imp[f])
    ok["I every imported source pinned with the same sha"] = not unpinned and not bad
    info["unpinned_imports"] = unpinned[:20]
    info["sha_mismatch_imports"] = bad[:20]
    info["n_imported_sources"] = len(imp)
    side = json.load(open(os.path.splitext(a.sr_npz)[0] + ".json"))
    simp = {os.path.realpath(k): v for k, v in side.get("imported_sources", {}).items()}
    s_unp = sorted(f for f in simp if f not in pm)
    s_bad = sorted(f for f in simp if f in pm and pm[f] != simp[f])
    ok["I2 every source the SR extraction imported pinned with the same sha"] = bool(simp) and not s_unp and not s_bad
    ok["I2 SR sidecar: checkpoint = this e004, epoch 4, wrapper mode BIOG"] = \
        side.get("checkpoint_sha256") == info["e004_sha256"] and side.get("epoch") == 4 and \
        (side.get("wrapper") or {}).get("mode") == "BIOG"
    info["sr_unpinned_imports"] = s_unp[:20]
    info["sr_sha_mismatch_imports"] = s_bad[:20]

    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    good = bool(ok) and all(ok.values())
    json.dump({"gate": "G-mech", "pass": good, "run": os.path.abspath(a.run), "cmd": os.path.abspath(a.cmd),
               "sr_npz": [a.sr_npz, sha(a.sr_npz)], "sr_dump": [a.sr_dump, sha(a.sr_dump)], "checks": ok, "info": info,
               "imported_sources": imp}, open(a.out, "w"), indent=1)
    print("PASS" if good else "FAIL", a.out)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
