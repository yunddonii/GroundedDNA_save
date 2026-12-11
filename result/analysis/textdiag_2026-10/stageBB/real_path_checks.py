"""Stage BB (2026-11-25; plan_backbone_adaptation_20261125.md v2.1 sections 5.2 / 5.3; supervision audit 06:33 item 5, last bullet):
real-path checks on the smoke checkpoints. Run under the BIOG wrapper (the scorers' endpoint; the wrapper is verified as in
stageSR/sr_codes.py and cannot be disabled):
  stageRA/postbio_score.py --mode BIOG -- stageBB/real_path_checks.py equiv --fz_dir <FZ smoke run> --control_dir <control> --out J
  stageRA/postbio_score.py --mode BIOG -- stageBB/real_path_checks.py restore --run_dir <VB2 smoke run> --out J
equiv (5.2): the SAME FZ trained weights on the new path (layer-10 prefix cache -> frozen copied blocks 10-11) and on the old path
  (the donor cache's final tokens; <control> = fz_oldcache_control.py output: FZ args with the suffix off and the donor cache paths, the
  FZ state dict without the suffix tensors). Validation split of the scorers (carve_val_indices), plain view, the first batch:
  packed-token cosine (new suffix output vs old cached tokens), routing-plan difference, codeword agreement, final BIOG code agreement.
  GATE (fixed in the plan before any run): codeword agreement on the first batch >= .95. The whole validation split is reported too
  (not a gate). The two runs' batches must list the same image paths in the same order.
restore (5.3): the VB2 smoke checkpoint restored the scorers' way (strict=False, apply_inference_epoch) into two fresh models, and the
  trainer's own _slim_state_dict of the restored model restored into a third. On the first validation batch the suffix output and the
  final codes (base_indices, codebook_indices, dna_hash_code_hard) must be bit-equal across the three; the checkpoint must hold the 32
  clip_vision_suffix tensors with the pretrained shapes, different from the verified pretrained blocks (check_bb.pretrained); removing one
  suffix tensor must make the load hook raise. The trainer's in-memory state at save time is not available, so "restored = saved" is
  shown as full-checkpoint restore = slim restore = repeated restore, plus the trained-vs-pretrained difference.
Nothing is written except --out. Exit 0 only if every check passes."""
import argparse, hashlib, json, os, sys

WT = "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
GATE_CODEWORD = 0.95
CODE_KEYS = ("base_indices", "codebook_indices", "dna_hash_code_hard")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Env:
    def __init__(self):
        for p in (WT, os.path.join(WT, "scripts"), os.path.join(TD, "stageSR"), HERE):
            if p not in sys.path:
                sys.path.insert(0, p)
        import torch
        import model_siglip2 as MS, dataloaders as DL, train_siglip2 as TR
        from dna_utils.runtime_state import apply_inference_epoch
        from slot_role_probe import parse_args_txt
        # (2026-11-25) fix the parser module before anything else can import it: slot_role_probe has just put the MAIN scripts first,
        # which is the regen_viz_routing every scorer's parse_args_txt resolves; fz_oldcache_control (identity stage) would otherwise
        # import the worktree copy first (it prepends the worktree scripts). The file actually used is recorded in imported_sources.
        import regen_viz_routing as _rvr
        self.args_parser_file = os.path.realpath(_rvr.__file__)
        from val_split import carve_val_indices, get_train_labels
        from sr_codes import verify_biog_wrapper
        for m in (MS, DL, TR):
            assert m.__file__.startswith(WT + "/"), m.__file__
        self.wrapper = verify_biog_wrapper(MS.SigLIP2SemanticOTModel.forward, MS.__file__)
        self.torch, self.MS, self.DL, self.TR = torch, MS, DL, TR
        self.apply_inference_epoch, self.parse_args_txt = apply_inference_epoch, parse_args_txt
        self.carve, self.labels = carve_val_indices, get_train_labels
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"

    def args(self, d):
        a = self.parse_args_txt(os.path.join(d, "args.txt"))
        assert a.hash_target_mode == "siglip_cos"
        a.device = self.dev; a.lambda_mec = 0.0
        return a

    def model(self, d, state=None, allowed_missing=()):
        """The scorers' load (stageSR/sr_codes.py): strict=False, every missing key must hold 'backbone.' (the frozen CLIP and its aliases
        the model rebuilds itself); a slim restore may also miss the visual_encoder. / text_encoder. aliases (allowed_missing)."""
        torch = self.torch; a = self.args(d); ckpt = os.path.join(d, "model_state_dict.pth")
        m = self.MS.SigLIP2SemanticOTModel(a)
        sd = state if state is not None else torch.load(ckpt, map_location="cpu", weights_only=False)
        res = m.load_state_dict(sd, strict=False)
        bad = [k for k in res.missing_keys if "backbone." not in k and not k.startswith(tuple(allowed_missing))]
        assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
        self.apply_inference_epoch(m, ckpt, a)
        return a, m.to(self.dev).eval()

    def val_loader(self, a):
        torch = self.torch
        ts, _, _ = self.DL.load_dataset(
            a.dataset_dir, a.dataset, setting="setting1", train_transform=self.TR.get_transform("train"),
            test_transform=self.TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
            return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(a, "qwen_text_cache_path", None),
            siglip2_feature_cache_dir=a.siglip2_feature_cache_dir, force_pixel_decode=False)
        _, val_idx, _ = self.carve(self.labels(ts), ratio=float(a.val_split_ratio), seed=int(getattr(a, "val_split_seed", 42)))
        return torch.utils.data.DataLoader(torch.utils.data.Subset(ts, val_idx.tolist()), batch_size=a.batch_size,
                                           shuffle=False, num_workers=0, drop_last=False), len(val_idx)

    def forward(self, m, batch):
        torch = self.torch; cap = {}
        if getattr(m, "clip_vision_suffix", None) is not None:
            orig = type(m)._clip_suffix_packed.__get__(m)

            def capture(h):
                o = orig(h); cap["packed"] = o.detach(); return o
            m._clip_suffix_packed = capture
        vt = batch["cached_visual_tokens_raw"].to(self.dev)
        vg = batch.get("cached_visual_global"); vg = vg.to(self.dev) if vg is not None else None
        with torch.no_grad():
            out = m(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                    cached_visual_tokens_raw=vt, cached_visual_global=vg, cached_text_part_raw=None, cached_has_text=None)
        if "_clip_suffix_packed" in m.__dict__:
            del m._clip_suffix_packed
        assert out["routing_mode"] in ("codebook_mean", "memory", "predictor", "free_router"), out["routing_mode"]
        return cap.get("packed", vt), out, list(batch.get("image_path", []))


def _f(x):
    return float(x)


def loaded_by_path():
    """Files loaded by path (spec_from_file_location) that sys.modules does not show under their own name."""
    import dna_utils
    p = os.path.join(os.path.dirname(dna_utils.__file__), "args_txt_sign.py")
    return [p] if os.path.isfile(p) else []


def imported_sources():
    roots = ("/home/yschoi/gdna_textdiag/", "/home/yschoi/GroundedDNA/")
    fs = {os.path.realpath(m.__file__) for m in list(sys.modules.values())
          if getattr(m, "__file__", None) and os.path.isabs(m.__file__) and m.__file__.endswith(".py") and os.path.isfile(m.__file__)
          and os.path.realpath(m.__file__).startswith(roots)} | {os.path.realpath(p) for p in loaded_by_path()}
    return {f: sha(f) for f in sorted(fs)}


FZC = os.path.join(HERE, "fz_oldcache_control.py")
PATH_KEYS = ("siglip2_feature_cache_dir", "eval_cache_dir", "qwen_text_cache_path", "text_whiten_npz")


def control_identity(env, fz_dir, control_dir):
    """(audit 07:02 section 5) The control must be derived from THIS FZ checkpoint by fz_oldcache_control.py, before any forward.
    Every item is an explicit check; a control of another run (CPD, another FZ, an edited copy) fails here whatever its agreement."""
    import numpy as np
    torch = env.torch; ok = {}; info = {}
    src = os.path.join(fz_dir, "model_state_dict.pth"); src_rt = src + ".runtime.json"
    dst = os.path.join(control_dir, "model_state_dict.pth"); dst_rt = dst + ".runtime.json"
    manp = os.path.join(control_dir, "control_manifest.json")
    ok["control_manifest.json present"] = os.path.isfile(manp)
    if not ok["control_manifest.json present"]:
        return ok, info
    man = json.load(open(manp)); s_src = sha(src); s_dst = sha(dst)
    rt_src = json.load(open(src_rt)); rt_dst = json.load(open(dst_rt))
    ok["builder = the pinned fz_oldcache_control.py (path and sha)"] = (os.path.realpath(man.get("builder", "")) == os.path.realpath(FZC)
                                                                         and man.get("builder_sha256") == sha(FZC))
    ok["manifest source = this FZ checkpoint (path, sha, args sha, runtime sidecar sha)"] = (
        os.path.realpath(man.get("source_ckpt", "")) == os.path.realpath(src) and man.get("source_ckpt_sha256") == s_src
        and man.get("source_args_sha256") == sha(os.path.join(fz_dir, "args.txt")) and man.get("source_runtime_sidecar_sha256") == sha(src_rt))
    ok["FZ runtime sidecar names this checkpoint file and its sha"] = (os.path.realpath(rt_src.get("checkpoint_path", "")) == os.path.realpath(src)
                                                                       and rt_src.get("checkpoint_sha256") == s_src)
    ok["control keeps a byte copy of the FZ sidecar"] = open(os.path.join(control_dir, "source_runtime_sidecar.json"), "rb").read() == open(src_rt, "rb").read()
    ex = rt_dst.get("extra") or {}
    ok["control checkpoint / sidecar = manifest, sidecar names its own file and the FZ source"] = (
        man.get("control_ckpt_sha256") == s_dst and man.get("control_runtime_sidecar_sha256") == sha(dst_rt)
        and os.path.realpath(rt_dst.get("checkpoint_path", "")) == os.path.realpath(dst) and rt_dst.get("checkpoint_sha256") == s_dst
        and os.path.realpath(ex.get("control_of", "")) == os.path.realpath(src) and ex.get("control_of_sha256") == s_src)
    # args: only the suffix flag and the four cache paths (pfx10 -> donor) differ
    import check_bb
    a, b = check_bb.args_raw(fz_dir), check_bb.args_raw(control_dir); diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    ok["args differ only in clip_vision_suffix True->False and the four cache paths pfx10->donor"] = (
        set(diff) <= {"clip_vision_suffix", *PATH_KEYS} and a.get("clip_vision_suffix") == "True" and b.get("clip_vision_suffix") == "False"
        and a.get("train_clip_vision_blocks", "") == "" and all(a.get(k, "").replace("_pfx10", "", 1) == b.get(k) and "_pfx10" in a.get(k, "") for k in PATH_KEYS))
    info["args_differences"] = diff
    # tensors: the control = the FZ state dict minus exactly the 32 suffix tensors; FZ suffix = verified pretrained blocks
    sa = torch.load(src, map_location="cpu", weights_only=False); sb = torch.load(dst, map_location="cpu", weights_only=False)
    suf = sorted(k for k in sa if str(k).startswith("clip_vision_suffix."))
    pre, ident = check_bb.pretrained(fz_dir)
    ok["control = FZ minus exactly the suffix tensors; every other tensor equal"] = (
        sorted(sb) == sorted(k for k in sa if k not in suf) and len(suf) == check_bb.N_SUFFIX and sorted(man.get("removed_keys", [])) == suf
        and all((torch.equal(sa[k], sb[k]) if torch.is_tensor(sa[k]) else sa[k] == sb[k]) for k in sb))
    ok["FZ suffix tensors equal the verified pretrained blocks 10-11"] = set(suf) == set(pre) and all(torch.equal(sa[k].float(), pre[k].float()) for k in suf)
    # caches: the FZ prefix cache is built from the control's donor cache, rows aligned
    pf, dn = a.get("siglip2_feature_cache_dir"), b.get("siglip2_feature_cache_dir")
    pm = json.load(open(os.path.join(pf, "meta.json")))
    rows = np.load(os.path.join(pf, "source_rows.npy"))
    ip, idn = json.load(open(os.path.join(pf, "image_ids.json"))), json.load(open(os.path.join(dn, "image_ids.json")))
    ok["prefix cache: donor = control cache, donor meta sha, positive controls passed, rows aligned (image ids)"] = (
        os.path.realpath(pm.get("donor_cache", "")) == os.path.realpath(dn) and pm.get("donor_meta_sha256") == sha(os.path.join(dn, "meta.json"))
        and pm.get("positive_controls_pass") is True and pm.get("visual_input") == "clip_prefix_l10"
        and len(ip) == len(rows) and all(ip[i] == idn[int(r)] for i, r in enumerate(rows)))
    # runtime: the scorers' resolver gives the same epoch / epsilon / horizon on both
    sys.path.insert(0, HERE)
    import fz_oldcache_control as FC
    r1, r2 = FC.resolution(src, os.path.join(fz_dir, "args.txt")), FC.resolution(dst, os.path.join(control_dir, "args.txt"))
    ok["resolver: same epoch, effective epsilon and horizon"] = (r1["epoch"], r1["effective_sinkhorn_epsilon"], r1["sinkhorn_schedule_horizon"]) == \
        (r2["epoch"], r2["effective_sinkhorn_epsilon"], r2["sinkhorn_schedule_horizon"])
    ok["BIOG endpoint verified (scorers' wrapper)"] = bool(env.wrapper) and env.wrapper.get("mode") == "BIOG"
    info.update({"fz_ckpt_sha256": s_src, "control_ckpt_sha256": s_dst, "n_suffix": len(suf), "resolution": [r1, r2],
                 "prefix_rows": int(len(rows)), "pretrained_identity": ident.get("identity_sha256")})
    return ok, info


def equiv(env, fz_dir, control_dir):
    torch = env.torch; F = torch.nn.functional
    ok_id, info_id = control_identity(env, fz_dir, control_dir)
    if not all(ok_id.values()):
        return {**{f"identity: {k}": v for k, v in ok_id.items()}, "identity stage passed (no forward run)": False}, {"identity": info_id}
    aa, ma = env.model(fz_dir); ab, mb = env.model(control_dir)
    assert getattr(ma, "clip_vision_suffix", None) is not None and getattr(mb, "clip_vision_suffix", None) is None
    la, n_val = env.val_loader(aa); lb, n_val_b = env.val_loader(ab)
    ok, rep = {}, {"n_validation": n_val, "first_batch": None, "all_validation": None}
    ok["both paths read the same number of validation rows"] = n_val == n_val_b
    acc = {"tok_cos": [], "res_cos": [], "dense_cos": [], "plan_absdiff": [], "plan_argmax_agree": [], "cw_agree": [], "cw_agree_slot": [],
           "code_row_equal": [], "base_agree": [], "paths_equal": True, "n": 0}
    first = None
    for bi, (ba, bb) in enumerate(zip(la, lb)):
        pa, oa, patha = env.forward(ma, ba); pb, ob, pathb = env.forward(mb, bb)
        acc["paths_equal"] &= (patha == pathb and len(patha) > 0)
        assert pa.shape == pb.shape, (tuple(pa.shape), tuple(pb.shape))
        h = pa.shape[-1] // 2
        tc = F.cosine_similarity(pa.float(), pb.float(), dim=-1).flatten()
        rc = F.cosine_similarity(pa[..., :h].float(), pb[..., :h].float(), dim=-1).flatten()
        dc = F.cosine_similarity(pa[..., h:].float(), pb[..., h:].float(), dim=-1).flatten()
        ra, rb = oa.get("local_routing_matrix"), ob.get("local_routing_matrix")
        ca, cb = oa["codebook_indices"], ob["codebook_indices"]
        xa, xb = oa["base_indices"], ob["base_indices"]
        stats = {"n": int(ca.shape[0]), "tok_cos_min": _f(tc.min()), "tok_cos_mean": _f(tc.mean()), "residual_cos_min": _f(rc.min()),
                 "dense_cos_min": _f(dc.min()),
                 "plan_present": ra is not None and rb is not None,
                 "plan_absdiff_mean": _f((ra - rb).abs().mean()) if ra is not None and rb is not None else None,
                 "plan_absdiff_max": _f((ra - rb).abs().max()) if ra is not None and rb is not None else None,
                 "plan_argmax_agree": _f((ra.argmax(-1) == rb.argmax(-1)).float().mean()) if ra is not None and rb is not None else None,
                 "codeword_agree": _f((ca == cb).float().mean()),
                 "codeword_agree_per_codebook": [_f(v) for v in (ca == cb).float().mean(0)],
                 "final_code_row_equal": _f((xa == xb).all(-1).float().mean()), "final_base_agree": _f((xa == xb).float().mean())}
        if bi == 0:
            first = stats
        for k_src, k_dst in (("tok_cos", tc), ("res_cos", rc), ("dense_cos", dc)):
            acc[k_src].append(k_dst.cpu())
        if ra is not None and rb is not None:
            acc["plan_absdiff"].append((ra - rb).abs().flatten().cpu()); acc["plan_argmax_agree"].append((ra.argmax(-1) == rb.argmax(-1)).flatten().cpu())
        acc["cw_agree"].append((ca == cb).flatten().cpu()); acc["cw_agree_slot"].append((ca == cb).cpu())
        acc["code_row_equal"].append((xa == xb).all(-1).cpu()); acc["base_agree"].append((xa == xb).flatten().cpu()); acc["n"] += int(ca.shape[0])
    cat = lambda k: torch.cat(acc[k]) if acc[k] else torch.zeros(0)  # noqa: E731
    rep["first_batch"] = first
    rep["all_validation"] = {"n": acc["n"], "tok_cos_min": _f(cat("tok_cos").min()), "tok_cos_mean": _f(cat("tok_cos").mean()),
                             "residual_cos_min": _f(cat("res_cos").min()), "dense_cos_min": _f(cat("dense_cos").min()),
                             "plan_absdiff_mean": _f(cat("plan_absdiff").mean()) if acc["plan_absdiff"] else None,
                             "plan_argmax_agree": _f(cat("plan_argmax_agree").float().mean()) if acc["plan_argmax_agree"] else None,
                             "codeword_agree": _f(cat("cw_agree").float().mean()),
                             "codeword_agree_per_codebook": [_f(v) for v in torch.cat(acc["cw_agree_slot"]).float().mean(0)],
                             "final_code_row_equal": _f(cat("code_row_equal").float().mean()), "final_base_agree": _f(cat("base_agree").float().mean())}
    ok["the two paths list the same image paths in the same order (every batch)"] = bool(acc["paths_equal"])
    ok["every validation row was compared"] = acc["n"] == n_val
    ok["routing plan present on both paths"] = bool(first and first["plan_present"])
    ok[f"GATE: first-batch codeword agreement >= {GATE_CODEWORD}"] = bool(first) and first["codeword_agree"] >= GATE_CODEWORD
    rep["identity"] = info_id
    return {**{f"identity: {k}": v for k, v in ok_id.items()}, **ok}, rep


def restore(env, run_dir):
    torch = env.torch
    import check_bb
    ckpt = os.path.join(run_dir, "model_state_dict.pth")
    full = torch.load(ckpt, map_location="cpu", weights_only=False)
    keys = sorted(k for k in full if str(k).startswith("clip_vision_suffix."))
    pre, ident = check_bb.pretrained(run_dir)
    ok, rep = {}, {"checkpoint_sha256": sha(ckpt), "n_suffix_tensors": len(keys), "pretrained_identity": ident.get("identity_sha256")}
    ok[f"checkpoint holds {check_bb.N_SUFFIX} clip_vision_suffix tensors with the pretrained shapes"] = (
        len(keys) == check_bb.N_SUFFIX and set(keys) == set(pre) and all(tuple(full[k].shape) == tuple(pre[k].shape) for k in keys))
    ok["trained suffix differs from the verified pretrained blocks"] = any(not torch.equal(full[k].float(), pre[k].float()) for k in keys if k in pre)
    a1, m1 = env.model(run_dir, state=dict(full)); _, m2 = env.model(run_dir, state=dict(full))
    slim = env.TR._slim_state_dict(m1)
    ok["slim state dict keeps every suffix tensor and no backbone tensor"] = all(k in slim for k in keys) and not any(k.startswith("backbone.") for k in slim)
    _, m3 = env.model(run_dir, state={k: v.detach().cpu().clone() for k, v in slim.items()},
                      allowed_missing=("visual_encoder.", "text_encoder."))
    loader, n_val = env.val_loader(a1)
    batch = next(iter(loader))
    res = [env.forward(m, batch) for m in (m1, m2, m3)]
    same_suffix = all(torch.equal(res[0][0], r[0]) for r in res[1:])
    same_codes = {k: all(torch.equal(res[0][1][k], r[1][k]) for r in res[1:]) for k in CODE_KEYS if k in res[0][1]}
    ok["suffix output bit-equal: restore, repeated restore, slim restore"] = same_suffix
    ok["final codes bit-equal across the three restores (" + ", ".join(sorted(same_codes)) + ")"] = len(same_codes) == len(CODE_KEYS) and all(same_codes.values())
    broken = dict(full); broken.pop(keys[0])
    try:
        env.MS.SigLIP2SemanticOTModel(env.args(run_dir)).load_state_dict(broken, strict=False); raised = ""
    except RuntimeError as e:
        raised = str(e)
    ok["a checkpoint missing one suffix tensor is refused by the load hook"] = "lacks 1 clip_vision_suffix tensors" in raised
    rep.update({"first_batch_n": int(res[0][1]["base_indices"].shape[0]), "codes_compared": sorted(same_codes), "load_hook_message": raised[:200]})
    return ok, rep


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("equiv"); e.add_argument("--fz_dir", required=True); e.add_argument("--control_dir", required=True); e.add_argument("--out", required=True)
    r = sub.add_parser("restore"); r.add_argument("--run_dir", required=True); r.add_argument("--out", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"{a.out} exists"
    env = Env()
    ok, rep = equiv(env, a.fz_dir, a.control_dir) if a.mode == "equiv" else restore(env, a.run_dir)
    for k, v in ok.items():
        print(("PASS " if v else "FAIL ") + k)
    res = {"mode": a.mode, "pass": all(ok.values()), "checks": ok, "report": rep, "wrapper": env.wrapper, "device": env.dev,
           "tool_sha256": sha(os.path.abspath(__file__)), "inputs": vars(a), "imported_sources": imported_sources()}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, allow_nan=False, default=str)
    print(json.dumps(rep)[:2000])
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
