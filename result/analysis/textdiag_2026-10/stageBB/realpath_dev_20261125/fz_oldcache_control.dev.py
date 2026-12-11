"""Stage BB (2026-11-25; supervision audit_prefix_SR_WD_BB_followup B2): controlled comparison of an FZ cell on the OLD cached path.

FZ trains with a FROZEN copy of CLIP blocks 10-11 on the layer-10 prefix; the old path reads the donor cache's final tokens instead.
Turning the suffix flag off in args alone fails by design (the load hook refuses suffix tensors in a suffix-free model). This harness:
  1. refuses anything but an FZ checkpoint (args: clip_vision_suffix True, train_clip_vision_blocks '');
  2. checks that every clip_vision_suffix.* tensor of the checkpoint equals the pretrained blocks 10-11 of the verified snapshot
     identity of the run's prefix cache (dna_utils.clip_suffix_identity) -- i.e. the copy really stayed frozen;
  3. writes a NEW control directory (never touching the original run or checkpoint) holding
       args.txt                      = the FZ args with clip_vision_suffix False and the four cache paths moved back to the donor
                                       cache (the _pfx10 suffix removed); nothing else changed,
       model_state_dict.pth          = the FZ state dict WITHOUT the clip_vision_suffix.* tensors (all other tensors identical),
       model_state_dict.pth.runtime.json = a NEW sidecar for the control file (its own path / sha256), written with the trainer's
                                       writer dna_utils.runtime_state.write_checkpoint_metadata from the source sidecar's epoch,
                                       budget, stop, horizons, epsilon endpoints and scheduler (supervision B2: a copied sidecar names
                                       the source file's hash and the real resolver refuses it),
       source_runtime_sidecar.json   = the source sidecar, byte copy, provenance only;
  4. resolves both checkpoints with the scorers' resolver (dna_utils.runtime_state.resolve_inference_epoch, args parsed like the
     scorers do) and refuses unless epoch and effective epsilon are identical;
  5. writes control_manifest.json (source -> control transformation: removed keys, both file hashes, both sidecars, the args lines
     changed, the two resolutions). The control is an evaluation-only derivative with the same non-suffix trained state, not a
     byte-identical checkpoint.
The existing scorers are then run on the control directory exactly as on any checkpoint directory (run_bb.sh score_dir); the
difference FZ(new path) - FZ(old path) is the prefix-path effect with identical trained weights. The general load hook is unchanged.
The runtime sidecar of the source checkpoint is mandatory (exists, names the eXXX epoch and the checkpoint's sha256).
Usage: fz_oldcache_control.py --ckpt_dir <FZ run>/epoch_ckpt/eXXX | <FZ run root> --out_dir <new empty dir>"""
import argparse, hashlib, json, os, re, shutil, sys

WT = "/home/yschoi/gdna_textdiag"
PATH_KEYS = ("siglip2_feature_cache_dir", "eval_cache_dir", "qwen_text_cache_path", "text_whiten_npz")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def args_lines(path):
    out = []
    for line in open(path):
        m = re.match(r"^([A-Za-z0-9_]+)(-{3,})(.*)$", line.rstrip("\n"))
        out.append((m.group(1), m.group(2), m.group(3)) if m else (None, None, line.rstrip("\n")))
    return out


def _runtime():
    sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
    from dna_utils import runtime_state as RS
    from regen_viz_routing import _parse_args_txt
    return RS, _parse_args_txt


def write_control_sidecar(src_sidecar_json, dst_ckpt, source_ckpt, source_ckpt_sha):
    """A sidecar for dst_ckpt (its own path / hash) carrying the source checkpoint's run metadata; the trainer's writer."""
    RS, _ = _runtime(); m = src_sidecar_json
    extra = dict(m.get("extra") or {}); extra.update({"control_of": source_ckpt, "control_of_sha256": source_ckpt_sha,
                                                      "control_transformation": "clip_vision_suffix.* tensors removed (stage BB FZ old-cache control)"})
    return RS.write_checkpoint_metadata(dst_ckpt, checkpoint_epoch_zero_based=int(m["checkpoint_epoch_zero_based"]),
                                        training_epoch_budget=int(m["training_epoch_budget"]), stop_after_epoch=m.get("stop_after_epoch"),
                                        lr_schedule_horizon=int(m["lr_schedule_horizon"]), sinkhorn_schedule_horizon=int(m["sinkhorn_schedule_horizon"]),
                                        sinkhorn_epsilon_init=m.get("sinkhorn_epsilon_init"), sinkhorn_epsilon_final=m.get("sinkhorn_epsilon_final"),
                                        lr_scheduler=m.get("lr_scheduler"), extra=extra)


def resolution(ckpt, args_txt):
    """What the scorers' resolver returns for this checkpoint (raises InferenceEpochUnresolved on a stale / mismatched sidecar)."""
    RS, parse = _runtime(); r = RS.resolve_inference_epoch(ckpt, parse(args_txt))
    return {"epoch": r.epoch, "source": r.source, "effective_sinkhorn_epsilon": r.effective_sinkhorn_epsilon,
            "sinkhorn_schedule_horizon": r.sinkhorn_schedule_horizon, "checkpoint_sha256": r.checkpoint_sha256}



def source_location_problem(ckpt_dir, src, rtj):
    """None when the source sidecar belongs to this checkpoint location, else the reason. Two accepted forms:
    (a) an epoch directory .../epoch_ckpt/eXXX whose sidecar epoch is XXX (unchanged rule);
    (b) (2026-11-25, stage BB smokes keep only the final checkpoint) a run root holding args.txt, whose sidecar names THIS checkpoint
        file (checkpoint_path, realpath) and an integer epoch. Anything else is refused."""
    ep = rtj.get("checkpoint_epoch_zero_based")
    m_ep = re.fullmatch(r"e(\d{3})", os.path.basename(os.path.normpath(ckpt_dir)))
    if m_ep is not None:
        if not isinstance(ep, int) or ep != int(m_ep.group(1)):
            return f"sidecar epoch {ep} does not match the checkpoint directory {ckpt_dir}"
        return None
    if not os.path.isfile(os.path.join(ckpt_dir, "args.txt")):
        return f"{ckpt_dir} is neither an eXXX epoch directory nor a run root with args.txt"
    if os.path.realpath(str(rtj.get("checkpoint_path", ""))) != os.path.realpath(src):
        return f"the run-root sidecar names {rtj.get('checkpoint_path')!r}, not {src}"
    if not isinstance(ep, int) or ep < 0:
        return f"the run-root sidecar has no integer epoch ({ep!r})"
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt_dir", required=True); ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise SystemExit(f"refusing: {a.out_dir} is not empty")
    lines = args_lines(os.path.join(a.ckpt_dir, "args.txt")); kv = {k: v for k, _, v in lines if k}
    if kv.get("clip_vision_suffix") != "True" or kv.get("train_clip_vision_blocks", "") != "":
        raise SystemExit("refusing: not an FZ checkpoint (clip_vision_suffix True, train_clip_vision_blocks '')")
    src = os.path.join(a.ckpt_dir, "model_state_dict.pth")
    # (supervision B2 follow-up) the runtime sidecar is mandatory: it must exist and name this checkpoint and epoch, checked before any
    # heavier step and before anything is written
    rt = src + ".runtime.json"
    if not os.path.isfile(rt):
        raise SystemExit(f"refusing: runtime sidecar missing: {rt}")
    rtj = json.load(open(rt)); why = source_location_problem(a.ckpt_dir, src, rtj)
    if why:
        raise SystemExit(f"refusing: {why}")
    if rtj.get("checkpoint_sha256") != sha(src):
        raise SystemExit("refusing: the sidecar's checkpoint_sha256 differs from the checkpoint file")
    sys.path.insert(0, os.environ.get("BB_SOURCE_TREE", WT))
    import torch
    from dna_utils.clip_suffix_identity import suffix_identity_from_cache, load_vision_blocks
    ident = suffix_identity_from_cache(kv["siglip2_feature_cache_dir"]); blk = load_vision_blocks(ident, (10, 11))
    ref = {f"clip_vision_suffix.{i}.{n}": t for i, b in enumerate((10, 11)) for n, t in blk[b].items()}
    sd = torch.load(src, map_location="cpu", weights_only=False)
    keys = sorted(k for k in sd if k.startswith("clip_vision_suffix."))
    if set(keys) != set(ref) or not all(torch.equal(sd[k].float(), ref[k].float()) for k in keys):
        raise SystemExit("refusing: the checkpoint's suffix differs from the verified pretrained blocks (not a frozen FZ copy)")
    new_lines, changed = [], []
    for k, dashes, v in lines:
        if k is None:
            new_lines.append(v); continue
        nv = v
        if k == "clip_vision_suffix":
            nv = "False"
        elif k in PATH_KEYS:
            if "_pfx10" not in v:
                raise SystemExit(f"refusing: {k} does not point into a _pfx10 cache: {v}")
            nv = v.replace("_pfx10", "", 1)
            if not os.path.exists(nv):
                raise SystemExit(f"refusing: donor path missing: {nv}")
        if nv != v:
            changed.append({"key": k, "from": v, "to": nv})
        pad = max(3, len(dashes) + len(v) - len(nv))
        new_lines.append(f"{k}{'-' * pad}{nv}")
    os.makedirs(a.out_dir, exist_ok=True)
    open(os.path.join(a.out_dir, "args.txt"), "w").write("\n".join(new_lines) + "\n")
    stripped = {k: v for k, v in sd.items() if not k.startswith("clip_vision_suffix.")}
    dst = os.path.join(a.out_dir, "model_state_dict.pth"); torch.save(stripped, dst)
    shutil.copy2(rt, os.path.join(a.out_dir, "source_runtime_sidecar.json"))      # provenance only
    src_sha = sha(src); write_control_sidecar(rtj, dst, src, src_sha)
    r_src = resolution(src, os.path.join(a.ckpt_dir, "args.txt")); r_ctl = resolution(dst, os.path.join(a.out_dir, "args.txt"))
    if (r_src["epoch"], r_src["effective_sinkhorn_epsilon"], r_src["sinkhorn_schedule_horizon"]) != (r_ctl["epoch"], r_ctl["effective_sinkhorn_epsilon"], r_ctl["sinkhorn_schedule_horizon"]):
        json.dump({"status": "FAILED", "source_resolution": r_src, "control_resolution": r_ctl}, open(os.path.join(a.out_dir, "FAILED_control.json"), "w"), indent=1)
        raise SystemExit("refusing: the control resolves to another epoch / epsilon than the source")
    man = {"source_ckpt": src, "source_ckpt_sha256": src_sha, "source_args_sha256": sha(os.path.join(a.ckpt_dir, "args.txt")),
           "control_ckpt_sha256": sha(dst), "source_runtime_sidecar_sha256": sha(rt), "control_runtime_sidecar_sha256": sha(dst + ".runtime.json"),
           "source_resolution": r_src, "control_resolution": r_ctl,
           "note": "evaluation-only derivative: same non-suffix trained state as the source; not a byte-identical checkpoint",
           "removed_keys": keys, "kept_keys": len(stripped), "args_changed": changed,
           "verified_identity": {k: ident[k] for k in ("revision", "weight_sha256", "config_sha256", "identity_sha256")},
           "builder": os.path.abspath(__file__), "builder_sha256": sha(os.path.abspath(__file__))}
    json.dump(man, open(os.path.join(a.out_dir, "control_manifest.json"), "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("removed_keys", "kept_keys", "args_changed")}, indent=1)[:3000])


if __name__ == "__main__":
    main()
