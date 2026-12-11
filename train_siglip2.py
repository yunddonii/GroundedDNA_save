"""Training loop for the SigLIP2 + semantic-OT + DNA-codon model.

Mirrors the structure of legacy `train.py` (now archived under `backup/`):
    - argparse-driven Config (re-uses repo's `config.py`)
    - explicit module instantiation (no Lightning)
    - per-group lr in optimizer (`backbone_lr`, `proj_lr`)
    - `one_epoch(train, loader, epoch)` inner function
    - per-epoch CSV logger + tqdm + SummaryWriter
    - state_dict save with the same `args.save_model_state_path` pattern

Required batch keys provided by `dataloaders.ImgRtvCIFAR10` /
`dataloaders.ImgRtvDataset`:
    img                   FloatTensor [B, 3, H, W]                (raw pixel mode)
    part_input_ids        LongTensor  [B, M=6, L]                 (Qwen text tokens)
    part_attention_mask   Tensor      [B, M=6, L]
    label                 LongTensor  [B, n_class]                (one-hot or multi-hot)
  --or, when `siglip2_feature_cache_dir` is set, the cached-features fast path:
    cached_visual_tokens_raw   FloatTensor [B, 196, H_v]
    cached_visual_global       FloatTensor [B, D_proj]
    cached_text_part_raw       FloatTensor [B, 6, D_proj]
    has_text                   BoolTensor  [B]                    True = Qwen text valid
    cached_text_foil_raw       FloatTensor [B, 6, D_proj]         optional local foils
    cached_text_foil_valid     BoolTensor  [B, 6]                 C_global always false
    cached_text_foil_tokens    FloatTensor [B, 6, T, D_proj]      v185-matched foils
    cached_text_foil_token_mask BoolTensor [B, 6, T]
"""

import contextlib
import os
import json
import math
from typing import Optional
import torch
import numpy as np

import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

from dataloaders import load_dataset
from config import set_random_seed, Config

from model_siglip2 import SigLIP2SemanticOTModel, train_routing_mode_conflicts, validate_codon_input_mix_args
from loss_siglip2  import DNACodonHashLoss
# All training-side utilities live under `dna_utils` so that this script does
# NOT depend on legacy `utils.py` (which transitively pulls in DWKM /
# sinkhornbarycenters that are not used by the SigLIP2 framework).
from dna_utils import (
    EpochCSVLogger,
    get_transform,
    print_one_epoch_info,
    get_summarywriter,
)


os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


def _set_epoch_training_mode(model, criterion, training: bool) -> None:
    """Keep model and stateful loss modules on the same train/eval boundary."""
    model.train(bool(training))
    criterion.train(bool(training))


def _raise_mid_eval_if_campaign(args, error: Exception) -> None:
    """A Phase-3 cell may not turn a failed selection metric into rc=0."""
    if getattr(args, "_phase3_campaign_binding", None) is not None:
        raise error


def _phase3_terminal_checkpoint_only(args) -> bool:
    """Phase-3 selects from terminal CSV evidence, never best-file bytes.

    The immutable campaign binding is the opt-in boundary.  Direct/legacy
    trainer invocations therefore retain their historical best-checkpoint
    lifecycle, while an admitted Phase-3 cell avoids serializing a second copy
    of the (large) frozen backbone.  The best metric/epoch are still tracked in
    memory and written to the CSV exactly as before.
    """
    return getattr(args, "_phase3_campaign_binding", None) is not None


def _canonical_phase3_tokenizer_json(value) -> str:
    """Undo the one literal quote layer left by unquoted EXTRA_ARGS."""
    import json
    raw = str(value or "")
    if len(raw) >= 2 and raw[0] == raw[-1] == "'":
        raw = raw[1:-1]
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("tokenizer SHA authority must be a JSON object")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _phase3_input_authority_from_args(args):
    """Stats-verify the launcher-admitted seal before any model/GPU work."""
    path = getattr(args, "phase3_input_seal", None)
    fields = (
        "phase3_input_seal_sha256", "phase3_input_aggregate_sha256",
        "phase3_split_identity_sha256", "phase3_hf_identity_sha256",
        "clip_snapshot_dir", "clip_snapshot_revision",
        "clip_snapshot_weight_file", "clip_snapshot_weight_sha256",
        "clip_snapshot_config_sha256",
        "clip_snapshot_tokenizers_sha256_json",
    )
    present = bool(path) or any(getattr(args, name, None) for name in fields)
    if not present:
        return None
    if not path or any(not getattr(args, name, None) for name in fields):
        missing = [name for name in ("phase3_input_seal", *fields)
                   if not getattr(args, name, None)]
        raise RuntimeError(f"incomplete Phase-3 input/HF authority: {missing}")
    from scripts.seal_phase3_inputs import (
        SealError, authority_from_verified_seal, assert_runtime_paths,
        verify_seal_stats,
    )
    try:
        sealed = verify_seal_stats(
            path,
            expected_aggregate_sha256=args.phase3_input_aggregate_sha256,
        )
        authority = authority_from_verified_seal(path, sealed)
        expected = {
            "seal_file_sha256": args.phase3_input_seal_sha256,
            "aggregate_sha256": args.phase3_input_aggregate_sha256,
            "split_identity_sha256": args.phase3_split_identity_sha256,
            "hf_identity_sha256": args.phase3_hf_identity_sha256,
        }
        actual = {
            "seal_file_sha256": authority["seal_file_sha256"],
            "aggregate_sha256": authority["aggregate_sha256"],
            "split_identity_sha256": authority["split_identity_sha256"],
            "hf_identity_sha256": authority["hf_runtime"]["identity_sha256"],
        }
        wrong = {name: (expected[name], actual[name]) for name in expected
                 if expected[name] != actual[name]}
        if wrong:
            raise SealError(f"trainer authority digest mismatch: {wrong}")
        stage = ("stage1" if str(getattr(args, "selection_mode", "")) == "select"
                 else "refit")
        dataset = {
            "CIFAR10": "cifar10", "Flickr25k": "flickr25k",
            "NUSWIDE": "nuswide", "MSCOCO": "mscoco",
        }.get(str(args.dataset))
        if dataset is None:
            raise SealError(f"unsupported Phase-3 trainer dataset {args.dataset!r}")
        assert_runtime_paths(
            authority, dataset=dataset, stage=stage,
            dataset_root=args.dataset_dir,
            feature_cache=args.siglip2_feature_cache_dir,
            qwen=args.qwen_text_cache_path,
            whitening=args.text_whiten_npz,
        )
        hf = authority["hf_runtime"]
        cli_hf = {
            "snapshot_dir": args.clip_snapshot_dir,
            "revision": args.clip_snapshot_revision,
            "weight_file": args.clip_snapshot_weight_file,
            "weight_sha256": args.clip_snapshot_weight_sha256,
            "config_sha256": args.clip_snapshot_config_sha256,
        }
        hf_wrong = {name: (value, hf.get(name)) for name, value in cli_hf.items()
                    if value != hf.get(name)}
        tokenizer_json = _canonical_phase3_tokenizer_json(
            args.clip_snapshot_tokenizers_sha256_json)
        args.clip_snapshot_tokenizers_sha256_json = tokenizer_json
        import json
        if json.loads(tokenizer_json) != \
                hf["tokenizer_files_sha256"]:
            hf_wrong["tokenizer_files_sha256"] = ("CLI", "seal")
        if hf_wrong:
            raise SealError(f"trainer CLIP authority differs from seal: {hf_wrong}")
    except (SealError, ValueError) as error:
        raise RuntimeError(f"Phase-3 input authority refused: {error}") from error
    args._phase3_input_authority = authority
    return authority


def _assert_phase3_runtime_rows(args, trainset, opt_idx, val_idx) -> None:
    authority = getattr(args, "_phase3_input_authority", None)
    if authority is None:
        return
    rows = getattr(trainset, "_feat_cache_rows", None)
    if rows is None:
        raise RuntimeError(
            "Phase-3 trainer dataset exposes no feature-cache row mapping"
        )
    from scripts.seal_phase3_inputs import assert_runtime_split_rows
    assert_runtime_split_rows(
        authority, dataset_to_cache_rows=rows,
        optimization_indices=opt_idx, validation_indices=val_idx,
    )


# ----------------------------- flat save-path helper

def _resolve_save_path(args: Config) -> str:
    """Build a flat result directory with a consistent naming schema.

    Schema:
        result/<date>+<dataset>_<setting>_<user_tag>+bs+<bs>+e+<epoch>+proj_lr+<lr>/

    The `<dataset>_<setting>_` prefix is auto-prepended (lowercased) so all
    run directories on disk are uniformly tagged with the dataset and
    split they correspond to. If `--tag` already starts with that prefix
    (e.g. legacy callers passed `--tag flickr25k_setting1_v18_xxx`), it is
    used verbatim to avoid double-prefixing.

    Schema artifacts inside the directory:
        model_state_dict.pth        (final-epoch checkpoint)
        criterion_state_dict.pth    (final; preserves EMA buffer)
        log.csv                     (per-epoch metrics, append mode)
        args.txt                    (Config.print_info dump)
        train/  val/                (tensorboard event subdirs)
        config.pt                   (Config.save_arg() output)
        extract_{db,query}.npz / evaluation_*.json
                                    (extraction & evaluation outputs)

    Trailing separator preserved so the legacy
    ``Config.print_info()`` line ``open(self.save_log_path + 'args.txt', ...)``
    (no separator between path and filename) resolves correctly.
    """
    auto_prefix = f"{str(args.dataset).lower()}_{str(args.setting)}"
    user_tag_parts = args.tag if args.tag is not None else []
    user_tag = "_".join(user_tag_parts) if user_tag_parts else ""
    if user_tag and user_tag.startswith(auto_prefix):
        full_tag = user_tag                              # already prefixed
    elif user_tag:
        full_tag = f"{auto_prefix}_{user_tag}"           # auto-prepend
    else:
        full_tag = auto_prefix                           # no user tag

    tag = f"{args.date}+{full_tag}"
    for k, v in [
        ("bs",      args.batch_size),
        ("e",       args.epoch),
        ("proj_lr", args.proj_lr),
    ]:
        tag = f"{tag}+{k}+{v}"

    # F08: the path above carries neither the seed, the geometry nor the
    # selection mode, so two runs differing only in those would land here
    # together and the second would overwrite the first -- which is what
    # happened on 2026-08-12, leaving directories whose args.txt and metrics
    # came from different processes. Claiming refuses that merge instead of
    # discovering it later from two seeds agreeing to full float precision.
    # A Phase-3 child validates the seal/HF handoff before it creates a result
    # directory, loads the model, or initializes CUDA.
    _phase3_input_authority_from_args(args)
    from dna_utils.run_identity import (
        RunIdentity, claim_run_dir, phase3_campaign_binding_from_env,
        release_run_dir, write_phase3_campaign_binding)
    # The claim is exclusive and held for the life of the process, so a second
    # cell cannot start writing here while this one runs. It is released at
    # normal interpreter exit, and synchronously below if publishing the
    # campaign witness fails, so a rejected launch cannot strand its claim.
    identity = RunIdentity.from_args(args)
    campaign_binding = phase3_campaign_binding_from_env(
        identity, actual_tag=user_tag)
    if campaign_binding is not None and not (
            bool(getattr(args, "final_epoch_eval", False))
            or bool(getattr(args, "keep_final_checkpoint", False))):
        raise RuntimeError(
            "A Phase-3 campaign suppresses non-authoritative best checkpoint "
            "files, so it must preserve the terminal checkpoint with "
            "--keep_final_checkpoint or --final_epoch_eval."
        )
    result_root = (campaign_binding["result_root"]
                   if campaign_binding is not None else os.path.join(
                       os.path.dirname(os.path.realpath(__file__)), "result"))
    base = os.path.join(result_root, tag)
    os.makedirs(base, exist_ok=True)
    claim_run_dir(base, identity,
                  resume=bool(getattr(args, "resume_run", False)))
    try:
        if campaign_binding is not None:
            write_phase3_campaign_binding(base, campaign_binding)
            # Runtime sidecars are produced much later, after training.  Keep
            # the exact trainer-owned witness in memory so both best and final
            # checkpoints carry the same launch-time cell binding.
            args._phase3_campaign_binding = campaign_binding
    except BaseException:
        # ``write_phase3_campaign_binding`` is deliberately O_EXCL.  A prior
        # immutable witness is a launch refusal, not a reason to leave this
        # process's otherwise-successful run-directory claim behind.
        release_run_dir(base)
        raise
    import atexit
    atexit.register(release_run_dir, base)
    return os.path.join(base, "")


# ----------------------------- mid-training retrieval eval helper

@torch.no_grad()
def _collect_split_data(model, loader, device, M: int, K_max: int):
    """v78a: single-pass sweep over `loader` (train loader expected) to
    collect, for each (m, k):
      - List of z_m vectors that landed in codeword k (for 2-means at split)
      - Collision pressure: average duplicate-group size of the full DNA
        code among samples that landed in (m, k).

    Returns:
        z_per_cw: nested list [M][K_max], each entry None or tensor [N_mk, D]
        collision_pressure: [M, K_max] tensor
    """
    from collections import Counter
    model.eval()
    z_chunks = [[[] for _ in range(K_max)] for _ in range(M)]
    full_codes = []           # list[tuple[int, int, int, int, int, int]] (cb indices per sample)
    cb_idx_per_sample = []    # list of np arrays [M] per sample
    for batch in loader:
        # Pick the right cached-feature key, mirroring the training loop's
        # paired-aug convention (cached_visual_tokens_aug0 / _aug1) when
        # available, else the un-augmented cache.
        if "cached_visual_tokens_aug0" in batch and "cached_visual_global_aug0" in batch:
            cached_vt = batch["cached_visual_tokens_aug0"].to(device)
            cached_vg = batch["cached_visual_global_aug0"].to(device)
        else:
            cached_vt = batch.get("cached_visual_tokens_raw", None)
            cached_vg = batch.get("cached_visual_global", None)
            if cached_vt is not None: cached_vt = cached_vt.to(device)
            if cached_vg is not None: cached_vg = cached_vg.to(device)
        cached_tp = batch.get("cached_text_part_raw", None)
        cached_ht = batch.get("cached_has_text", None)
        if cached_tp is not None: cached_tp = cached_tp.to(device)
        if cached_ht is not None: cached_ht = cached_ht.to(device)
        out = model(
            cached_visual_tokens_raw=cached_vt,
            cached_visual_global   =cached_vg,
            cached_text_part_raw   =cached_tp,
            cached_has_text        =cached_ht,
            return_routing=True,
        )
        z   = out["semantic_visual_tokens"].detach()   # [B, M, D]
        cbi = out["codebook_indices"].detach()         # [B, M]
        B = z.shape[0]
        for b in range(B):
            for m in range(M):
                k = int(cbi[b, m].item())
                z_chunks[m][k].append(z[b, m].cpu())
            full_codes.append(tuple(int(x) for x in cbi[b].tolist()))
            cb_idx_per_sample.append(cbi[b].cpu().numpy())
    # collation: stack per (m, k)
    z_per_cw: list = [[None] * K_max for _ in range(M)]
    for m in range(M):
        for k in range(K_max):
            if z_chunks[m][k]:
                z_per_cw[m][k] = torch.stack(z_chunks[m][k], dim=0)
    # collision pressure: for each sample, group-size minus 1 (excluding self)
    code_counts = Counter(full_codes)
    cp = torch.zeros(M, K_max)
    cp_cnt = torch.zeros(M, K_max)
    for sample_cb, code in zip(cb_idx_per_sample, full_codes):
        gs = code_counts[code]               # group size including self
        for m in range(M):
            k = int(sample_cb[m])
            cp[m, k]    += float(gs)
            cp_cnt[m, k] += 1.0
    cp = cp / cp_cnt.clamp_min(1.0)          # average group size per (m, k)
    return z_per_cw, cp


def _weighted_grad_norm(weight, loss, params) -> float:
    """(2026-11-17, stage V8) L2 norm of d(weight * loss) / d(params) for the one-time first-batch report; 0.0 when the loss carries no
    graph (e.g. the detached zero of a batch without any caption-relation positive), when the weight is 0, or when no parameter is
    reached. retain_graph=True: the training backward that follows is unaffected."""
    params = [q for q in params if q.requires_grad]
    if not (torch.is_tensor(loss) and loss.requires_grad) or float(weight) == 0.0 or not params:
        return 0.0
    gs = [g for g in torch.autograd.grad(float(weight) * loss, params, retain_graph=True, allow_unused=True) if g is not None]
    return float(torch.sqrt(sum((g.float() ** 2).sum() for g in gs))) if gs else 0.0


def _build_active_loss_types(args) -> list:
    """Return ONLY the loss-dict keys that correspond to active losses for
    this run. "Active" = the gating lambda is > 0 OR the structural flag
    that turns the loss on is set.

    Goal: stop polluting log.csv / tensorboard with always-zero columns
    for losses that are turned off, and stop SILENTLY dropping newly-added
    losses (v119 CIBHash, v121 SwAV-assign, v123 codeword text proto, ...)
    that the legacy hardcoded list did not know about.

    Conventions:
      - 'loss' (total) and the two routing diagnostics are always logged.
      - Sub-component scalars (e.g. loss_entropy / loss_base_balance for
        loss_dna; loss_cb_balance / loss_cb_uncorr for loss_bu;
        eff_lambda_codeword_codon_sinkhorn for the bij; the text-cluster
        and text-codon-rel diagnostics) are emitted together with their
        parent loss.
    """
    def _on(name: str) -> bool:
        return float(getattr(args, name, 0.0)) > 0.0

    def _flag(name: str) -> bool:
        return bool(getattr(args, name, False))

    keys: list = ['loss']

    # ---- core VQ / quantization commitments
    if _on('lambda_vq'):    keys.append('loss_vq')
    if _on('lambda_quant'): keys.append('loss_quant')

    # ---- DNA + base regularizers
    if _on('lambda_anchor'): keys.append('loss_anchor')
    if _on('lambda_dna'):
        keys.extend(['loss_dna', 'loss_entropy', 'loss_base_balance'])
    if _on('lambda_bu'):
        keys.extend(['loss_bu', 'loss_cb_balance', 'loss_cb_uncorr'])

    # ---- hash / text-hash supervision
    if _on('lambda_hash'):              keys.append('loss_hash')
    if _on('lambda_hash_hard'):         keys.append('loss_hash_hard')
    # loss_text_hash (MSE / swap form) and loss_text_hash_ntxent_add (v100
    # additive InfoNCE form) are SEPARATE dict keys in the loss output.
    # Emit each only when its own lambda is on so the CSV column reflects
    # the actual value being optimized.
    if _on('lambda_text_hash'):
        keys.append('loss_text_hash')
    if _on('lambda_text_hash_ntxent'):
        keys.append('loss_text_hash_ntxent_add')
        if _on('text_hash_counterfactual_weight'):
            keys.extend([
                'loss_text_hash_counterfactual',
                'counterfactual_pos_sim',
                'counterfactual_foil_sim',
                'counterfactual_margin_violation',
                'counterfactual_codeword_flip',
                'counterfactual_valid_ratio',
            ])
    if _on('lambda_cw_xmodal'):         keys.append('loss_cw_xmodal')
    # loss_xmodal_commit (cross-modal codeword commitment; a load-bearing
    # text-supervision term in the cross-dataset champion at lambda 0.05-0.10)
    # is a SEPARATE dict key from loss_cw_xmodal. It was previously summed into
    # the total but never logged, leaving its per-epoch curve invisible.
    if _on('lambda_xmodal_commit'):     keys.append('loss_xmodal_commit')
    # TD (2026-10-07): text-dropout path consistency; column exists only
    # when its lambda is on so log.csv stays bit-identical otherwise.
    if _on('lambda_path_consistency'):  keys.append('path_consistency')
    # (2026-10-08, Stage 3-C) image-conditioned anchors: fidelity + SS probability
    # columns only when the source is on (log.csv bit-identical otherwise).
    if str(getattr(args, 'anchor_source', 'codebook_mean') or 'codebook_mean') != 'codebook_mean':
        keys.extend(['anchor_fidelity', 'anchor_ss_p'])
    # (2026-10-22, addendum Y) student-routed scheduled sampling: probability + realised fraction
    if str(getattr(args, 'anchor_ss_source', 'image') or 'image') == 'free_router':
        keys.extend(['anchor_ss_p', 'student_routed_frac'])
    if _on('lambda_anchor_pred'):       keys.append('loss_anchor_pred')
    if _on('lambda_plan_distill'):      keys.extend(['loss_plan_distill', 'free_plan_agree'])   # (Stage PD)
    if str(getattr(args, 'plan_distill_select', 'all') or 'all') == 'kl_lowest':
        keys.append('plan_distill_kept_frac')                                               # (addendum Z)
    if _on('lambda_ground_distill'):    keys.append('loss_ground_distill')                  # (addendum AB)
    if _on('lambda_anchor_distill'):    keys.extend(['loss_anchor_distill', 'free_anchor_cos'])  # (addendum I)
    if bool(getattr(args, 'anchor_mix', False)): keys.append('anchor_mix_alpha')
    if _on('lambda_sim_spread'):        keys.append('loss_sim_spread')
    if _on('lambda_bio_constraint'):    keys.append('loss_bio_constraint')
    if _on('lambda_codon_joint'):       keys.append('loss_codon_joint')
    if _on('lambda_mec'):               keys.extend(['loss_mec', 'mec_acc'])   # (b-1)
    if _on('lambda_role'):              keys.append('loss_role')             # (P4)
    if _on('lambda_concept'):           keys.append('loss_concept')          # (stage 7, A)
    if _on('lambda_caption_relation'):  keys.extend(['loss_caption_relation', 'caption_relation_coverage'])   # (2026-11-17, V8)
    if str(getattr(args, 'text_hash_ntxent_view', 'aug')) == 'clean':  keys.append('text_hash_clean_discriminative')   # (2026-11-19)
    if _on('lambda_slot_recon'):        # (2026-11-23, stage V8 R7 SDC)
        keys.extend(['loss_slot_recon', 'slot_recon_l0', 'slot_recon_shuffled', 'slot_recon_active'])
    if str(getattr(args, 'routing_pool_mode', 'soft') or 'soft') == 'hard_top1':   # (2026-11-23, R7 HPL) model outputs (routing_ keys)
        keys.extend(['routing_pool_empty_frac', 'routing_pool_moved_mass']
                    + [f'routing_pool_empty_frac_s{m}' for m in (1, 2, 3, 4)] + [f'routing_pool_slot_share_s{m}' for m in (1, 2, 3, 4)])
    if str(getattr(args, 'codon_input_mix', 'top1') or 'top1') == 'top2_weighted':   # (2026-11-29, T2CT, D4) model outputs, flag on only
        keys.extend([f'codon_mix_{t}_{q}_s{m}' for t in ('img', 'txt') for q in ('w1', 'changed') for m in (1, 2, 3, 4)])
    if getattr(args, 'routing_dustbin_kappa', None) is not None:      # (2026-11-19, R6) model outputs, read like the other routing_ keys
        keys.extend(['routing_null_share', 'routing_null_share_student', 'routing_null_eligible_frac', 'routing_empty_local_frac'])
        if bool(getattr(args, 'null_to_global', False)):
            keys.append('routing_null_global_weight')
    if str(getattr(args, 'codon_bihalf', 'off') or 'off') == 'codeword':                                      # (2026-11-18, V8 BHC)
        keys.extend(['bihalf_changed', 'bihalf_maxshare', 'bihalf_maxshare_argmax', 'bihalf_split_rows'])
    if str(getattr(args, 'caption_relation_exclude', 'none') or 'none') == 'positive':                       # (2026-11-18, V8 RLX)
        keys.append('caption_relation_excluded')

    # ---- routing-side alignment
    if _on('lambda_wasserstein'): keys.append('loss_wasserstein')
    if _on('lambda_ortho_text'):  keys.append('loss_ortho_text')

    # ---- paired-aug NtXent on DNA codes (v29)
    if _flag('use_paired_aug_ntxent') and _on('lambda_ntxent'):
        keys.append('loss_ntxent')

    # ---- codeword-codon bijection family (v106 / v111 / v112)
    if _on('lambda_codeword_codon_sinkhorn'):
        keys.extend(['loss_codeword_codon_sinkhorn',
                     'eff_lambda_codeword_codon_sinkhorn'])
    if _on('lambda_text_cluster_codon_ot'):
        keys.extend(['loss_text_cluster_codon_ot',
                     'text_cluster_conf_mean',
                     'text_cluster_usage_entropy'])
    if _on('lambda_hierarchical_cluster_codon'):
        keys.append('loss_hierarchical_cluster_codon')
    if _on('lambda_proto_cluster_cos'):
        keys.append('loss_proto_cluster_cos')

    # ---- text-codon relational (v113)
    if _on('lambda_text_codon_rel'):
        keys.extend(['loss_text_codon_rel',
                     'text_codon_rel_pos_sim',
                     'text_codon_rel_neg_sim'])

    # ---- codeword text prototype CE (v123)
    if _on('lambda_codeword_text_proto'):
        keys.append('loss_codeword_text_proto')

    # ---- text-code KL (v144), routing-text (v172), text-codeword contrastive (v173)
    if _on('lambda_text_code_kl'):
        keys.append('loss_text_code_kl')
    if _on('lambda_routing_text'):
        keys.append('loss_routing_text')
    if _on('lambda_text_codeword_contrastive'):
        keys.append('loss_text_codeword_contrastive')
    if _on('lambda_text_preq_contrastive'):
        keys.append('loss_text_preq_contrastive')
    if _on('lambda_text_visual_hash_contrastive'):
        keys.append('loss_text_visual_hash_contrastive')

    # ---- CIBHash family (v119)
    if _on('lambda_cibhash_ntxent'):
        keys.append('loss_cibhash_ntxent')
    if (
        _on('lambda_cibhash_kl')
        and (
            str(getattr(args, 'cibhash_ntxent_source', 'continuous_code'))
            != 'visual_token'
            or _flag('cibhash_visual_token_bit_kl')
        )
    ):
        keys.append('loss_cibhash_kl')

    # ---- SwAV-style swapped balanced assignment (v121)
    if _on('lambda_swav_assign'):
        keys.append('loss_swav_assign')

    # ---- v66 per-codon text-anchored prototype CE
    if _flag('codon_text_anchor') and _on('lambda_codon_text_anchor'):
        keys.append('loss_text_anchor')

    # ---- reconstruction (v28)
    if _on('lambda_recon'):
        keys.append('loss_recon')

    # ---- hash reconstruction decoder (v70a)
    if _flag('use_hash_recon') and _on('lambda_hash_recon'):
        keys.append('loss_hash_recon')

    # ---- dual hash projection heads (v72a)
    if _flag('use_dual_hash_proj'):
        if _on('lambda_dual_semantic'):
            keys.append('loss_dual_semantic')
        if _on('lambda_dual_instance'):
            keys.append('loss_dual_instance')

    # ---- routing diagnostics: always informative
    keys.extend(['routing_mean_effective_k', 'routing_fraction_top1'])
    if _flag('routing_adaptive_topp_full_range'):                # (2026-12-09, stage TR) only with the flag
        keys.append('routing_fraction_all_slots')
    if _flag('routing_specificity_marginal'):
        keys.extend([
            'routing_visual_specificity_mean',
            'routing_visual_marginal_effective_ratio',
        ])
    if _flag('routing_centered_consensus_mask'):
        keys.extend([
            'routing_visual_consensus_mask_ratio',
            'routing_visual_consensus_remaining_ratio',
            'routing_visual_consensus_fallback',
        ])
    if _flag('routing_cls_verified_consensus_mask'):
        keys.extend([
            'routing_visual_consensus_candidate_ratio',
            'routing_visual_cls_low_ratio',
            'routing_visual_consensus_mask_ratio',
            'routing_visual_consensus_remaining_ratio',
            'routing_visual_consensus_fallback',
        ])
    if _flag('bidirectional_token_prune'):
        keys.extend([
            'bidirectional_visual_keep_ratio_per_slot',
            'bidirectional_visual_union_keep_ratio',
            'bidirectional_text_keep_ratio_per_slot',
        ])
    if _flag('soft_visual_grounded_text_pool'):
        keys.append('soft_grounded_text_attention_entropy')
    if _flag('cosine_visual_grounded_text_pool'):
        keys.extend([
            'cosine_grounded_text_attention_entropy',
            'cosine_grounded_text_effective_support',
            'cosine_grounded_text_gate_mean',
            'cosine_grounded_text_gate_abs_mean',
        ])

    # de-dupe while preserving order (defensive)
    seen = set()
    return [k for k in keys if not (k in seen or seen.add(k))]


def _mid_train_eval(model, loader, device, distance_mode: str, codebook_size: int,
                    map_at_r: Optional[int] = None,
                    db_loader=None):
    """Quick retrieval + collapse eval on a single split.

    Uses `extraction_siglip2.encode_split` + `evaluation_siglip2.evaluate_*` so
    that mid-training metrics are computed by the SAME functions used at
    final evaluation -- no metric drift between checkpoints.

    Two modes:
      * db_loader is None (legacy): the split is both query and db, with
        self-match removed. Runs on the official test split -- this is the
        LEAKY path, kept only for --val_split_ratio 0.0 runs.
      * db_loader given (P0 protocol): `loader` is the held-out val_query and
        `db_loader` is the disjoint optimization-train db, mirroring the real
        query-vs-database task. No self-match removal (splits are disjoint).
    """
    from extraction_siglip2 import encode_split
    from evaluation_siglip2 import evaluate_retrieval, evaluate_code_collapse

    was_training = model.training
    model.eval()
    try:
        ext = encode_split(model, loader, device, split_name="mid-eval")
        ext_db = (
            ext if db_loader is None
            else encode_split(model, db_loader, device, split_name="mid-eval-db")
        )
    finally:
        if was_training:
            model.train()
    retrieval = evaluate_retrieval(
        ext, ext_db,
        distance_mode=distance_mode,
        precision_at_k_list=(1, 5, 10, 50, 100),
        remove_self_match=(db_loader is None),
        map_at_r=map_at_r,
    )
    collapse = evaluate_code_collapse(ext_db, codebook_size=codebook_size)
    return retrieval, collapse


def _validate_u2_args(args) -> None:
    """(2026-11-13, stage V7 U2) rigid text-anchored local banks and the W-free text_code_kl target.
    Defaults (no npz, target own_text) always pass. Refused: anything that writes, reshapes or re-initialises the local
    banks, and a caption_centroid target outside the path it was designed for."""
    npz = getattr(args, "u2_local_codebook_npz", None)
    target = str(getattr(args, "text_code_kl_target", "own_text") or "own_text")
    sphere = bool(getattr(args, "u2_sphere_local", False))
    if not npz:
        if target != "own_text":
            raise ValueError("--text_code_kl_target caption_centroid needs --u2_local_codebook_npz")
        if sphere:
            raise ValueError("--u2_sphere_local needs --u2_local_codebook_npz")
        return
    if not os.path.isfile(npz):
        raise ValueError(f"--u2_local_codebook_npz {npz!r} is not a file")
    bad = []
    if str(getattr(args, "codebook_update", "gradient")) != "ema":
        bad.append("--codebook_update must be ema")
    if bool(getattr(args, "share_codebook", False)):
        bad.append("--share_codebook")
    if int(getattr(args, "codebook_K_max", 0) or 0) not in (0, int(getattr(args, "codebook_size", 0) or 0)):
        bad.append("--codebook_K_max (adaptive K)")
    if float(getattr(args, "codebook_repel_strength", 0.0) or 0.0) > 0.0:
        bad.append("--codebook_repel_strength")
    if str(getattr(args, "text_init_codebook", "none") or "none") != "none":
        bad.append("--text_init_codebook")
    if str(getattr(args, "ema_writer", "caption") or "caption") != "caption":
        bad.append("--ema_writer notext")
    if getattr(args, "concept_codebook_npz", None):
        bad.append("--concept_codebook_npz")
    if bad:
        raise ValueError("--u2_local_codebook_npz cannot be combined with: " + "; ".join(bad))
    if sphere:
        # (2026-11-14, U2S) the projection must be the only transform between the routed token and the quantiser, and
        # nothing may read the quantiser input as if it were the raw token.
        sb = []
        if str(getattr(args, "vq_distance_mode", "euclidean") or "euclidean") != "euclidean":
            sb.append("--vq_distance_mode must be euclidean")
        if bool(getattr(args, "vq_loss_cosine", False)):
            sb.append("--vq_loss_cosine")
        if bool(getattr(args, "local_residual_quant", False)):
            sb.append("--local_residual_quant")
        if float(getattr(args, "routed_cls_add_gamma", 0.0) or 0.0) > 0.0:
            sb.append("--routed_cls_add_gamma")
        if str(getattr(args, "text_inject_train_only", "none") or "none") != "none":
            sb.append("--text_inject_train_only")
        if bool(getattr(args, "pq_slot_subspace", False)):
            sb.append("--pq_slot_subspace")
        if bool(getattr(args, "quant_center_local", False)):
            sb.append("--quant_center_local")
        if str(getattr(args, "codon_input_source", "quantized") or "quantized") != "quantized":
            sb.append("--codon_input_source must be quantized")
        if float(getattr(args, "codon_residual_gamma", 0.0) or 0.0) > 0.0:
            sb.append("--codon_residual_gamma")
        if bool(getattr(args, "codon_text_anchor", False)):
            sb.append("--codon_text_anchor")
        if bool(getattr(args, "mm_ema", False)):
            sb.append("--mm_ema")
        if float(getattr(args, "lambda_cw_xmodal", 0.0) or 0.0) > 0.0:
            sb.append("--lambda_cw_xmodal")
        if sb:
            raise ValueError("--u2_sphere_local cannot be combined with: " + "; ".join(sb))
    if target == "caption_centroid":
        why = []
        if not float(getattr(args, "lambda_text_code_kl", 0.0) or 0.0) > 0.0:
            why.append("--lambda_text_code_kl must be > 0")
        if not bool(getattr(args, "text_code_kl_skip_global", False)):
            why.append("--text_code_kl_skip_global is required (the target covers the local slots only)")
        if float(getattr(args, "text_code_kl_share", 0.0) or 0.0) > 0.0:
            why.append("--text_code_kl_share")
        if str(getattr(args, "text_code_kl_path", "text") or "text") != "text":
            why.append("--text_code_kl_path must be text")
        if why:
            raise ValueError("--text_code_kl_target caption_centroid: " + "; ".join(why))


def _validate_ema_writer_args(args) -> None:
    """(2026-11-01, DW) --ema_writer notext: the local slots' EMA statistics come from a caption-free prepass of the
    same view. Refused combinations keep the write source single (no mixture with other caption-free training
    forwards) and the quantizer input untransformed. The default ('caption') always passes."""
    w = str(getattr(args, "ema_writer", "caption") or "caption")
    if w not in ("caption", "notext"):
        raise ValueError(f"--ema_writer must be caption or notext, got {w!r}")
    if w == "caption":
        return
    bad = []
    if str(getattr(args, "codebook_update", "ema")) != "ema":
        bad.append("--codebook_update must be ema")
    if float(getattr(args, "lambda_path_consistency", 0.0) or 0.0) > 0.0 or float(getattr(args, "text_dropout_p", 0.0) or 0.0) > 0.0:
        bad.append("TD / path consistency (--lambda_path_consistency, --text_dropout_p)")
    if str(getattr(args, "text_code_kl_path", "text") or "text") == "notext":
        bad.append("--text_code_kl_path notext")
    if str(getattr(args, "cibhash_path", "text") or "text") in ("notext", "both"):
        bad.append("--cibhash_path notext|both")
    for flag in ("concept_label_ema", "share_codebook", "quant_center_local", "pq_slot_subspace", "disable_text_supervision"):
        if bool(getattr(args, flag, False)):
            bad.append(f"--{flag}")
    if bad:
        raise ValueError("--ema_writer notext cannot be combined with: " + "; ".join(bad))


def _dw_local_tokens(model, cached_vt, cached_vg):
    """(2026-11-01, DW) caption-free prepass of the SAME view in the model's current (train) mode with the current
    parameters: no gradient, the quantizer's EMA write and revival counter skipped once, nothing else changed.
    Returns the local slots' quantizer-input tokens [B, M-1, D] for the next caption-routed forward's EMA update."""
    if cached_vt is None:
        raise RuntimeError("--ema_writer notext needs cached visual features")
    model.quantizer._ema_skip_once = True
    try:
        with torch.no_grad():
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=cached_vt, cached_visual_global=cached_vg,
                      cached_text_part_raw=None, cached_has_text=None)
    finally:
        model.quantizer._ema_skip_once = False
    if o.get("routing_mode") not in _DEPLOYMENT_ROUTING_MODES:
        raise RuntimeError(f"[ema_writer] caption-free prepass returned routing_mode={o.get('routing_mode')!r}")
    return o["quantizer_input"][:, 1:].detach()


@contextlib.contextmanager
def _dw_writer(model, active, cached_vt, cached_vg):
    """(2026-11-01, DW) wrap ONE caption-routed training forward: hand the quantizer the caption-free local tokens of the
    same view (one-shot, consumed at the image VQ's EMA update); afterwards require that it was consumed and clear it,
    also when the forward raises. Inactive (default) = no prepass, nothing set."""
    if not active:
        yield
        return
    model.quantizer._ema_local_input = _dw_local_tokens(model, cached_vt, cached_vg)
    try:
        yield
    finally:
        left = getattr(model.quantizer, "_ema_local_input", None)
        model.quantizer._ema_local_input = None
    if left is not None:
        raise RuntimeError("[ema_writer] the caption-free EMA input was not consumed by the training forward")


def _validate_path_consistency_args(args) -> None:
    """TD (2026-10-07): startup validator for the text-dropout path-consistency
    arm. Runs as the FIRST statement of main() so a bad flag combination is
    refused before the seed is set, the model is built, any checkpoint is
    loaded or a DataLoader is created. Defaults (lambda 0.0) always pass.

    Refused combinations (all raise ValueError):
      * lambda > 0 with --disable_text_supervision: the teacher is the
        caption-routed forward, so the term would always be zero.
      * lambda > 0 with text_dropout_p outside (0, 1]: p == 0 means the
        student forward never runs (silently inert); p > 1 is not a
        probability.
      * path_consistency_tau <= 0: softmax temperature must be positive.
      * lambda > 0 with --eval_routing_mode text_prototype: the student is
        the codebook_mean (no-text) forward, which would then NOT be the
        routing that is served at evaluation.
    """
    lam = float(getattr(args, "lambda_path_consistency", 0.0))
    p   = float(getattr(args, "text_dropout_p", 0.0))
    tau = float(getattr(args, "path_consistency_tau", 0.5))
    if tau <= 0.0:
        raise ValueError(
            f"--path_consistency_tau must be > 0 (got {tau})"
        )
    if lam <= 0.0:
        return
    if bool(getattr(args, "disable_text_supervision", False)):
        raise ValueError(
            "--disable_text_supervision is incompatible with "
            "--lambda_path_consistency > 0 (the teacher is the caption-routed "
            "forward); use --lambda_path_consistency 0.0 for a strict no-text "
            "ablation"
        )
    if not (0.0 < p <= 1.0):
        raise ValueError(
            "--lambda_path_consistency > 0 requires 0 < --text_dropout_p <= 1 "
            f"(got {p}); p = 0 would never run the no-text student forward"
        )
    if str(getattr(args, "eval_routing_mode", "codebook_mean")) == "text_prototype":
        raise ValueError(
            "--lambda_path_consistency > 0 is incompatible with "
            "--eval_routing_mode text_prototype: the student path is the "
            "codebook_mean (no-text) routing, which would not be the served path"
        )


# Backward-compatible alias (the first revision exposed only this name).
_refuse_path_consistency_without_text = _validate_path_consistency_args


def _validate_train_routing_mode_args(args) -> None:
    """(2026-10-07) startup validator for --train_routing_mode. Runs right
    after _validate_path_consistency_args, i.e. before the seed, the model,
    any checkpoint load or any DataLoader. The default ("text") always passes.

    Refused combinations under --train_routing_mode codebook_mean (ValueError):
      * --disable_text_supervision: text routing is already off in that
        ablation, so the flag would be a no-op; refuse rather than let a
        run record a routing mode it did not need.
      * any flag returned by model_siglip2.train_routing_mode_conflicts: the
        text-only routing features (--routing_text_evidence_*,
        --routing_token_ot_*, --route_global_text, --bidirectional_token_prune,
        --foreground_text_mask_topk_ratio, --routing_cls_verified_consensus_mask,
        --text_transform_routing_only, --router_type cross_attn) all feed
        caption-derived tensors INTO the router, so the run would be neither
        text routing nor deployment routing. --bidirectional_token_prune is
        in that set because its visual keep mask has no consumer outside the
        router (row mask, slot cost bias, prune-only routing matrix); its
        text-side re-pooling cannot be kept on its own without changing what
        "codebook_mean" routing means.
    """
    mode = str(getattr(args, "train_routing_mode", "text"))
    if mode not in ("text", "codebook_mean"):
        raise ValueError(
            f"--train_routing_mode must be 'text' or 'codebook_mean' (got {mode!r})"
        )
    if mode == "text":
        return
    if bool(getattr(args, "disable_text_supervision", False)):
        raise ValueError(
            "--train_routing_mode codebook_mean is pointless with "
            "--disable_text_supervision (that ablation already routes with "
            "codebook-mean anchors and has no text path); drop one of the two"
        )
    conflicts = train_routing_mode_conflicts(args)
    if conflicts:
        raise ValueError(
            "--train_routing_mode codebook_mean cannot be combined with "
            + "; ".join(conflicts)
        )


def _validate_anchor_source_args(args) -> None:
    """(2026-10-08, Stage 3-C) startup validator for the image-conditioned
    routing anchors. Runs right after _validate_train_routing_mode_args, i.e.
    before the seed, the model, any checkpoint load or any DataLoader. All
    defaults (anchor_source codebook_mean, p 0/0, no MIX, lambda 0) pass.

    Refused (ValueError):
      * --anchor_source memory|predictor with --disable_text_supervision (a strict
        no-text ablation must not read captions, not even a memory of them);
        with --bidirectional_token_prune / --use_text_token_attention (the memory
        rows are EOS-pooled raw caption features; those flags re-pool captions
        from tokens, so the anchor would not be in the trained caption space);
        with --eval_routing_mode text_prototype (two deployment anchor sources);
        with --text_embed_transform other than none|partial_whiten (the other
        transforms need the slot-0 caption, which the memory does not provide);
        with --text_transform_routing_only, --route_global_text or
        --router_type cross_attn (caption-only routing features).
      * --anchor_source predictor with --lambda_anchor_pred <= 0, and
        --lambda_anchor_pred > 0 without --anchor_source predictor.
      * scheduled sampling (p_start or p_end > 0) with --anchor_source
        codebook_mean (nothing to swap in) or --train_routing_mode codebook_mean
        (no caption query to swap out); p outside [0, 1]; --anchor_ss_horizon <= 0.
      * --anchor_mix with --anchor_source != codebook_mean (its deployment IS the
        codebook mean), with scheduled sampling, with --train_routing_mode
        codebook_mean, or --anchor_mix_horizon <= 0.
      * --anchor_memory_tau <= 0, --anchor_memory_topk < 0.
    """
    src = str(getattr(args, "anchor_source", "codebook_mean") or "codebook_mean")
    if src not in ("codebook_mean", "memory", "predictor"):
        raise ValueError(f"--anchor_source must be codebook_mean|memory|predictor (got {src!r})")
    p0 = float(getattr(args, "anchor_ss_p_start", 0.0) or 0.0)
    p1 = float(getattr(args, "anchor_ss_p_end", 0.0) or 0.0)
    lam = float(getattr(args, "lambda_anchor_pred", 0.0) or 0.0)
    mix = bool(getattr(args, "anchor_mix", False))
    tau = float(getattr(args, "anchor_memory_tau", 0.01) or 0.0)
    topk = int(getattr(args, "anchor_memory_topk", 0) or 0)
    ss_on = (p0 > 0.0) or (p1 > 0.0)
    if tau <= 0.0:
        raise ValueError(f"--anchor_memory_tau must be > 0 (got {tau})")
    if topk < 0:
        raise ValueError(f"--anchor_memory_topk must be >= 0 (got {topk})")
    for name, p in (("--anchor_ss_p_start", p0), ("--anchor_ss_p_end", p1)):
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"{name} must be in [0, 1] (got {p})")
    for name in ("anchor_ss_horizon", "anchor_mix_horizon"):
        h = getattr(args, name, None)
        if h is not None and int(h) <= 0:
            raise ValueError(f"--{name} must be > 0 when given (got {h})")
    if src != "codebook_mean":
        if bool(getattr(args, "disable_text_supervision", False)):
            raise ValueError(f"--anchor_source {src} is incompatible with --disable_text_supervision "
                             "(a strict no-text ablation must not read captions, not even a memory of them)")
        if bool(getattr(args, "bidirectional_token_prune", False)):
            raise ValueError(f"--anchor_source {src} is incompatible with --bidirectional_token_prune "
                             "(memory rows are EOS-pooled raw caption features)")
        if bool(getattr(args, "use_text_token_attention", False)):
            raise ValueError(f"--anchor_source {src} is incompatible with --use_text_token_attention")
        if str(getattr(args, "eval_routing_mode", "codebook_mean")) == "text_prototype":
            raise ValueError(f"--anchor_source {src} is incompatible with --eval_routing_mode text_prototype "
                             "(two deployment anchor sources)")
        tx = str(getattr(args, "text_embed_transform", "none") or "none")
        if tx not in ("none", "partial_whiten"):
            raise ValueError(f"--anchor_source {src} supports --text_embed_transform none|partial_whiten "
                             f"(got {tx!r})")
        for flag in ("text_transform_routing_only", "route_global_text"):
            if bool(getattr(args, flag, False)):
                raise ValueError(f"--anchor_source {src} is incompatible with --{flag}")
        if str(getattr(args, "router_type", "sinkhorn")) == "cross_attn":
            raise ValueError(f"--anchor_source {src} is incompatible with --router_type cross_attn")
    if src == "predictor" and lam <= 0.0:
        raise ValueError("--anchor_source predictor requires --lambda_anchor_pred > 0")
    if lam > 0.0 and src != "predictor":
        raise ValueError("--lambda_anchor_pred > 0 requires --anchor_source predictor")
    ss_src = str(getattr(args, "anchor_ss_source", "image") or "image")
    if ss_src not in ("image", "free_router"):
        raise ValueError(f"--anchor_ss_source must be image|free_router (got {ss_src!r})")
    if ss_src == "free_router":                              # (2026-10-22, addendum Y: D1 + D2)
        if not ss_on:
            raise ValueError("--anchor_ss_source free_router needs --anchor_ss_p_start/--anchor_ss_p_end > 0 (inert otherwise)")
        if str(getattr(args, "free_router", "none") or "none") != "anchors":
            raise ValueError("--anchor_ss_source free_router requires --free_router anchors (the student supplies the query)")
        if src != "codebook_mean":
            raise ValueError("--anchor_ss_source free_router requires --anchor_source codebook_mean (one deployment anchor source)")
        if bool(getattr(args, "disable_text_supervision", False)):
            raise ValueError("--anchor_ss_source free_router is incompatible with --disable_text_supervision")
    if ss_on:
        if src == "codebook_mean" and ss_src != "free_router":
            raise ValueError("--anchor_ss_p_start/--anchor_ss_p_end > 0 require --anchor_source memory|predictor "
                             "or --anchor_ss_source free_router")
        if src != "codebook_mean" and ss_src == "free_router":
            raise ValueError("--anchor_ss_source free_router requires --anchor_source codebook_mean")
        if str(getattr(args, "train_routing_mode", "text")) != "text":
            raise ValueError("--anchor_ss_p_start/--anchor_ss_p_end > 0 require --train_routing_mode text "
                             "(scheduled sampling swaps the caption routing query)")
    if mix:
        if src != "codebook_mean":
            raise ValueError("--anchor_mix requires --anchor_source codebook_mean (its deployment anchor)")
        if ss_on:
            raise ValueError("--anchor_mix is exclusive with --anchor_ss_p_start/--anchor_ss_p_end")
        if str(getattr(args, "train_routing_mode", "text")) != "text":
            raise ValueError("--anchor_mix requires --train_routing_mode text")


def _validate_routing_key_source_args(args) -> None:
    """(2026-10-09, Stage S1) startup validator for --routing_key_source. Default
    "residual" always passes. packed_* needs the Sinkhorn router and refuses the
    routing-input features that would read the packed tokens differently
    (--residualize_visual_for_routing, --visual_adapter_after_router,
    --bidirectional_token_prune). The cache layout itself is checked by the model
    on the first forward (width 2*H_v)."""
    src = str(getattr(args, "routing_key_source", "residual") or "residual")
    if src not in ("residual", "packed_residual", "packed_dense"):
        raise ValueError(f"--routing_key_source must be residual|packed_residual|packed_dense (got {src!r})")
    # (2026-10-09, Stage S1v) --patch_value_source dense needs a packed cache.
    pvs = str(getattr(args, "patch_value_source", "residual") or "residual")
    if pvs not in ("residual", "dense"):
        raise ValueError(f"--patch_value_source must be residual|dense (got {pvs!r})")
    if src == "residual":
        if pvs != "residual":
            raise ValueError("--patch_value_source dense needs --routing_key_source packed_residual or packed_dense")
        return
    if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":
        raise ValueError(f"--routing_key_source {src} supports --router_type sinkhorn only")
    for flag in ("residualize_visual_for_routing", "visual_adapter_after_router", "bidirectional_token_prune"):
        if bool(getattr(args, flag, False)):
            raise ValueError(f"--routing_key_source {src} is incompatible with --{flag}")


def _validate_routing_space_args(args) -> None:
    """(2026-10-25, stage V6 addenda AA / AB) startup validator for --routing_space and --lambda_ground_distill.
    Defaults (adapted, 0) always pass. Both read the dense half of a packed cache through the frozen CLIP head:
    they need --routing_key_source packed_*, a CLIP backbone, the Sinkhorn router, caption routing in training
    (--train_routing_mode text) and text supervision. clip_dense also needs --free_router anchors (the
    deployment anchors must live in the CLIP space), --axis_center none and no null centroid / global-caption
    route; the grounding loss needs --routing_space adapted (under clip_dense the plan has no trainable input).
    (2026-10-28, addendum PDT) also checks --routing_plan_detach_pool: Sinkhorn router, --lambda_wasserstein > 0,
    --routing_space adapted, and none of the pooling variants the detach does not cover.
    (2026-12-03, arm TSOT) --routing_sparse_ot_teacher_only: needs --routing_sparse_ot_gamma_per_eps and an active
    --routing_adaptive_topp (refused with --no_routing_adaptive_topp = SOT everywhere), caption routing in training
    (train_routing_mode text, text supervision), no --anchor_mix / scheduled sampling / --bidirectional_prune_only,
    --plan_distill_target postmask (Amendment 1); every other SOT refusal still applies."""
    space = str(getattr(args, "routing_space", "adapted") or "adapted")
    lam = float(getattr(args, "lambda_ground_distill", 0.0) or 0.0)
    _sot = getattr(args, "routing_sparse_ot_gamma_per_eps", None)
    # (2026-12-03, arm TSOT) --routing_sparse_ot_teacher_only: gamma reaches the caption-routed call only and replaces the
    # top-p mask there; caption-free calls keep the entropic plan + the confidence-adaptive top-p mask, so the mask must
    # stay ON (refused with --no_routing_adaptive_topp, which is the SOT-everywhere setting) and captions must route.
    _tsot = bool(getattr(args, "routing_sparse_ot_teacher_only", False))
    if _tsot and _sot is None:
        raise ValueError("--routing_sparse_ot_teacher_only requires --routing_sparse_ot_gamma_per_eps")
    if _sot is not None:
        # (2026-10-29, addendum SOT) the sparse plan replaces the routing mask; the solver covers relaxed slot marginals
        # and gamma >= 0.5 (checked to machine precision for gamma >= 10; here gamma at the smallest epsilon >= 1).
        sot = []
        if not float(_sot) > 0.0:
            sot.append("--routing_sparse_ot_gamma_per_eps must be > 0")
        if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":
            sot.append("--routing_sparse_ot_gamma_per_eps needs --router_type sinkhorn")
        if _tsot:
            if bool(getattr(args, "no_routing_adaptive_topp", False)):
                sot.append("--routing_sparse_ot_teacher_only with --no_routing_adaptive_topp is the SOT-everywhere setting "
                           "(caption-free calls would lose the top-p mask): drop one of the two")
            elif not bool(getattr(args, "routing_adaptive_topp", False)):
                sot.append("--routing_sparse_ot_teacher_only keeps the top-p mask on caption-free calls: add --routing_adaptive_topp")
            for bad, name in (
                    (str(getattr(args, "train_routing_mode", "text")) != "text", "--train_routing_mode other than text"),
                    (bool(getattr(args, "disable_text_supervision", False)), "--disable_text_supervision"),
                    (bool(getattr(args, "anchor_mix", False)), "--anchor_mix"),
                    (float(getattr(args, "anchor_ss_p_start", 0.0) or 0.0) > 0.0
                     or float(getattr(args, "anchor_ss_p_end", 0.0) or 0.0) > 0.0,
                     "--anchor_ss_p_start/--anchor_ss_p_end > 0 (rows of one caption-routed call would be routed by other anchors)"),
                    (bool(getattr(args, "bidirectional_prune_only", False)), "--bidirectional_prune_only")):
                if bad:
                    sot.append(f"--routing_sparse_ot_teacher_only does not combine with {name}")
            # (Amendment 1, item 2) the distillation target is the plan the teacher pools with: the sparse plan
            if str(getattr(args, "plan_distill_target", "premask") or "premask") != "postmask":
                sot.append("--routing_sparse_ot_teacher_only needs --plan_distill_target postmask (the sparse teacher plan is the target)")
        elif bool(getattr(args, "routing_adaptive_topp", False)) and not bool(getattr(args, "no_routing_adaptive_topp", False)):
            sot.append("--routing_sparse_ot_gamma_per_eps replaces the top-p mask: add --no_routing_adaptive_topp")
        for flag in ("routing_topk", "routing_topp"):
            if getattr(args, flag, None) is not None:
                sot.append(f"--routing_sparse_ot_gamma_per_eps does not combine with --{flag}")
        for flag in ("routing_ambiguity_topk", "routing_perplexity_topk", "routing_codebook_choice",
                     "routing_specificity_marginal", "routing_centered_consensus_mask",
                     "routing_cls_verified_consensus_mask", "use_null_centroid", "routing_hard"):
            if bool(getattr(args, flag, False)):
                sot.append(f"--routing_sparse_ot_gamma_per_eps does not combine with --{flag}")
        if getattr(args, "sinkhorn_lambda_b", None) is None:
            sot.append("--routing_sparse_ot_gamma_per_eps needs --sinkhorn_lambda_b (relaxed slot marginal)")
        _ei, _ef = getattr(args, "sinkhorn_epsilon_init", None), getattr(args, "sinkhorn_epsilon_final", None)
        _eps_min = min(float(_ei), float(_ef)) if (_ei is not None and _ef is not None) \
            else float(getattr(args, "sinkhorn_temperature", 0.05))
        if float(_sot) > 0.0 and float(_sot) * _eps_min < 1.0:
            sot.append(f"--routing_sparse_ot_gamma_per_eps x the smallest epsilon ({float(_sot) * _eps_min:g}) must be >= 1")
        if sot:
            raise ValueError("; ".join(sot))
    if bool(getattr(args, "routing_plan_detach_pool", False)):
        # (2026-10-28, addendum PDT) the detach covers the default local pooling only, and the plan's only remaining
        # training signal is the Wasserstein term.
        pdt = []
        if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":
            pdt.append("--routing_plan_detach_pool needs --router_type sinkhorn")
        if float(getattr(args, "lambda_wasserstein", 0.0) or 0.0) <= 0.0:
            pdt.append("--routing_plan_detach_pool needs --lambda_wasserstein > 0 (otherwise the plan has no training signal)")
        if space != "adapted":
            pdt.append("--routing_plan_detach_pool needs --routing_space adapted (under clip_dense the plan has no trainable input)")
        for flag in ("slot_sequential_residual", "use_per_cb_attn_pool", "route_global_text"):
            if bool(getattr(args, flag, False)):
                pdt.append(f"--routing_plan_detach_pool does not cover --{flag}")
        if pdt:
            raise ValueError("; ".join(pdt))
    if space not in ("adapted", "clip_dense"):
        raise ValueError(f"--routing_space must be adapted|clip_dense (got {space!r})")
    if lam < 0.0:
        raise ValueError(f"--lambda_ground_distill must be >= 0 (got {lam})")
    if space == "adapted" and lam == 0.0:
        return
    what = "--routing_space clip_dense" if space == "clip_dense" else "--lambda_ground_distill > 0"
    problems = []
    if space == "clip_dense" and lam > 0.0:
        problems.append("--lambda_ground_distill > 0 needs --routing_space adapted (under clip_dense the plan has no trainable input)")
    if str(getattr(args, "routing_key_source", "residual") or "residual") not in ("packed_residual", "packed_dense"):
        problems.append(f"{what} needs a packed cache: --routing_key_source packed_residual or packed_dense")
    if str(getattr(args, "backbone_type", "clip") or "clip") != "clip":
        problems.append(f"{what} needs --backbone_type clip")
    if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":
        problems.append(f"{what} needs --router_type sinkhorn")
    if str(getattr(args, "train_routing_mode", "text") or "text") != "text":
        problems.append(f"{what} needs --train_routing_mode text")
    if bool(getattr(args, "disable_text_supervision", False)):
        problems.append(f"{what} is incompatible with --disable_text_supervision")
    for flag in ("use_null_centroid", "route_global_text"):
        if bool(getattr(args, flag, False)):
            problems.append(f"{what} is incompatible with --{flag}")
    if space == "clip_dense":
        if str(getattr(args, "free_router", "none") or "none") != "anchors":
            problems.append("--routing_space clip_dense requires --free_router anchors")
        if str(getattr(args, "axis_center", "none") or "none") != "none":
            problems.append("--routing_space clip_dense requires --axis_center none")
    if problems:
        raise ValueError("; ".join(problems))


def _anchor_schedule_t(epoch: int, args) -> float:
    """Normalised position in [0, 1] of `epoch` on the Stage 3-C schedules.
    Horizon H: --anchor_ss_horizon / --anchor_mix_horizon (whichever is set)
    -> --sinkhorn_schedule_horizon -> --epoch; t hits 1 at epoch H-1."""
    H = getattr(args, "anchor_ss_horizon", None) or getattr(args, "anchor_mix_horizon", None) \
        or getattr(args, "sinkhorn_schedule_horizon", None) or getattr(args, "epoch", 1)
    H = max(int(H), 1)
    return min(1.0, max(0.0, float(epoch) / float(max(1, H - 1))))


def _anchor_ss_p_for_epoch(epoch: int, args) -> float:
    """Scheduled-sampling probability at `epoch`: p_start -> p_end over the horizon,
    linear or inverse-sigmoid (S-curve with the same endpoints)."""
    p0 = float(getattr(args, "anchor_ss_p_start", 0.0) or 0.0)
    p1 = float(getattr(args, "anchor_ss_p_end", 0.0) or 0.0)
    if p0 <= 0.0 and p1 <= 0.0:
        return 0.0
    t = _anchor_schedule_t(epoch, args)
    if str(getattr(args, "anchor_ss_schedule", "linear")) == "inv_sigmoid":
        a = 10.0
        sig = lambda x: 1.0 / (1.0 + math.exp(-x))
        t = (sig((t - 0.5) * a) - sig(-0.5 * a)) / (sig(0.5 * a) - sig(-0.5 * a))
    return p0 + (p1 - p0) * t


def _anchor_mix_alpha_for_epoch(epoch: int, args) -> float:
    """MIX blend weight on the caption query: 1 -> 0 over the horizon."""
    if not bool(getattr(args, "anchor_mix", False)):
        return 1.0
    return 1.0 - _anchor_schedule_t(epoch, args)


def _validate_text_code_kl_share_args(args) -> None:
    """(2026-10-12, K1') startup validator for the text_code_kl soft-sharing
    flags and the 'notext' path. Runs right after _validate_routing_key_source_args,
    before the seed, the model, any checkpoint load or any DataLoader. Defaults
    (share 0.0, path 'text') always pass.

    Refused (ValueError):
      * share outside [0, 1);
      * share > 0 with lambda_text_code_kl == 0 (the flag would be inert) or
        with share_tau <= 0 (no temperature);
      * path 'notext' with lambda_text_code_kl == 0 (inert), with
        --disable_text_supervision (no caption side), with --train_routing_mode
        codebook_mean (the caption path already routes as deployment, the extra
        forward would duplicate it), with --lambda_path_consistency > 0 (both
        arms own the extra no-text forward; keep them distinct), or with
        --eval_routing_mode text_prototype (the extra forward would not be the
        served routing).
    """
    share = float(getattr(args, "text_code_kl_share", 0.0))
    tau = float(getattr(args, "text_code_kl_share_tau", 0.0))
    path = str(getattr(args, "text_code_kl_path", "text") or "text")
    lam = float(getattr(args, "lambda_text_code_kl", 0.0))
    problems = []
    if not (0.0 <= share < 1.0):
        problems.append(f"--text_code_kl_share must be in [0, 1) (got {share})")
    if share > 0.0 and lam <= 0.0:
        problems.append("--text_code_kl_share > 0 requires --lambda_text_code_kl > 0 (the flag would be inert)")
    if share > 0.0 and tau <= 0.0:
        problems.append(f"--text_code_kl_share > 0 requires --text_code_kl_share_tau > 0 (got {tau})")
    if path not in ("text", "notext"):
        problems.append(f"--text_code_kl_path must be text|notext (got {path!r})")
    if path == "notext":
        if lam <= 0.0:
            problems.append("--text_code_kl_path notext requires --lambda_text_code_kl > 0 (the flag would be inert)")
        if bool(getattr(args, "disable_text_supervision", False)):
            problems.append("--text_code_kl_path notext is incompatible with --disable_text_supervision")
        if str(getattr(args, "train_routing_mode", "text")) == "codebook_mean":
            problems.append("--text_code_kl_path notext is incompatible with --train_routing_mode codebook_mean")
        if float(getattr(args, "lambda_path_consistency", 0.0)) > 0.0:
            problems.append("--text_code_kl_path notext is incompatible with --lambda_path_consistency > 0")
        if str(getattr(args, "eval_routing_mode", "codebook_mean")) == "text_prototype":
            problems.append("--text_code_kl_path notext is incompatible with --eval_routing_mode text_prototype")
    if problems:
        raise ValueError("; ".join(problems))


def _validate_ek_args(args) -> None:
    """(2026-12-08, stage EK) startup validator for --dna_entropy_weight and --text_code_kl_geometry; runs before the seed,
    the model or any loader. Defaults (1.0 / cosine) always pass."""
    problems = []
    w = float(getattr(args, "dna_entropy_weight", 1.0))
    if not math.isfinite(w) or w < 0.0:
        problems.append(f"--dna_entropy_weight must be finite and >= 0 (got {w})")
    elif w != 1.0 and float(getattr(args, "lambda_dna", 0.0)) <= 0.0:
        problems.append("--dna_entropy_weight != 1.0 needs --lambda_dna > 0 (otherwise it has no effect)")
    geo = str(getattr(args, "text_code_kl_geometry", "cosine") or "cosine")
    if geo not in ("cosine", "euclidean"):
        problems.append(f"--text_code_kl_geometry must be cosine or euclidean (got {geo!r})")
    elif geo == "euclidean":
        if str(getattr(args, "vq_distance_mode", "euclidean")) != "euclidean":
            problems.append("--text_code_kl_geometry euclidean needs --vq_distance_mode euclidean")
        if float(getattr(args, "lambda_text_code_kl", 0.0)) <= 0.0:
            problems.append("--text_code_kl_geometry euclidean needs --lambda_text_code_kl > 0 (otherwise it has no effect)")
        if float(getattr(args, "text_code_kl_share", 0.0)) > 0.0:
            problems.append("--text_code_kl_geometry euclidean is not defined with --text_code_kl_share > 0")
        if str(getattr(args, "text_code_kl_target", "own_text") or "own_text") != "own_text":
            problems.append("--text_code_kl_geometry euclidean is not defined with --text_code_kl_target other than own_text")
    if problems:
        raise ValueError("; ".join(problems))


def _validate_entropy_topk_args(args) -> None:
    """(2026-12-09, stage TK) startup validator for --routing_entropy_adaptive_topk; runs before the seed, the model or any
    loader. Off (default) always passes. On, it must be the only routing mask: the confidence-adaptive top-p mask must be off
    (--no_routing_adaptive_topp when --routing_adaptive_topp is given) and no other mask, sparse OT or dustbin may be set."""
    if not bool(getattr(args, "routing_entropy_adaptive_topk", False)):
        return
    problems = []
    if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":
        problems.append("--routing_entropy_adaptive_topk needs --router_type sinkhorn")
    if bool(getattr(args, "routing_adaptive_topp", False)) and not bool(getattr(args, "no_routing_adaptive_topp", False)):
        problems.append("--routing_entropy_adaptive_topk replaces the top-p mask: add --no_routing_adaptive_topp")
    for flag in ("routing_topk", "routing_topp", "routing_sparse_ot_gamma_per_eps", "routing_dustbin_kappa"):
        if getattr(args, flag, None) is not None:
            problems.append(f"--routing_entropy_adaptive_topk does not combine with --{flag}")
    for flag in ("routing_ambiguity_topk", "routing_perplexity_topk", "routing_codebook_choice"):
        if bool(getattr(args, flag, False)):
            problems.append(f"--routing_entropy_adaptive_topk does not combine with --{flag}")
    if problems:
        raise ValueError("; ".join(problems))


def _validate_topp_range_args(args) -> None:
    """(2026-12-09, stage TR) startup validator for --routing_adaptive_topp_full_range; runs before the seed, the model or any
    loader. Off (default) always passes. On, it modifies the max-probability signal of the active confidence-adaptive top-p
    mask only: the mask must be on with a valid window, the router sinkhorn, the signal not the entropy one, and no mask that
    replaces or refuses the window (entropy-adaptive top-k, sparse OT, teacher-only sparse OT, perplexity top-k)."""
    if not bool(getattr(args, "routing_adaptive_topp_full_range", False)):
        return
    problems = []
    if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":
        problems.append("--routing_adaptive_topp_full_range needs --router_type sinkhorn")
    if not bool(getattr(args, "routing_adaptive_topp", False)) or bool(getattr(args, "no_routing_adaptive_topp", False)):
        problems.append("--routing_adaptive_topp_full_range needs the active top-p mask (--routing_adaptive_topp, "
                        "no --no_routing_adaptive_topp)")
    lo, hi = float(getattr(args, "routing_adaptive_topp_min", 0.5)), float(getattr(args, "routing_adaptive_topp_max", 0.9))
    if not 0.0 < lo <= hi < 1.0:
        problems.append(f"--routing_adaptive_topp_full_range needs 0 < routing_adaptive_topp_min <= routing_adaptive_topp_max "
                        f"< 1 (got {lo}, {hi})")
    if bool(getattr(args, "routing_adaptive_topp_entropy", False)):
        problems.append("--routing_adaptive_topp_full_range applies to the max-probability signal, not to "
                        "--routing_adaptive_topp_entropy")
    for flag in ("routing_entropy_adaptive_topk", "routing_perplexity_topk", "routing_sparse_ot_teacher_only"):
        if bool(getattr(args, flag, False)):
            problems.append(f"--routing_adaptive_topp_full_range does not combine with --{flag}")
    if getattr(args, "routing_sparse_ot_gamma_per_eps", None) is not None:
        problems.append("--routing_adaptive_topp_full_range does not combine with --routing_sparse_ot_gamma_per_eps")
    if problems:
        raise ValueError("; ".join(problems))


def _validate_cibhash_path_args(args) -> None:
    """(2026-10-13, T1/T2) startup validator for --cibhash_dynamic_tau_space and --cibhash_path.
    Runs right after _validate_text_code_kl_share_args, before the seed, the model, any
    checkpoint load or any DataLoader. Defaults ('raw', 'text') always pass.

    Refused (ValueError):
      * space 'transformed' without --cibhash_dynamic_tau (inert);
      * path 'notext'/'both' with lambda_cibhash_ntxent == 0 (inert), without
        --use_paired_aug_ntxent (the term needs two cached views), with
        --disable_text_supervision, --train_routing_mode codebook_mean,
        --lambda_path_consistency > 0 or --eval_routing_mode text_prototype
        (same reasons as for --text_code_kl_path notext);
      * path 'both' with --cibhash_notext_weight outside (0, 1).
    """
    space = str(getattr(args, "cibhash_dynamic_tau_space", "raw") or "raw")
    path = str(getattr(args, "cibhash_path", "text") or "text")
    w = float(getattr(args, "cibhash_notext_weight", 0.5))
    problems = []
    if space not in ("raw", "transformed", "centered"):
        problems.append(f"--cibhash_dynamic_tau_space must be raw|transformed|centered (got {space!r})")
    if space in ("transformed", "centered") and not bool(getattr(args, "cibhash_dynamic_tau", False)):
        problems.append(f"--cibhash_dynamic_tau_space {space} requires --cibhash_dynamic_tau (the flag would be inert)")
    if space == "centered" and not (str(getattr(args, "text_embed_transform", "none")) == "partial_whiten"
                                    and bool(getattr(args, "text_whiten_per_slot", False))):
        problems.append("--cibhash_dynamic_tau_space centered requires --text_embed_transform partial_whiten "
                        "--text_whiten_per_slot (the per-slot mean comes from the whitening file)")
    # (2026-10-28, addendum SN)
    sneg = str(getattr(args, "cibhash_slot_negatives", "none") or "none")
    if sneg not in ("none", "local"):
        problems.append(f"--cibhash_slot_negatives must be none|local (got {sneg!r})")
    if sneg == "local":
        if float(getattr(args, "lambda_cibhash_ntxent", 0.0)) <= 0.0:
            problems.append("--cibhash_slot_negatives local requires --lambda_cibhash_ntxent > 0 (the flag would be inert)")
        if str(getattr(args, "cibhash_ntxent_source", "continuous_code")) != "visual_token":
            problems.append("--cibhash_slot_negatives local requires --cibhash_ntxent_source visual_token")
        if str(getattr(args, "cibhash_mode", "per_codebook")) != "per_codebook":
            problems.append("--cibhash_slot_negatives local requires --cibhash_mode per_codebook")
        if str(getattr(args, "cibhash_local_target", "instance")) != "instance":
            problems.append("--cibhash_slot_negatives local requires --cibhash_local_target instance")
    # (2026-11-17, stage V8 arm CWQ)
    stage = str(getattr(args, "cibhash_visual_token_stage", "prevq") or "prevq")
    if stage not in ("prevq", "quantized"):
        problems.append(f"--cibhash_visual_token_stage must be prevq|quantized (got {stage!r})")
    if stage == "quantized":
        if float(getattr(args, "lambda_cibhash_ntxent", 0.0)) <= 0.0:
            problems.append("--cibhash_visual_token_stage quantized requires --lambda_cibhash_ntxent > 0 (the flag would be inert)")
        if str(getattr(args, "cibhash_ntxent_source", "continuous_code")) != "visual_token":
            problems.append("--cibhash_visual_token_stage quantized requires --cibhash_ntxent_source visual_token")
        if bool(getattr(args, "cibhash_visual_projection_head", False)):
            problems.append("--cibhash_visual_token_stage quantized does not read the projection-head tokens; "
                            "disable --cibhash_visual_projection_head")
        if int(getattr(args, "cibhash_local_queue", 0) or 0) > 0:
            problems.append("--cibhash_visual_token_stage quantized does not support --cibhash_local_queue > 0")
        if int(getattr(args, "vq_bypass_epochs", 0) or 0) > 0:
            problems.append("--cibhash_visual_token_stage quantized needs the quantiser from epoch 0; disable --vq_bypass_epochs")
    # (2026-11-18, stage V8 round 3, arm BHC) balanced base assignment needs a codon head that reads the codeword only
    bh = str(getattr(args, "codon_bihalf", "off") or "off")
    if bh not in ("off", "codeword"):
        problems.append(f"--codon_bihalf must be off|codeword (got {bh!r})")
    if bh == "codeword":
        if float(getattr(args, "lambda_quant", 0.0) or 0.0) <= 0.0:
            problems.append("--codon_bihalf codeword requires --lambda_quant > 0 (the commitment term is where the balanced target acts)")
        if not bool(getattr(args, "disable_global_gate", False)):
            problems.append("--codon_bihalf codeword requires --disable_global_gate (the codon head must read the codeword only)")
        if float(getattr(args, "codon_residual_gamma", 0.0) or 0.0) != 0.0:
            problems.append("--codon_bihalf codeword requires --codon_residual_gamma 0 (the codon head must read the codeword only)")
        if str(getattr(args, "codon_input_source", "quantized") or "quantized") != "quantized":
            problems.append("--codon_bihalf codeword requires --codon_input_source quantized (the codon head must read the codeword only)")
        if bool(getattr(args, "use_gumbel_softmax", False)):
            problems.append("--codon_bihalf codeword requires Gumbel off (--no_gumbel_softmax)")
        if bool(getattr(args, "codon_text_anchor", False)):
            problems.append("--codon_bihalf codeword does not support --codon_text_anchor")
        if getattr(args, "concept_codebook_npz", None):
            problems.append("--codon_bihalf codeword does not support --concept_codebook_npz (fixed concept codons)")
    # (2026-11-18, stage V8 round 3, arm RLX) relation positives leave the instance NT-Xent denominator
    rx = str(getattr(args, "caption_relation_exclude", "none") or "none")
    if rx not in ("none", "positive"):
        problems.append(f"--caption_relation_exclude must be none|positive (got {rx!r})")
    if rx == "positive":
        if float(getattr(args, "lambda_caption_relation", 0.0) or 0.0) <= 0.0:
            problems.append("--caption_relation_exclude positive requires --lambda_caption_relation > 0 (it reuses the bound relation table)")
        if float(getattr(args, "lambda_cibhash_ntxent", 0.0) or 0.0) <= 0.0:
            problems.append("--caption_relation_exclude positive requires --lambda_cibhash_ntxent > 0 (the instance term it edits)")
        if str(getattr(args, "cibhash_ntxent_source", "continuous_code")) != "visual_token":
            problems.append("--caption_relation_exclude positive requires --cibhash_ntxent_source visual_token")
        if str(getattr(args, "cibhash_local_target", "instance") or "instance") != "instance":
            problems.append("--caption_relation_exclude positive requires --cibhash_local_target instance")
        if str(getattr(args, "cibhash_slot_negatives", "none") or "none") != "none":
            problems.append("--caption_relation_exclude positive does not support --cibhash_slot_negatives")
        if int(getattr(args, "cibhash_local_queue", 0) or 0) > 0:
            problems.append("--caption_relation_exclude positive does not support --cibhash_local_queue > 0")
    # (2026-11-17, stage V8 A / B / C) caption-relation term on the extra clean forward
    lam_rel = float(getattr(args, "lambda_caption_relation", 0.0) or 0.0)
    rel_npz = getattr(args, "caption_relation_npz", None)
    rel_stage = str(getattr(args, "caption_relation_stage", "prevq") or "prevq")
    if rel_stage not in ("prevq", "quantized", "bridge", "codon"):
        problems.append(f"--caption_relation_stage must be prevq|quantized|bridge|codon (got {rel_stage!r})")
    if lam_rel < 0.0:
        problems.append(f"--lambda_caption_relation must be >= 0 (got {lam_rel})")
    th_view = str(getattr(args, "text_hash_ntxent_view", "aug") or "aug")          # (2026-11-19, TXD / TXS)
    th_target = str(getattr(args, "text_hash_ntxent_target", "instance") or "instance")
    if lam_rel == 0.0 and (rel_stage != "prevq" or (rel_npz and th_view != "clean")):
        problems.append("--caption_relation_npz / --caption_relation_stage need --lambda_caption_relation > 0 (inert otherwise)")
    if th_target == "relation" and th_view != "clean":
        problems.append("--text_hash_ntxent_target relation needs --text_hash_ntxent_view clean")
    if th_view == "clean":
        if lam_rel > 0.0:
            problems.append("--text_hash_ntxent_view clean is not combined with the image-image relation term (--lambda_caption_relation 0)")
        if th_target not in ("instance", "relation"):
            problems.append("--text_hash_ntxent_view clean supports --text_hash_ntxent_target instance|relation")
        if not rel_npz or not os.path.isfile(str(rel_npz)):
            problems.append(f"--text_hash_ntxent_view clean needs an existing --caption_relation_npz (own-caption validity / relation; got {rel_npz!r})")
        if not float(getattr(args, "lambda_text_hash_ntxent", 0.0) or 0.0) > 0.0 or str(getattr(args, "text_hash_ntxent_mode", "global")) != "per_codebook" \
                or not bool(getattr(args, "text_hash_ntxent_skip_global", False)) or float(getattr(args, "text_hash_counterfactual_weight", 0.0) or 0.0) > 0.0:
            problems.append("--text_hash_ntxent_view clean needs --lambda_text_hash_ntxent > 0, --text_hash_ntxent_mode per_codebook, --text_hash_ntxent_skip_global and no counterfactual")
        if not bool(getattr(args, "use_paired_aug_ntxent", False)):
            problems.append("--text_hash_ntxent_view clean needs --use_paired_aug_ntxent (cached clean + augmented views)")
        if not float(getattr(args, "val_split_ratio", 0.0) or 0.0) > 0.0:
            problems.append("--text_hash_ntxent_view clean needs the P0 stage-1 split (--val_split_ratio > 0)")
        if bool(getattr(args, "disable_text_supervision", False)):
            problems.append("--text_hash_ntxent_view clean is incompatible with --disable_text_supervision")
    dk = getattr(args, "routing_dustbin_kappa", None)                  # (2026-11-19, R6 NUL / NULG)
    if bool(getattr(args, "null_to_global", False)) and dk is None:
        problems.append("--null_to_global needs --routing_dustbin_kappa")
    if dk is not None:
        if not float(dk) > 0.0:
            problems.append(f"--routing_dustbin_kappa must be > 0 (got {dk})")
        if str(getattr(args, "free_router", "none") or "none") != "anchors":
            problems.append("--routing_dustbin_kappa needs --free_router anchors (eligibility comes from the image-only student anchors)")
        if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":
            problems.append("--routing_dustbin_kappa needs --router_type sinkhorn")
        if bool(getattr(args, "null_to_global", False)) and str(getattr(args, "c_global_source", "siglip2_global")) != "siglip2_global":
            problems.append("--null_to_global needs --c_global_source siglip2_global")
        for flag, on in (("--use_null_centroid", bool(getattr(args, "use_null_centroid", False))),
                         ("--null_free_marginal", bool(getattr(args, "null_free_marginal", False))),
                         ("--routing_mass_alpha > 0", float(getattr(args, "routing_mass_alpha", 0.0) or 0.0) > 0.0),
                         ("--route_global_text", bool(getattr(args, "route_global_text", False))),
                         ("--routing_sparse_ot_gamma_per_eps", getattr(args, "routing_sparse_ot_gamma_per_eps", None) is not None),
                         ("--bidirectional_prune_only", bool(getattr(args, "bidirectional_prune_only", False))),
                         ("--bidirectional_token_prune", bool(getattr(args, "bidirectional_token_prune", False))),
                         ("--lambda_ground_distill > 0", float(getattr(args, "lambda_ground_distill", 0.0) or 0.0) > 0.0),
                         ("--lambda_slot_diversity > 0", float(getattr(args, "lambda_slot_diversity", 0.0) or 0.0) > 0.0),
                         ("--lambda_routing_text > 0", float(getattr(args, "lambda_routing_text", 0.0) or 0.0) > 0.0),
                         ("--routing_specificity_marginal", bool(getattr(args, "routing_specificity_marginal", False))),
                         ("--routing_centered_consensus_mask", bool(getattr(args, "routing_centered_consensus_mask", False))),
                         ("--routing_cls_verified_consensus_mask", bool(getattr(args, "routing_cls_verified_consensus_mask", False))),
                         ("--routing_text_evidence_penalty > 0", float(getattr(args, "routing_text_evidence_penalty", 0.0) or 0.0) > 0.0),
                         ("--routing_hard", bool(getattr(args, "routing_hard", False))),
                         ("--use_per_cb_attn_pool", bool(getattr(args, "use_per_cb_attn_pool", False))),
                         ("--slot_sequential_residual", bool(getattr(args, "slot_sequential_residual", False)))):
            if on:
                problems.append(f"--routing_dustbin_kappa is not combined with {flag}")
    if th_target != "relation" and float(getattr(args, "text_hash_relation_alpha", 0.5)) != 0.5:
        problems.append("--text_hash_relation_alpha is used only with --text_hash_ntxent_target relation (inert otherwise)")
    if lam_rel > 0.0:
        if not rel_npz or not os.path.isfile(str(rel_npz)):
            problems.append(f"--lambda_caption_relation > 0 needs an existing --caption_relation_npz (got {rel_npz!r})")
        if not bool(getattr(args, "use_paired_aug_ntxent", False)):
            problems.append("--lambda_caption_relation > 0 needs --use_paired_aug_ntxent (cached clean + augmented views)")
        if not float(getattr(args, "val_split_ratio", 0.0) or 0.0) > 0.0:
            problems.append("--lambda_caption_relation > 0 needs the P0 stage-1 split (--val_split_ratio > 0): the relation is bound to opt_train rows")
        if bool(getattr(args, "disable_text_supervision", False)):
            problems.append("--lambda_caption_relation > 0 is incompatible with --disable_text_supervision")
        if rel_stage == "bridge" and str(getattr(args, "codebook_update", "ema")) != "gradient":
            problems.append("--caption_relation_stage bridge needs --codebook_update gradient (under EMA it equals 'quantized')")
        if rel_stage == "codon" and (getattr(args, "concept_codebook_npz", None) or str(getattr(args, "codon_input_source", "quantized") or "quantized") != "quantized"):
            problems.append("--caption_relation_stage codon reads the codon heads on the quantised codewords; refuse --concept_codebook_npz / --codon_input_source != quantized")
        if rel_stage in ("quantized", "bridge", "codon") and int(getattr(args, "vq_bypass_epochs", 0) or 0) > 0:
            problems.append(f"--caption_relation_stage {rel_stage} needs the quantiser from epoch 0; disable --vq_bypass_epochs")
    if path not in ("text", "notext", "both"):
        problems.append(f"--cibhash_path must be text|notext|both (got {path!r})")
    if path in ("notext", "both"):
        if float(getattr(args, "lambda_cibhash_ntxent", 0.0)) <= 0.0:
            problems.append(f"--cibhash_path {path} requires --lambda_cibhash_ntxent > 0 (the flag would be inert)")
        if not bool(getattr(args, "use_paired_aug_ntxent", False)):
            problems.append(f"--cibhash_path {path} requires --use_paired_aug_ntxent (two cached views)")
        if bool(getattr(args, "disable_text_supervision", False)):
            problems.append(f"--cibhash_path {path} is incompatible with --disable_text_supervision")
        if str(getattr(args, "train_routing_mode", "text")) == "codebook_mean":
            problems.append(f"--cibhash_path {path} is incompatible with --train_routing_mode codebook_mean")
        if float(getattr(args, "lambda_path_consistency", 0.0)) > 0.0:
            problems.append(f"--cibhash_path {path} is incompatible with --lambda_path_consistency > 0")
        if str(getattr(args, "eval_routing_mode", "codebook_mean")) == "text_prototype":
            problems.append(f"--cibhash_path {path} is incompatible with --eval_routing_mode text_prototype")
    if path == "both" and not (0.0 < w < 1.0):
        problems.append(f"--cibhash_path both needs 0 < --cibhash_notext_weight < 1 (got {w})")
    if problems:
        raise ValueError("; ".join(problems))


# (2026-11-23, stage V8 R7; audit_R7_implementation item 2) The epoch means of the log divide by len(loader.dataset), although the training
# loader drops the last short batch (4,480 of 4,500 Flickr rows are processed), so every training column is scaled by processed / N.
# That convention is kept for every existing column (the stored CURRENT logs and the identity checks depend on it). The R7 DIAGNOSTIC
# columns alone are divided by the rows on which the value was actually observed, so an active share of 1 reads 1 and the HPL patch
# shares sum to 1; a column never observed in an epoch (e.g. the shuffle reading with B < 2 everywhere) is NaN, never 0.
_R7_DIAG_KEYS = frozenset({"loss_slot_recon", "slot_recon_l0", "slot_recon_shuffled", "slot_recon_active"})


def _is_r7_diag(key: str) -> bool:
    # (2026-11-29, T2CT) codon_mix_ columns: mean over the rows they were observed on (view 1 / validation forward).
    return key in _R7_DIAG_KEYS or key.startswith("routing_pool_") or key.startswith("codon_mix_")


_MODEL_OUTPUT_LOG_PREFIXES = ("routing_", "bidirectional_", "soft_grounded_", "cosine_grounded_", "codon_mix_")


def _log_column_value(key: str, out: dict, loss_dict: dict):
    """one batch's value of one log column: the model output for the diagnostic prefixes (routing_, bidirectional_,
    soft_grounded_, cosine_grounded_, and (2026-11-29, T2CT) codon_mix_), the loss dict for every other key.
    (2026-11-29) moved out of the epoch loop unchanged so the selection is testable; None = not observed."""
    if key.startswith(_MODEL_OUTPUT_LOG_PREFIXES):
        return out.get(key, None)
    return loss_dict.get(key, None)


def _epoch_accumulate(sums: dict, counts: dict, key: str, value, batch_rows: int) -> None:
    """one batch's value of one log column; `value` None = not observed in this batch (skipped)."""
    if value is None:
        return
    if isinstance(value, torch.Tensor):
        value = value.detach().mean().item()
    sums[key] += float(value) * batch_rows
    if _is_r7_diag(key):
        counts[key] = counts.get(key, 0) + int(batch_rows)


def _epoch_means(sums: dict, counts: dict, n_dataset: int, keys) -> dict:
    out = {}
    for k in keys:
        if _is_r7_diag(k):
            c = counts.get(k, 0)
            out[k] = (sums[k] / c) if c > 0 else float("nan")
        else:
            out[k] = sums[k] / max(n_dataset, 1)
    return out


def _validate_r7_args(args) -> None:
    """(2026-11-23, stage V8 R7) startup validator for --routing_pool_mode (HPL) and --lambda_slot_recon (SDC).
    Runs with the other validators, before the seed, the model or any DataLoader. Defaults always pass."""
    problems = []
    mode = str(getattr(args, "routing_pool_mode", "soft") or "soft")
    lam = float(getattr(args, "lambda_slot_recon", 0.0) or 0.0)
    if mode not in ("soft", "hard_top1"):
        problems.append(f"--routing_pool_mode must be soft|hard_top1 (got {mode!r})")
    if lam < 0.0:
        problems.append(f"--lambda_slot_recon must be >= 0 (got {lam})")
    if mode == "hard_top1" or lam > 0.0:
        what = "--routing_pool_mode hard_top1" if mode == "hard_top1" else "--lambda_slot_recon > 0"
        if str(getattr(args, "router_type", "sinkhorn") or "sinkhorn") != "sinkhorn":
            problems.append(f"{what} needs the Sinkhorn router (--router_type sinkhorn)")
        for flag, on in (("--route_global_text", bool(getattr(args, "route_global_text", False))),
                         ("--slot_sequential_residual", bool(getattr(args, "slot_sequential_residual", False))),
                         ("--use_per_cb_attn_pool", bool(getattr(args, "use_per_cb_attn_pool", False)))):
            if on:
                problems.append(f"{what} needs the default local pooling: not combined with {flag}")
    if mode == "hard_top1":
        for flag, on in (("--routing_hard", bool(getattr(args, "routing_hard", False))),
                         ("--routing_plan_detach_pool", bool(getattr(args, "routing_plan_detach_pool", False))),
                         ("--routing_dustbin_kappa", getattr(args, "routing_dustbin_kappa", None) is not None)):
            if on:
                problems.append(f"--routing_pool_mode hard_top1 is not combined with {flag}")
    if lam > 0.0:
        if not bool(getattr(args, "use_paired_aug_ntxent", False)):
            problems.append("--lambda_slot_recon > 0 needs --use_paired_aug_ntxent (the two augmented forwards)")
        if str(getattr(args, "cibhash_ntxent_source", "continuous_code")) != "visual_token":
            problems.append("--lambda_slot_recon > 0 needs --cibhash_ntxent_source visual_token (the term reads the same pre-VQ slot tokens)")
        if not getattr(args, "siglip2_feature_cache_dir", None):
            problems.append("--lambda_slot_recon > 0 needs cached patch tokens (--siglip2_feature_cache_dir)")
        if bool(getattr(args, "use_decoder", False)):
            problems.append("--lambda_slot_recon > 0 is not combined with --use_decoder")
    if problems:
        raise ValueError("stage V8 R7 arguments refused:\n  - " + "\n  - ".join(problems))


def _validate_free_router_args(args) -> None:
    """(2026-10-13, Stage PD) startup validator for --free_router / --lambda_plan_distill /
    --free_router_freeze_epoch. Runs right after _validate_cibhash_path_args, before the
    seed, the model, any checkpoint load or any DataLoader. Defaults always pass.

    Refused (ValueError):
      * --lambda_plan_distill > 0 or --free_router_freeze_epoch != 0 without --free_router anchors (inert);
      * --free_router anchors with --lambda_plan_distill <= 0 (an untrained student would route with noise);
      * --lambda_anchor_distill < 0, or > 0 without --free_router anchors and --lambda_plan_distill > 0;
      * (addendum Z) --plan_distill_keep outside (0, 1]; keep < 1 without --plan_distill_select kl_lowest;
        kl_lowest without --free_router anchors and --lambda_plan_distill > 0, or with keep 1.0 (inert);
      * --free_router_freeze_epoch < 0, or >= the last trained epoch (no stage 2 would happen);
      * --free_router anchors with any routing input the student path does not reproduce:
        router_type != sinkhorn, train_routing_mode != text, disable_text_supervision,
        anchor_source != codebook_mean, anchor_mix, eval_routing_mode text_prototype,
        use_null_centroid, route_global_text, routing_mass_alpha > 0, null_free_marginal,
        bidirectional_token_prune / bidirectional_prune_only, routing_cls_verified_consensus_mask,
        routing_text_evidence_penalty > 0, routing_token_ot_evidence, routing_specificity_marginal,
        lambda_path_consistency > 0;
      * two-stage (freeze_epoch >= 1) with --text_code_kl_path notext or --cibhash_path != text
        (after the freeze every training forward is already caption-free);
      * (2026-12-03, arm RO) --free_router_readout per_slot_lowrank without --free_router anchors or with
        --free_router_readout_rank < 1; a non-default rank with the shared readout (inert). rank <= D: model build.
    """
    mode = str(getattr(args, "free_router", "none") or "none")
    lam = float(getattr(args, "lambda_plan_distill", 0.0) or 0.0)
    fe = int(getattr(args, "free_router_freeze_epoch", 0) or 0)
    problems = []
    tgt = str(getattr(args, "plan_distill_target", "premask") or "premask")
    if tgt not in ("premask", "postmask"):
        problems.append(f"--plan_distill_target must be premask|postmask (got {tgt!r})")
    if tgt == "postmask":
        if mode != "anchors" or lam <= 0.0:
            problems.append("--plan_distill_target postmask requires --free_router anchors and --lambda_plan_distill > 0 (inert otherwise)")
        if not (bool(getattr(args, "routing_adaptive_topp", False)) or getattr(args, "routing_topp", None) is not None
                or getattr(args, "routing_topk", None) is not None or bool(getattr(args, "routing_ambiguity_topk", False))
                or bool(getattr(args, "routing_entropy_adaptive_topk", False))):     # (2026-12-09, stage TK)
            problems.append("--plan_distill_target postmask needs a routing mask (adaptive top-p, top-p, top-k, ambiguity top-k or "
                            "entropy-adaptive top-k); without one the post-mask plan equals the pre-mask plan")
    # (2026-10-22, addendum Z: D3) selective plan distillation
    sel = str(getattr(args, "plan_distill_select", "all") or "all")
    keep = float(getattr(args, "plan_distill_keep", 1.0))
    if sel not in ("all", "kl_lowest"):
        problems.append(f"--plan_distill_select must be all|kl_lowest (got {sel!r})")
    if not (0.0 < keep <= 1.0):
        problems.append(f"--plan_distill_keep must be in (0, 1] (got {keep})")
    elif sel == "all" and keep != 1.0:
        problems.append("--plan_distill_keep < 1 requires --plan_distill_select kl_lowest (inert otherwise)")
    if sel == "kl_lowest":
        if mode != "anchors" or lam <= 0.0:
            problems.append("--plan_distill_select kl_lowest requires --free_router anchors and --lambda_plan_distill > 0 (inert otherwise)")
        if keep == 1.0:
            problems.append("--plan_distill_select kl_lowest with --plan_distill_keep 1.0 keeps every patch (inert)")
    # (2026-12-03, arm RO) per-slot low-rank student readout
    ro = str(getattr(args, "free_router_readout", "shared") or "shared")
    rk = getattr(args, "free_router_readout_rank", 192)
    if ro not in ("shared", "per_slot_lowrank"):
        problems.append(f"--free_router_readout must be shared|per_slot_lowrank (got {ro!r})")
    elif ro == "per_slot_lowrank":
        if mode != "anchors":
            problems.append("--free_router_readout per_slot_lowrank requires --free_router anchors (inert otherwise)")
        if rk is None or int(rk) < 1:
            problems.append(f"--free_router_readout_rank must be >= 1 (got {rk})")
    elif rk is not None and int(rk) != 192:
        problems.append("--free_router_readout_rank is used only with --free_router_readout per_slot_lowrank (inert otherwise)")
    lad = float(getattr(args, "lambda_anchor_distill", 0.0) or 0.0)
    if lad < 0.0:
        problems.append(f"--lambda_anchor_distill must be >= 0 (got {lad})")
    elif lad > 0.0 and (mode != "anchors" or lam <= 0.0):
        problems.append("--lambda_anchor_distill > 0 requires --free_router anchors and --lambda_plan_distill > 0 (inert otherwise)")
    if mode not in ("none", "anchors"):
        problems.append(f"--free_router must be none|anchors (got {mode!r})")
    if mode == "none":
        if lam > 0.0:
            problems.append("--lambda_plan_distill > 0 requires --free_router anchors (the term would be inert)")
        if fe != 0:
            problems.append("--free_router_freeze_epoch requires --free_router anchors (the flag would be inert)")
    else:
        if lam <= 0.0:
            problems.append("--free_router anchors requires --lambda_plan_distill > 0 (an untrained student would route with noise)")
        last = getattr(args, "stop_after_epoch", None)
        last = int(last) if last not in (None, 0) else int(getattr(args, "epoch", 0) or 0)
        if fe < 0:
            problems.append(f"--free_router_freeze_epoch must be >= 0 (got {fe})")
        elif fe > 0 and fe >= last:
            problems.append(f"--free_router_freeze_epoch {fe} >= the last trained epoch count {last}: no stage 2 would run")
        checks = [
            (str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn", "--router_type other than sinkhorn"),
            (str(getattr(args, "train_routing_mode", "text")) != "text", "--train_routing_mode other than text"),
            (bool(getattr(args, "disable_text_supervision", False)), "--disable_text_supervision"),
            (str(getattr(args, "anchor_source", "codebook_mean") or "codebook_mean") != "codebook_mean", "--anchor_source other than codebook_mean"),
            (bool(getattr(args, "anchor_mix", False)), "--anchor_mix"),
            (str(getattr(args, "eval_routing_mode", "codebook_mean")) == "text_prototype", "--eval_routing_mode text_prototype"),
            (bool(getattr(args, "use_null_centroid", False)), "--use_null_centroid"),
            (bool(getattr(args, "route_global_text", False)), "--route_global_text"),
            (float(getattr(args, "routing_mass_alpha", 0.0) or 0.0) > 0.0, "--routing_mass_alpha > 0"),
            (bool(getattr(args, "null_free_marginal", False)), "--null_free_marginal"),
            (bool(getattr(args, "bidirectional_token_prune", False)), "--bidirectional_token_prune"),
            (bool(getattr(args, "bidirectional_prune_only", False)), "--bidirectional_prune_only"),
            (bool(getattr(args, "routing_cls_verified_consensus_mask", False)), "--routing_cls_verified_consensus_mask"),
            (float(getattr(args, "routing_text_evidence_penalty", 0.0) or 0.0) > 0.0, "--routing_text_evidence_penalty > 0"),
            (bool(getattr(args, "routing_token_ot_evidence", False)), "--routing_token_ot_evidence"),
            (bool(getattr(args, "routing_specificity_marginal", False)), "--routing_specificity_marginal"),
            (float(getattr(args, "lambda_path_consistency", 0.0) or 0.0) > 0.0, "--lambda_path_consistency > 0"),
        ]
        for bad, name in checks:
            if bad:
                problems.append(f"--free_router anchors is incompatible with {name}")
        if fe > 0:
            if str(getattr(args, "text_code_kl_path", "text") or "text") != "text":
                problems.append("two-stage --free_router (freeze_epoch >= 1) is incompatible with --text_code_kl_path notext")
            if str(getattr(args, "cibhash_path", "text") or "text") != "text":
                problems.append("two-stage --free_router (freeze_epoch >= 1) is incompatible with --cibhash_path other than text")
    if problems:
        raise ValueError("; ".join(problems))


# Routing modes a caption-free (deployment) forward may report: codebook-mean anchors, the
# image-conditioned anchors of Stage 3-C (memory / predictor) and the Stage PD student router.
# The trainer's no-text forward check uses this; extraction_siglip2 keeps its own copy.
_DEPLOYMENT_ROUTING_MODES = ("codebook_mean", "memory", "predictor", "free_router")


def _slim_state_dict(model) -> dict:
    """(2026-10-14) the state dict without every tensor that shares storage with a backbone.*
    tensor (the frozen CLIP and its aliases such as visual_encoder.* / text_encoder.*). With
    --freeze_backbone those tensors are the pretrained weights the model rebuilds itself, so a
    strict=False load of the slim dict restores the full state."""
    sd = model.state_dict()
    bb = {v.untyped_storage().data_ptr() for k, v in sd.items()
          if k.startswith("backbone.") and torch.is_tensor(v)}
    return {k: v for k, v in sd.items()
            if not (torch.is_tensor(v) and v.untyped_storage().data_ptr() in bb)}


def _save_epoch_checkpoint(model, args, e: int) -> str:
    """(2026-10-14) slim checkpoint of epoch e in <run dir>/epoch_ckpt/e<eee>/ with its runtime
    sidecar (the epoch the scorers' resolver reads) and a copy of args.txt."""
    import shutil
    from dna_utils.runtime_state import resolve_horizons as _rh, write_checkpoint_metadata as _wcm
    d = os.path.join(args.save_model_state_path, "epoch_ckpt", f"e{int(e):03d}")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "model_state_dict.pth")
    torch.save(_slim_state_dict(model), p)
    src = os.path.join(args.save_model_state_path, "args.txt")
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(d, "args.txt"))
    _h = _rh(args)
    _wcm(p,
         checkpoint_epoch_zero_based=int(e),
         training_epoch_budget=int(args.epoch),
         stop_after_epoch=getattr(args, "stop_after_epoch", None),
         lr_schedule_horizon=_h.lr_schedule_horizon,
         sinkhorn_schedule_horizon=_h.sinkhorn_schedule_horizon,
         sinkhorn_epsilon_init=getattr(args, "sinkhorn_epsilon_init", None),
         sinkhorn_epsilon_final=getattr(args, "sinkhorn_epsilon_final", None),
         lr_scheduler=str(getattr(args, "lr_scheduler", "cosine")),
         extra={"checkpoint_role": "epoch_checkpoint_slim",
                "excluded": "tensors sharing storage with backbone.* (frozen CLIP)"})
    return d


def _validate_epoch_checkpoint_args(args) -> None:
    """(2026-10-14) --epoch_checkpoint_every: refuse K < 0, and K >= 1 without --freeze_backbone
    (a slim checkpoint omits the backbone, valid only while it stays the pretrained weights)."""
    k = int(getattr(args, "epoch_checkpoint_every", 0) or 0)
    if k < 0:
        raise ValueError(f"--epoch_checkpoint_every must be >= 0 (got {k})")
    if k > 0 and not bool(getattr(args, "freeze_backbone", False)):
        raise ValueError("--epoch_checkpoint_every requires --freeze_backbone (slim checkpoints omit the backbone)")


def _free_router_enter_stage2(model, e: int, args) -> bool:
    """(2026-10-13, Stage PD) at the start of epoch e: enter stage 2 (freeze the student
    router, route every training forward with it) when --free_router_freeze_epoch E >= 1
    and e >= E and the model is not in stage 2 yet. Returns True on the switching epoch."""
    fe = int(getattr(args, "free_router_freeze_epoch", 0) or 0)
    if (fe > 0 and e >= fe and getattr(model, "free_router", None) is not None
            and not bool(getattr(model, "_free_router_stage2", False))):
        model.set_free_router_stage2(True)
        return True
    return False


def _k1d_should_run(using_cache: bool, active: bool) -> bool:
    """(2026-10-12, K1'd) the extra caption-free forward runs on every cached
    step, in training AND validation, when --text_code_kl_path notext is
    active, so the criterion always receives `outputs_notext`. No RNG."""
    return bool(using_cache) and bool(active)


def _td_should_run(train: bool, using_cache: bool, lam: float, p: float,
                   gen: "torch.Generator") -> bool:
    """TD (2026-10-07): per-step gate for the extra no-text student forward.

    Draws from the DEDICATED generator `gen` only when 0 < p < 1 and the arm
    is active; never from the global RNG, so data order / worker seeds are
    identical across arms. No draw at all when lam == 0 (arm off) or
    p >= 1.0 (every step).
    """
    if not (bool(train) and bool(using_cache) and float(lam) > 0.0):
        return False
    if float(p) >= 1.0:
        return True
    if float(p) <= 0.0:
        return False
    return bool(torch.rand((), generator=gen).item() < float(p))


def main(args: Config):

    # TD (2026-10-07): refuse bad path-consistency flag combinations before
    # the seed, the model, any checkpoint load or any DataLoader exists.
    _validate_path_consistency_args(args)
    # (2026-10-07) refuse --train_routing_mode codebook_mean with flags that
    # would still push caption-derived tensors into the router.
    _validate_train_routing_mode_args(args)
    # (2026-10-08, Stage 3-C) refuse bad image-conditioned-anchor flag combinations.
    _validate_anchor_source_args(args)
    # (2026-10-09, Stage S1) refuse bad routing-key-source combinations.
    _validate_routing_key_source_args(args)
    _validate_routing_space_args(args)                   # (2026-10-25, addenda AA / AB)
    _validate_text_code_kl_share_args(args)
    _validate_ek_args(args)                              # (2026-12-08, stage EK)
    _validate_entropy_topk_args(args)                    # (2026-12-09, stage TK)
    _validate_topp_range_args(args)                      # (2026-12-09, stage TR)
    _validate_cibhash_path_args(args)
    _validate_free_router_args(args)
    _validate_r7_args(args)                              # (2026-11-23, stage V8 R7 HPL / SDC)
    _validate_epoch_checkpoint_args(args)
    _validate_ema_writer_args(args)                      # (2026-11-01, DW)
    _validate_u2_args(args)                              # (2026-11-13, stage V7 U2)
    validate_codon_input_mix_args(args)                  # (2026-11-29, stage T2CT)

    # Seed before constructing the model, loaders, optimizer, or any auxiliary
    # clustering state. Keeping this inside main also covers programmatic
    # callers, not only the CLI entry point below.
    set_random_seed(int(getattr(args, "random_seed", 42)))

    # ---------- model -------------------------------------------------------
    model = SigLIP2SemanticOTModel(args).to(args.device)
    authority = getattr(args, "_phase3_input_authority", None)
    if authority is not None:
        actual_hf = getattr(model.backbone, "runtime_hf_identity", None)
        if actual_hf != authority["hf_runtime"]:
            raise RuntimeError(
                "loaded CLIP runtime identity differs from the Phase-3 input seal"
            )
    model.assert_no_shared_trainable_params(verbose=True)
    model.print_parameter_summary()

    # ---------- v78a: warm-start codebook from a K=K_init checkpoint --------
    warm_path = getattr(args, "warm_start_codebook_from", None)
    if warm_path and os.path.exists(warm_path):
        print(f"[v78a] warm-starting codebook from {warm_path}")
        sd_full = torch.load(warm_path, map_location=args.device, weights_only=False)
        # quantizer codebook/EMA buffers (K=K_init in source)
        cb_src = sd_full["quantizer.codebooks"]
        cs_src = sd_full["quantizer.cluster_size"]
        ea_src = sd_full["quantizer.embed_avg"]
        K_init = cb_src.shape[1]
        model.quantizer.warm_start_from_state(cb_src, cs_src, ea_src, K_init=K_init)
        # Load the rest of the model weights (skip quantizer state we just
        # warm-started — different tensor shape on the target).
        skip = {"quantizer.codebooks", "quantizer.cluster_size",
                "quantizer.embed_avg", "quantizer.embed_sqavg",
                "quantizer.active_mask"}
        filtered_sd = {k: v for k, v in sd_full.items() if k not in skip}
        miss, unexp = model.load_state_dict(filtered_sd, strict=False)
        print(f"[v78a] warm-start state_dict load: "
              f"missing={len(miss)}, unexpected={len(unexp)}")

    # ---------- dataset (untouched) -----------------------------------------
    transform      = get_transform('train')
    test_transform = get_transform('test')

    qwen_text_cache_path = getattr(args, "qwen_text_cache_path", None)
    feature_cache_dir    = getattr(args, "siglip2_feature_cache_dir", None)
    # v28a (PixelDecoder) needs the raw pixel image as reconstruction
    # target. v29 (paired-aug NtXent) needs paired augmented views: if
    # the SigLIP2 cache contains `visual_{tokens,global}_aug{0,1}.f16.npy`
    # the trainer uses them directly and we can skip the live PIL decode;
    # otherwise we fall back to live-decode + live backbone.
    _aug_cache_present = (
        feature_cache_dir is not None
        and os.path.exists(os.path.join(feature_cache_dir, "visual_tokens_aug0.f16.npy"))
        and os.path.exists(os.path.join(feature_cache_dir, "visual_tokens_aug1.f16.npy"))
    )
    # (2026-11-25, stage BB) a layer-10 prefix cache holds its token views as visual_prefix_l10_aug{0,1}
    if feature_cache_dir is not None and not _aug_cache_present:
        _aug_cache_present = (
            os.path.exists(os.path.join(feature_cache_dir, "visual_prefix_l10_aug0.f16.npy"))
            and os.path.exists(os.path.join(feature_cache_dir, "visual_prefix_l10_aug1.f16.npy"))
        )
    force_pixel_decode = bool(
        (getattr(args, "use_decoder", False)
         and getattr(args, "decoder_target", "siglip_feat") == "pixel")
        or (getattr(args, "use_paired_aug_ntxent", False) and not _aug_cache_present)
    )
    if getattr(args, "use_paired_aug_ntxent", False):
        if _aug_cache_present:
            print(f"[train_siglip2] paired-aug NtXent: using CACHED aug views "
                  f"from {feature_cache_dir} (live backbone skipped).")
        else:
            print(f"[train_siglip2] paired-aug NtXent: aug cache NOT found in "
                  f"{feature_cache_dir}; falling back to live PIL decode + "
                  f"live backbone (slow).")
    # v29 needs strong CIBHash-style augmentations on the paired views.
    # The default `get_transform('train')` is too weak (color jitter 0,
    # scale (1.0, 1.0)), which would make img_tr1 ≈ img_tr2 and turn the
    # NtXent task into a trivial identity match. Override with a SimCLR
    # transform when --use_paired_aug_ntxent is on.
    if getattr(args, "use_paired_aug_ntxent", False):
        from torchvision import transforms as T
        cj = T.ColorJitter(0.4, 0.4, 0.4, 0.1)
        transform = T.Compose([
            T.RandomResizedCrop(224, scale=(0.5, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([cj], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    # In P0 stage 1, do not even construct the official-test dataset/loader.
    # This is stronger than merely suppressing the final metric: dataset
    # construction may load test labels, image paths, and cache-row mappings.
    from p0_protocol import (
        is_p0_refit,
        is_p0_stage1,
        should_load_official_test_split,
        should_run_training_time_evaluation,
    )

    _val_ratio = float(getattr(args, "val_split_ratio", 0.0) or 0.0)
    _p0_stage1 = is_p0_stage1(val_split_ratio=_val_ratio)
    _p0_refit = is_p0_refit(
        stop_after_epoch=getattr(args, "stop_after_epoch", None),
        final_epoch_eval=getattr(args, "final_epoch_eval", False),
    )
    if _p0_stage1 and _p0_refit:
        raise ValueError(
            "A run cannot be both P0 stage 1 (--val_split_ratio > 0) "
            "and P0 stage 2 (--stop_after_epoch + --final_epoch_eval)."
        )
    if _p0_refit:
        args._p0_refit_protocol = True
    trainset, testset, _ = load_dataset(
        args.dataset_dir, args.dataset, setting='setting1',
        train_transform=transform, test_transform=test_transform,
        load_train=True, load_database=False,
        load_test=should_load_official_test_split(
            val_protocol_active=_p0_stage1,
            p0_refit_active=_p0_refit,
        ),
        return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=qwen_text_cache_path,
        siglip2_feature_cache_dir=feature_cache_dir,
        force_pixel_decode=force_pixel_decode,
    )
    if feature_cache_dir is not None:
        print(f"[train_siglip2] using cached SigLIP2 features from {feature_cache_dir}; "
              f"encoder pass will be skipped.")
    train_loader = torch.utils.data.DataLoader(
        dataset=trainset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, drop_last=True,
    )
    test_loader = (
        torch.utils.data.DataLoader(
            dataset=testset, batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, drop_last=True,
        )
        if testset is not None
        else None
    )
    if _p0_refit:
        assert testset is None and test_loader is None, (
            "P0 stage 2 must isolate the official test until final extraction"
        )
        print(
            "[p0-stage2] OFFICIAL TEST ISOLATED: no test dataset/loader, "
            "per-epoch test validation, retrieval mid-eval, or test t-SNE "
            "during full-train refit; final extraction/evaluation only."
        )

    # ---------- P0: held-out validation protocol ----------------------------
    # Carve val_query out of TRAIN. Everything downstream that previously saw
    # the full trainset (codebook init, training loop) now sees only the
    # optimization-train rows, and mid-eval switches from the official test
    # split to val_query-vs-val_db. The official-test dataset remains absent
    # throughout stage 1; the separate scratch full-train refit constructs and
    # evaluates it once.
    val_query_loader = None
    val_db_loader    = None
    if _p0_stage1:
        from torch.utils.data import Subset
        from val_split import carve_val_indices, get_train_labels

        _n_train = len(trainset)
        _opt_idx, _val_idx, _strat = carve_val_indices(
            get_train_labels(trainset),
            ratio=_val_ratio,
            seed=int(getattr(args, "val_split_seed", 42)),
        )

        train_loader = torch.utils.data.DataLoader(
            dataset=Subset(trainset, _opt_idx.tolist()), batch_size=args.batch_size,
            shuffle=True, num_workers=args.num_workers, drop_last=True,
        )
        val_query_loader = torch.utils.data.DataLoader(
            dataset=Subset(trainset, _val_idx.tolist()), batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, drop_last=False,
        )
        val_db_loader = torch.utils.data.DataLoader(
            dataset=Subset(trainset, _opt_idx.tolist()), batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers, drop_last=False,
        )
        args._val_protocol = True
        assert testset is None and test_loader is None, (
            "P0 stage 1 must not construct the official-test dataset/loader"
        )
        print(f"[val-protocol] P0 ENABLED: train {_n_train} -> opt-train {len(_opt_idx)} "
              f"+ val_query {len(_val_idx)} ({_strat}, seed={args.val_split_seed}). "
              f"mid-eval = val_query vs val_db(opt-train); official-test dataset "
              f"not constructed in stage 1. Checkpoint selected on val "
              f"{args.val_select_metric}.")
        _assert_phase3_runtime_rows(args, trainset, _opt_idx, _val_idx)
    elif _p0_refit:
        _all_idx = np.arange(len(trainset), dtype=np.int64)
        _assert_phase3_runtime_rows(
            args, trainset, _all_idx, np.empty(0, dtype=np.int64)
        )

    # ---------- v41 (5-G): text-supervised codebook init --------------------
    # Replace the random Gaussian codebook init with K vectors derived from
    # train-set `cached_text_part_raw`. Text routing path is preserved
    # (still runs every forward) -- this is purely additive supervision for
    # the codebook starting point. See docs/analysis/ANALYSIS_2026-05-19.md sec 5-G.
    _text_init_mode = str(getattr(args, "text_init_codebook", "none"))
    if (
        bool(getattr(args, "disable_text_supervision", False))
        and _text_init_mode != "none"
    ):
        raise ValueError(
            "--disable_text_supervision is incompatible with text-derived "
            "codebook initialization; use --text_init_codebook none for a "
            "strict no-text ablation"
        )
    if _text_init_mode != "none":
        _N_target = int(getattr(args, "text_init_subset", 4096))
        _seed     = int(getattr(args, "text_init_seed",   42))
        text_buffer = []
        n_collected = 0
        print(f"[text_init_codebook] gathering up to {_N_target} text vectors "
              f"from train_loader for mode={_text_init_mode!r} ...")
        for _batch in train_loader:
            _tp = _batch.get("cached_text_part_raw", None)
            if _tp is None:
                raise RuntimeError(
                    "[text_init_codebook] train batch has no "
                    "'cached_text_part_raw'; rebuild the SigLIP2 feature "
                    "cache or pass --qwen_text_cache_path."
                )
            text_buffer.append(_tp.detach().cpu())
            n_collected += _tp.shape[0]
            if n_collected >= _N_target:
                break
        text_anchors = torch.cat(text_buffer, dim=0)[:_N_target]  # [N, M, D_text]
        # v41 (CLIP backbone fix 2026-06-03): cached_text_part_raw is the raw
        # text-encoder output (512-dim for CLIP-B/16) but the codebook is
        # d_model-dim (768 for CLIP). Project the raw text vectors through
        # the model's text_adapter(s) so they live in the codebook space.
        # For SigLIP2 backbone (text/visual both 768-dim) this is a no-op
        # at the dim level but still applies the trained MLP/Linear.
        if int(text_anchors.shape[-1]) != int(model.d_model):
            print(f"[text_init_codebook] projecting text_anchors "
                  f"{text_anchors.shape[-1]} -> {model.d_model} via text_adapter ...")
            text_anchors = text_anchors.to(args.device)
            with torch.no_grad():
                N_a, M_a, D_a = text_anchors.shape
                if isinstance(model.text_adapter, torch.nn.ModuleList):
                    # per-slot text adapter: apply slot m to column m
                    out_cols = [
                        model.text_adapter[m](text_anchors[:, m, :])
                        for m in range(M_a)
                    ]
                    text_anchors = torch.stack(out_cols, dim=1)  # [N, M, d_model]
                else:
                    text_anchors = model.text_adapter(
                        text_anchors.reshape(N_a * M_a, D_a)
                    ).reshape(N_a, M_a, -1)
            text_anchors = text_anchors.detach().cpu()
            print(f"[text_init_codebook] projected text_anchors shape="
                  f"{tuple(text_anchors.shape)}")
        print(f"[text_init_codebook] collected text_anchors shape="
              f"{tuple(text_anchors.shape)}; calling init...")
        _diag = model.quantizer.initialize_from_text_anchors(
            text_anchors, mode=_text_init_mode, seed=_seed,
        )
        print(f"[text_init_codebook] done: {_diag}")
        del text_buffer, text_anchors

    # (a-1, 2026-09-20 branch arch-exp-2026-09) fixed slot-mass statistics,
    # read from the cache files so no DataLoader (and no RNG) is touched.
    if float(getattr(args, "routing_mass_alpha", 0.0) or 0.0) > 0.0:
        from dna_utils.arch_exp import init_routing_mass_stats
        print(f"[routing-mass] {init_routing_mass_stats(model, args)}")
    # (2026-10-08, Stage 3-C) record the caption memory's provenance beside args.txt
    if getattr(model, "anchor_memory_meta", None):
        _am_path = os.path.join(args.save_log_path, "anchor_memory.json")
        with open(_am_path, "w") as _f:
            json.dump(model.anchor_memory_meta, _f, indent=1)
        print(f"[anchor-memory] provenance -> {_am_path}: {model.anchor_memory_meta}")

    # (2026-11-13, stage V7 U2) record the fixed centroid file beside args.txt
    if getattr(model, "u2_meta", None):
        _u2_path = os.path.join(args.save_log_path, "u2_codebook.json")
        with open(_u2_path, "w") as _f:
            json.dump(model.u2_meta, _f, indent=1)
        print(f"[u2] rigid local banks: {model.u2_meta} -> {_u2_path}")

    # ---------- optimizer ---------------------------------------------------
    backbone_params = [p for p in model.backbone.parameters()             if p.requires_grad]
    # v45: allow text_adapter to have its own LR (typically higher than proj_lr).
    # When --text_adapter_lr is None this collapses to the legacy 2-group setup.
    text_adapter_lr = getattr(args, "text_adapter_lr", None)
    if text_adapter_lr is not None:
        text_adapter_params = [p for n, p in model.named_parameters()
                               if p.requires_grad and n.startswith("text_adapter.")]
        other_params        = [p for n, p in model.named_parameters()
                               if p.requires_grad
                               and not n.startswith("backbone.")
                               and not n.startswith("text_adapter.")]
        n_ta = sum(p.numel() for p in text_adapter_params)
        n_ot = sum(p.numel() for p in other_params)
        print(f"[optimizer] text_adapter group: {len(text_adapter_params)} tensors, "
              f"{n_ta:,} params @ lr={text_adapter_lr}")
        print(f"[optimizer] other group:        {len(other_params)} tensors, "
              f"{n_ot:,} params @ lr={args.proj_lr}")
    else:
        text_adapter_params = []
        other_params = [p for n, p in model.named_parameters()
                        if p.requires_grad and not n.startswith("backbone.")]
    # (2026-11-25, stage BB) trained copy of CLIP vision blocks 10-11: its own group (lr --clip_suffix_lr, weight decay
    # --weight_decay), appended last so param_groups[0] stays the group it was. Empty unless --train_clip_vision_blocks 10,11.
    suffix_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("clip_vision_suffix.")]
    if suffix_params:
        _sid = {id(p) for p in suffix_params}
        other_params = [p for p in other_params if id(p) not in _sid]
        text_adapter_params = [p for p in text_adapter_params if id(p) not in _sid]
    # (2026-11-25, stage BB D-b) trained copy of CLIP TEXT blocks 10-11: its own group (lr --clip_text_suffix_lr, weight decay
    # --weight_decay), appended after the vision group, so the groups before it are unchanged. Empty unless --train_clip_text_blocks 10,11.
    text_suffix_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("clip_text_suffix.")]
    if text_suffix_params:
        _tid = {id(p) for p in text_suffix_params}
        other_params = [p for p in other_params if id(p) not in _tid]
        text_adapter_params = [p for p in text_adapter_params if id(p) not in _tid]
    param_groups = []
    if backbone_params:
        param_groups.append({'params': backbone_params, 'lr': args.backbone_lr,
                             'weight_decay': args.weight_decay})
    if text_adapter_params:
        param_groups.append({'params': text_adapter_params, 'lr': float(text_adapter_lr)})
    if other_params:
        param_groups.append({'params': other_params, 'lr': args.proj_lr})
    if suffix_params:
        param_groups.append({'params': suffix_params, 'lr': float(args.clip_suffix_lr),
                             'weight_decay': args.weight_decay, 'name': 'clip_vision_suffix'})
        _exp = getattr(model, "clip_vision_suffix_trainable_names", None)
        _got = [n for n, p in model.named_parameters() if p.requires_grad and n.startswith("clip_vision_suffix.")]
        print(f"[clip-suffix] optimizer group: {len(suffix_params)} tensors, {sum(p.numel() for p in suffix_params):,} params "
              f"@ lr={float(args.clip_suffix_lr)} weight_decay={args.weight_decay}", flush=True)
        if _exp is None or sorted(_got) != sorted(_exp):
            raise RuntimeError("[clip-suffix] the trained parameter names differ from the model's declared list")
    if text_suffix_params:
        param_groups.append({'params': text_suffix_params, 'lr': float(args.clip_text_suffix_lr),
                             'weight_decay': args.weight_decay, 'name': 'clip_text_suffix'})
        _texp = getattr(model, "clip_text_suffix_trainable_names", None)
        _tgot = [n for n, p in model.named_parameters() if p.requires_grad and n.startswith("clip_text_suffix.")]
        print(f"[clip-text-suffix] optimizer group: {len(text_suffix_params)} tensors, {sum(p.numel() for p in text_suffix_params):,} params "
              f"@ lr={float(args.clip_text_suffix_lr)} weight_decay={args.weight_decay}", flush=True)
        if _texp is None or sorted(_tgot) != sorted(_texp):
            raise RuntimeError("[clip-text-suffix] the trained parameter names differ from the model's declared list")
    if not param_groups:
        raise RuntimeError("No trainable parameters in the model.")
    optimizer = torch.optim.Adam(param_groups)
    if getattr(model, "slot_decoder", None) is not None:      # (2026-11-23, stage V8 R7 SDC) the decoder must be trained
        _opt_ids = {id(p) for g in optimizer.param_groups for p in g['params']}
        _dec = [p for p in model.slot_decoder.parameters()]
        _in = sum(1 for p in _dec if id(p) in _opt_ids)
        print(f"[slot_recon] decoder: {_in} of {len(_dec)} tensors in the optimizer, "
              f"{sum(p.numel() for p in _dec):,} params; lambda {float(args.lambda_slot_recon)}", flush=True)
        if _in != len(_dec):
            raise RuntimeError("[slot_recon] the decoder parameters are not all in the optimizer")
    # ---- LR scheduler ------------------------------------------------------
    # The legacy default was StepLR(step_size=10, gamma=1e-4) which decayed
    # lr to ~0 after epoch 10 and froze training. Default is now 'cosine'
    # (annealed across the full run); 'step' / 'none' are still selectable
    # via the new --lr_scheduler config.
    sched_kind = str(getattr(args, 'lr_scheduler', 'cosine'))
    if sched_kind == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            # D2: fixed LR horizon so every N candidate shares one cosine
            # prefix; --stop_after_epoch shortens training, not the schedule.
            T_max=int(getattr(args, 'lr_schedule_horizon', None) or args.epoch),
            eta_min=float(getattr(args, 'lr_eta_min', 1e-5)),
        )
    elif sched_kind == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(getattr(args, 'lr_step_size', 20)),
            gamma=float(getattr(args, 'lr_gamma', 0.5)),
        )
    elif sched_kind == 'none':
        scheduler = None
    else:
        raise ValueError(f"[train_siglip2] unknown --lr_scheduler={sched_kind!r}")
    print(f"[train_siglip2] lr scheduler = {sched_kind}")

    # ---------- criterion ---------------------------------------------------
    # Reads its weights / hyperparams via getattr fallbacks on `args`, so no
    # config.py edits are required. See `loss_siglip2.DNACodonHashLoss`.
    criterion = DNACodonHashLoss(args).to(args.device)
    # (2026-11-17, stage V8 A / B / C) bind the caption relation to this run's opt_train rows.
    _rel_on = (float(getattr(args, "lambda_caption_relation", 0.0) or 0.0) > 0.0
               or str(getattr(args, "text_hash_ntxent_view", "aug")) == "clean")      # (2026-11-19, TXD / TXS) clean forward + binding
    _rel_snap_checked = [False]
    _rel_grad_reported = [False]
    if _rel_on:
        if not _p0_stage1:
            raise ValueError("--lambda_caption_relation > 0 runs only in P0 stage 1 (the relation is bound to opt_train rows)")
        criterion.bind_caption_relation(trainset, _opt_idx, args.siglip2_feature_cache_dir, args.qwen_text_cache_path)
        print(f"[caption_relation] bound {criterion._caption_relation.path} to {len(_opt_idx)} opt_train rows; "
              f"stage {args.caption_relation_stage}, lambda {args.lambda_caption_relation}; text-hash view "
              f"{getattr(args, 'text_hash_ntxent_view', 'aug')}, target {getattr(args, 'text_hash_ntxent_target', 'instance')}, "
              f"alpha {getattr(args, 'text_hash_relation_alpha', 0.5)}", flush=True)

    # Loss components recorded per epoch in log.csv. After the 2026-05-13
    # cleanup of inactive R-series / v15 / `loss_global` terms, this list
    # matches the active set defined in `loss_siglip2.DNACodonHashLoss`.
    # v122: only ACTIVE losses (gating lambda > 0 OR enabling flag set) are
    # logged. Keeps log.csv / tensorboard relevant to *this* run's recipe
    # and ensures newly-added losses (cibhash v119, swav_assign v121,
    # codeword_text_proto v123, etc.) are automatically picked up when
    # their lambdas turn on. See `_build_active_loss_types`.
    loss_types = _build_active_loss_types(args)
    print(f"[csv-logger] active loss keys ({len(loss_types)}): {loss_types}")

    # ---------- per-epoch CSV logger ---------------------------------------
    csv_fields = ["epoch"]
    for phase in ("train", "val"):
        for k in loss_types:
            csv_fields.append(f"{phase}_{k}")
    csv_fields += [
        "eval_mAP",
        # D1 selects N by the raw base-Hamming mAP@R at the candidate's OWN
        # terminal epoch. It was computed every epoch and then dropped here, so
        # the only surviving copy was the best-over-prefix value in the best
        # checkpoint's sidecar -- which lets an N=39 cell report an epoch-4
        # score and collapses the whole grid onto one candidate.
        "eval_mAP_at_R",
        "eval_mAP_R_cutoff",
        # Persist the distance semantics beside the value and cutoff.  The
        # command line is separately sealed, but a selector must be able to
        # reject a self-consistent CSV produced under a different metric
        # without inferring that fact from another artifact.
        "eval_distance_mode",
        "eval_mean_positive_distance",
        "eval_mean_negative_distance",
        "eval_dead_code_ratio_mean",
        "eval_unique_code_ratio",
        "eval_duplicate_rate",
        "eval_mean_base_normalized_entropy",
        "eval_mean_per_codebook_unique_ratio",
    ]
    csv_path = os.path.join(args.save_log_path, "log.csv")
    csv_logger = EpochCSVLogger(csv_path, csv_fields)
    print(f"[csv-logger] writing per-epoch metrics to {csv_path}")

    # TD (2026-10-07): text-dropout path consistency (Stage-3 arm N1).
    _td_lambda = float(getattr(args, "lambda_path_consistency", 0.0))
    _td_p      = float(getattr(args, "text_dropout_p", 0.0))
    _td_routing_checked = [False]   # one-time routing_mode assertion
    # (2026-10-12, K1'd) text_code_kl on the caption-free forward: the extra
    # forward runs every cached step (train and val) with the quantizer's EMA
    # write and revival skipped once, so it changes no codebook state.
    _k1d_active = (float(getattr(args, "lambda_text_code_kl", 0.0)) > 0.0
                   and str(getattr(args, "text_code_kl_path", "text") or "text") == "notext")
    # (2026-10-13, T2) the per-slot contrastive on the caption-free forwards: both views
    # get an extra no-text forward (EMA write and revival skipped once each).
    _cib_notext_active = (float(getattr(args, "lambda_cibhash_ntxent", 0.0)) > 0.0
                          and str(getattr(args, "cibhash_path", "text") or "text") in ("notext", "both"))
    _notext_active = _k1d_active or _cib_notext_active
    # (2026-11-01, DW) caption-free prepass supplies the local slots' EMA statistics input (default off).
    _dw_active = str(getattr(args, "ema_writer", "caption") or "caption") == "notext"
    # Dedicated CPU generator for the per-step text-dropout draw. Creating it
    # does not touch the global RNG, and _td_should_run only draws from it
    # (and only when 0 < p < 1), so data order / worker seeds / dropout masks
    # are bit-identical across arms. Offset 1009 keeps it distinct from the
    # global seed stream.
    _td_gen = torch.Generator().manual_seed(
        int(getattr(args, "random_seed", 42)) + 1009)
    # (2026-10-08, Stage 3-C) dedicated generator for the scheduled-sampling row
    # mask; offset 2027 keeps it distinct from the global and TD streams.
    _anchor_ss_gen = torch.Generator().manual_seed(
        int(getattr(args, "random_seed", 42)) + 2027)
    if hasattr(model, "set_anchor_ss"):
        model.set_anchor_ss(0.0, _anchor_ss_gen)

    # ---------- loop --------------------------------------------------------
    def one_epoch(train, loader, epoch):
        result = {k: 0.0 for k in loss_types}
        _r7_counts: dict = {}                              # (2026-11-23, R7) rows on which each R7 diagnostic column was observed

        for i, batch in tqdm(enumerate(loader)):
            # ---- cached SigLIP2 features (when extract_siglip2_features.py
            # has been run) take priority. They short-circuit the encoder
            # pass entirely.
            cached_vt  = batch.get("cached_visual_tokens_raw", None)
            cached_vg  = batch.get("cached_visual_global",     None)
            cached_tp  = batch.get("cached_text_part_raw",     None)
            cached_ht  = batch.get("has_text",                 None)
            cached_tt  = batch.get("cached_text_tokens",       None)
            cached_ttm = batch.get("cached_text_token_mask",   None)
            # (2026-11-25, stage BB D-b) text layer-10 prefix: handed to the model only when it has --clip_text_suffix
            _tsfx_on = getattr(model, "clip_text_suffix", None) is not None
            _tpfx_kw = ({k: (batch[k].to(args.device) if batch.get(k) is not None else None)
                         for k in ("cached_text_prefix_l10", "cached_text_prefix_mask", "cached_text_prefix_eos")} if _tsfx_on else {})
            _counterfactual_on = (
                bool(train)
                and float(
                    getattr(args, "text_hash_counterfactual_weight", 0.0)
                ) > 0.0
            )
            cached_tf = (
                batch.get("cached_text_foil_raw", None)
                if _counterfactual_on else None
            )
            cached_tfv = (
                batch.get("cached_text_foil_valid", None)
                if _counterfactual_on else None
            )
            cached_tft = (
                batch.get("cached_text_foil_tokens", None)
                if _counterfactual_on else None
            )
            cached_tftm = (
                batch.get("cached_text_foil_token_mask", None)
                if _counterfactual_on else None
            )
            if (cached_tf is None) != (cached_tfv is None):
                raise RuntimeError(
                    "counterfactual text sidecars must be collated as a pair"
                )
            if (cached_tft is None) != (cached_tftm is None):
                raise RuntimeError(
                    "token-level counterfactual text sidecars must be paired"
                )
            cached_tf = cached_tf.to(args.device) if cached_tf is not None else None
            cached_tfv = cached_tfv.to(args.device) if cached_tfv is not None else None
            cached_tft = cached_tft.to(args.device) if cached_tft is not None else None
            cached_tftm = cached_tftm.to(args.device) if cached_tftm is not None else None
            # v29 paired-aug NtXent (train-only): prefer the cached
            # `visual_{tokens,global}_aug{0,1}` views when present
            # (built by extract_siglip2_features.py --save_aug_views 2).
            # If they are not in the batch, fall back to running the
            # live backbone on img_tr1 / img_tr2.
            v29_aug_cached = bool(
                train and getattr(args, 'use_paired_aug_ntxent', False)
                and ('cached_visual_tokens_aug0' in batch)
                and ('cached_visual_tokens_aug1' in batch)
            )
            v29_aug_live = bool(
                train and getattr(args, 'use_paired_aug_ntxent', False)
                and (not v29_aug_cached)
                and ('img_tr1' in batch) and ('img_tr2' in batch)
            )
            v29_train = v29_aug_cached or v29_aug_live
            if v29_train and not v29_aug_cached:
                # live-backbone path: drop the deterministic *visual* cache
                # so the encoder runs on img_tr1 (and img_tr2 for view 2).
                # KEEP cached text inputs -- text-supervised compositional
                # code is a core contribution; routing centroids must come
                # from the Qwen captions when available. (Corrected
                # 2026-11-17: the caption describes the CLEAN image; a crop
                # or jitter can remove or change what it mentions, so the
                # same text is not guaranteed to be correct for both
                # augmented views. It is reused here as an approximation.)
                cached_vt = cached_vg = None
                # `cached_tp`, `cached_ht`, `cached_tt`, `cached_ttm`
                # deliberately preserved (v162 grounded text routing needs
                # the per-image token-level text cache here).
            if v29_aug_cached:
                # cached-aug path: swap visual cache for aug-0 tensors.
                # Text path preserved as above.
                cached_vt = batch['cached_visual_tokens_aug0']
                cached_vg = batch['cached_visual_global_aug0']
                # `cached_tp`, `cached_ht`, `cached_tt`, `cached_ttm` preserved.
            using_cache = cached_vt is not None
            if using_cache:
                cached_vt = cached_vt.to(args.device)
                cached_vg = cached_vg.to(args.device) if cached_vg is not None else None
                cached_tp = cached_tp.to(args.device) if cached_tp is not None else None
                cached_ht = cached_ht.to(args.device) if cached_ht is not None else None
                cached_tt  = cached_tt .to(args.device) if cached_tt  is not None else None
                cached_ttm = cached_ttm.to(args.device) if cached_ttm is not None else None
                pixel_values   = None
                part_input_ids = None
                part_attn      = None
            else:
                # v29 path: use img_tr1 as view-1 input. Otherwise default
                # to the deterministic pixel_values.
                if v29_train:
                    pixel_values = batch['img_tr1'].to(args.device)
                else:
                    pixel_values = batch.get("pixel_values", batch.get("img", None))
                    if pixel_values is None:
                        raise RuntimeError(
                            "[train_siglip2] batch must contain 'pixel_values' / 'img' "
                            "or cached SigLIP2 features."
                        )
                    pixel_values = pixel_values.to(args.device)
                if 'part_input_ids' in batch and 'part_attention_mask' in batch:
                    part_input_ids = batch['part_input_ids'].to(args.device)
                    part_attn      = batch['part_attention_mask'].to(args.device)
                else:
                    part_input_ids = None
                    part_attn      = None
                cached_tt  = cached_tt .to(args.device) if cached_tt  is not None else None
                cached_ttm = cached_ttm.to(args.device) if cached_ttm is not None else None

            # ---- forward --------------------------------------------------
            with _dw_writer(model, _dw_active and train, cached_vt, cached_vg):
                out = model(
                    pixel_values=pixel_values,
                    part_input_ids=part_input_ids,
                    part_attention_mask=part_attn,
                    return_routing=True,
                    cached_visual_tokens_raw=cached_vt,
                    cached_visual_global=cached_vg,
                    cached_text_part_raw=cached_tp,
                    cached_has_text=cached_ht,
                    cached_text_tokens=cached_tt,
                    cached_text_token_mask=cached_ttm,
                    cached_text_foil_raw=cached_tf,
                    cached_text_foil_valid=cached_tfv,
                    cached_text_foil_tokens=cached_tft,
                    cached_text_foil_token_mask=cached_tftm,
                    mec_image_ids=(batch.get("image_path")
                                   if getattr(model, "mec", None) is not None else None),
                    **_tpfx_kw,
                )

            # ---- v29 paired-aug NtXent: forward a SECOND augmented view --
            # Train-only path. View 2 also uses the SAME text path inputs
            # as view 1 (cached_tp / cached_ht / live part_input_ids) --
            # captions describe the original image which is shared
            # between the two augmented views, so text routing belongs in
            # both forwards. Without this the text-supervised
            # compositional-code claim has no training signal at all
            # under paired-aug NtXent.
            out_view2 = None
            if v29_aug_cached:
                with _dw_writer(model, _dw_active and train, batch['cached_visual_tokens_aug1'].to(args.device), batch['cached_visual_global_aug1'].to(args.device)):
                    out_view2 = model(
                        pixel_values=None,
                        part_input_ids=None,
                        part_attention_mask=None,
                        return_routing=True,
                        cached_visual_tokens_raw=batch['cached_visual_tokens_aug1'].to(args.device),
                        cached_visual_global=batch['cached_visual_global_aug1'].to(args.device),
                        cached_text_part_raw=cached_tp,
                        cached_has_text=cached_ht,
                        cached_text_tokens=cached_tt,
                        cached_text_token_mask=cached_ttm,
                        cached_text_foil_raw=cached_tf,
                        cached_text_foil_valid=cached_tfv,
                        compute_text_foil=False,
                        # (2026-11-25, stage BB D-b, E4) view 2 reuses view 1's live caption features, detached: same values
                        # (no dropout), no second graph through the text blocks; view 2's forward itself and its EMA writes stay.
                        **({"text_part_live_override": out["text_part_live"].detach()} if (_tsfx_on and "text_part_live" in out) else {}),
                    )
            elif v29_aug_live and ('img_tr2' in batch):
                pix_v2 = batch['img_tr2'].to(args.device)
                out_view2 = model(
                    pixel_values=pix_v2,
                    part_input_ids=part_input_ids,
                    part_attention_mask=part_attn,
                    return_routing=True,
                    cached_text_tokens=cached_tt,
                    cached_text_token_mask=cached_ttm,
                    cached_text_foil_raw=cached_tf,
                    cached_text_foil_valid=cached_tfv,
                    compute_text_foil=False,
                )

            # ---- TD (2026-10-07): text-dropout path consistency ------------
            # Train-only, cached path only. With probability text_dropout_p
            # per step (1.0 = every step, no RNG draw) run a THIRD forward on
            # the SAME view-1 visual inputs that `out` used but with NO text,
            # so routing_mode is "codebook_mean" = the deployment routing
            # (identical to what --disable_text_supervision would produce).
            # The model stays in training mode here, so the quantizer EMA
            # codebook update also sees the deployment-routed tokens
            # (intended: the codebook is trained on the path it is served on).
            # The criterion distils `out`'s caption-routed assignment into it.
            #
            # Two side effects of the extra training-mode forward, on the
            # steps where it runs:
            #   (1) the quantizer's revive counter (`_revive_step`) advances
            #       once more per step, so dead-codeword revival fires about
            #       1.5-2x more often than in the two-forward baseline;
            #   (2) the teacher distances in `out` were computed against the
            #       codebook BEFORE this step's EMA writes, while the
            #       student's `codebook_distances` are measured against the
            #       codebook AFTER them (the view-1 forward's EMA update has
            #       already been applied when this forward runs).
            # The per-step draw uses the dedicated `_td_gen` generator, never
            # the global RNG (see _td_should_run).
            out_notext = None
            # `_td_should_run` is evaluated first so its RNG draws are unchanged
            # by the K1'd gate (the validator refuses the two arms together).
            _run_td = _td_should_run(train, using_cache, _td_lambda, _td_p, _td_gen)
            if _run_td or _k1d_should_run(using_cache, _notext_active):
                if _notext_active and train:
                    # (2026-10-12, K1'd / 2026-10-13, T2) this forward must not write the codebook
                    model.quantizer._ema_skip_once = True
                out_notext = model(
                    pixel_values=None,
                    part_input_ids=None,
                    part_attention_mask=None,
                    return_routing=True,
                    cached_visual_tokens_raw=cached_vt,
                    cached_visual_global=cached_vg,
                    cached_text_part_raw=None,
                    cached_has_text=None,
                )
                if not _td_routing_checked[0]:
                    if out_notext.get("routing_mode") not in _DEPLOYMENT_ROUTING_MODES:
                        raise RuntimeError(
                            "[path_consistency] no-text forward returned "
                            f"routing_mode={out_notext.get('routing_mode')!r}, "
                            "expected a deployment routing mode"
                        )
                    _td_routing_checked[0] = True
            # (2026-10-13, T2) caption-free forward of VIEW 2 for the per-slot contrastive on the
            # deployment path; same inputs as `out_view2`, no text, no codebook write.
            out_notext_view2 = None
            if _k1d_should_run(using_cache, _cib_notext_active) and v29_aug_cached:
                if train:
                    model.quantizer._ema_skip_once = True
                out_notext_view2 = model(
                    pixel_values=None,
                    part_input_ids=None,
                    part_attention_mask=None,
                    return_routing=True,
                    cached_visual_tokens_raw=batch['cached_visual_tokens_aug1'].to(args.device),
                    cached_visual_global=batch['cached_visual_global_aug1'].to(args.device),
                    cached_text_part_raw=None,
                    cached_has_text=None,
                )

            # ---- (2026-11-17, stage V8 A / B / C) extra canonical clean forward ------
            # Train-only. Caption-routed exactly like the two augmented forwards; reads the cached clean (whole-image
            # resize) tokens; writes no codebook EMA and advances no revival counter (_ema_skip_once). Only its slot tokens
            # are used, by the caption-relation term.
            out_clean = None
            if train and _rel_on:
                if not v29_aug_cached or 'idx' not in batch:
                    raise RuntimeError("[caption_relation] needs the cached clean / augmented views and batch['idx']")
                _snap = None
                if not _rel_snap_checked[0]:                # first clean forward: prove it writes no model state and draws no RNG
                    _snap = {"buf:" + n: b.detach().clone() for n, b in model.named_buffers()}
                    _snap.update({"quantizer." + k: getattr(model.quantizer, k).detach().clone()
                                  for k in ("codebooks", "cluster_size", "embed_avg", "embed_sqavg", "_revive_step")
                                  if isinstance(getattr(model.quantizer, k, None), torch.Tensor)})
                    _snap["rng:cpu"] = torch.get_rng_state()
                    if torch.cuda.is_available():
                        for _di in range(torch.cuda.device_count()):
                            _snap[f"rng:cuda{_di}"] = torch.cuda.get_rng_state(_di)
                # trackers of the caption tokens that this forward's text path would advance once more (read only by
                # --eval_routing_mode text_prototype / the CLS-verified mask): restored right after the forward.
                _tp_keep = {n: b_.detach().clone() for n, b_ in model.named_buffers()
                            if n in ("text_prototype_ema", "_text_prototype_initialized",
                                     "cls_mask_text_prototype_ema", "_cls_mask_text_prototype_initialized")}
                model.quantizer._ema_skip_once = True
                out_clean = model(
                    pixel_values=None,
                    part_input_ids=None,
                    part_attention_mask=None,
                    return_routing=True,
                    cached_visual_tokens_raw=batch['cached_visual_tokens_raw'].to(args.device),
                    cached_visual_global=batch['cached_visual_global'].to(args.device),
                    cached_text_part_raw=cached_tp,
                    cached_has_text=cached_ht,
                    cached_text_tokens=cached_tt,
                    cached_text_token_mask=cached_ttm,
                    cached_text_foil_raw=cached_tf,
                    cached_text_foil_valid=cached_tfv,
                    compute_text_foil=False,
                )
                if _tp_keep:
                    _bufs_after = dict(model.named_buffers())
                    with torch.no_grad():
                        for _n, _v in _tp_keep.items():
                            _bufs_after[_n].copy_(_v)
                if _snap is not None:
                    _bufs = dict(model.named_buffers())

                    def _now(k):
                        if k == "rng:cpu":
                            return torch.get_rng_state()
                        if k.startswith("rng:cuda"):
                            return torch.cuda.get_rng_state(int(k[8:]))
                        if k.startswith("buf:"):
                            return _bufs[k[4:]].detach()
                        return getattr(model.quantizer, k.split(".", 1)[1]).detach()
                    _chg = [k for k, v in _snap.items() if not torch.equal(v, _now(k))]
                    if _chg:
                        raise RuntimeError(f"[caption_relation] the clean forward changed model state or RNG: {_chg[:10]}")
                    _rel_snap_checked[0] = True
                    print(f"[caption_relation] first clean forward: {sum(k.startswith('buf:') for k in _snap)} buffers, "
                          f"quantizer state and {sum(k.startswith('rng:') for k in _snap)} RNG states unchanged", flush=True)

            # ---- labels ----------------------------------------------------
            mh_labels = batch.get('label',
                          batch.get('labels',
                          batch.get('multi_hot_labels',
                          batch.get('multi_label', None))))
            if mh_labels is not None:
                mh_labels = mh_labels.to(args.device)
            single_labels = batch.get('target', batch.get('class_id', None))
            if single_labels is not None:
                single_labels = single_labels.to(args.device)

            # ---- loss -----------------------------------------------------
            # pixel target for v28a: ImageNet-normalized image tensors. The
            # dataloader keeps them under 'pixel_values' (or 'img') even when
            # cached SigLIP2 features are loaded -- needed by PixelDecoder's
            # MSE target. Use the cached visual_global path (out["visual_global_feat"])
            # for v28b -- handled inside the criterion.
            pixel_target = batch.get('pixel_values', batch.get('img', None))
            if pixel_target is not None:
                pixel_target = pixel_target.to(args.device)
            loss_dict = criterion(
                outputs=out,
                labels=single_labels,
                multi_hot_labels=mh_labels,
                epoch=epoch,
                pixel_target=pixel_target,
                outputs_view2=out_view2,
                enable_counterfactual=bool(train),
                outputs_notext=out_notext,   # TD (2026-10-07); None when off
                outputs_notext_view2=out_notext_view2,   # (2026-10-13, T2); None when off
                outputs_clean=out_clean,                 # (2026-11-17, stage V8); None when off
                rows=(batch['idx'] if out_clean is not None else None),
            )
            loss = loss_dict['loss']

            # (2026-11-17, stage V8) one-time report, first training batch: weighted gradient norms of the instance and the
            # caption-relation terms on the SHARED visual adapter, and (gradient bank) of the relation and VQ terms on the bank.
            if train and _rel_on and not _rel_grad_reported[0]:
                _rel_grad_reported[0] = True
                _va = list(model.visual_adapter.parameters())
                _rep = {"visual_adapter_instance": _weighted_grad_norm(criterion.lambda_cibhash_ntxent, loss_dict['loss_cibhash_ntxent'], _va)}
                if criterion.lambda_caption_relation > 0.0:
                    _rep["visual_adapter_relation"] = _weighted_grad_norm(criterion.lambda_caption_relation, loss_dict['loss_caption_relation'], _va)
                if criterion.text_hash_ntxent_view == "clean":                       # (2026-11-19, TXD / TXS) head + STE path
                    _rep["visual_adapter_text_hash"] = _weighted_grad_norm(criterion.lambda_text_hash_ntxent, loss_dict['loss_text_hash_ntxent_add'], _va)
                    _rep["codon_heads_text_hash"] = _weighted_grad_norm(criterion.lambda_text_hash_ntxent, loss_dict['loss_text_hash_ntxent_add'],
                                                                        list(model.codon_heads.parameters()))
                    _rep["text_adapter_text_hash"] = _weighted_grad_norm(criterion.lambda_text_hash_ntxent, loss_dict['loss_text_hash_ntxent_add'],
                                                                         list(model.text_adapter.parameters()))
                if str(getattr(args, "caption_relation_stage", "prevq")) == "codon":   # (2026-11-18, CIR) head + STE path
                    _rep["codon_heads_relation"] = _weighted_grad_norm(criterion.lambda_caption_relation, loss_dict['loss_caption_relation'],
                                                                       list(model.codon_heads.parameters()))
                _cb = model.quantizer.codebooks
                if isinstance(_cb, torch.nn.Parameter):
                    _rep["bank_relation"] = _weighted_grad_norm(criterion.lambda_caption_relation, loss_dict['loss_caption_relation'], [_cb])
                    _rep["bank_vq"] = _weighted_grad_norm(criterion.lambda_vq, loss_dict['loss_vq'], [_cb])
                print("[caption_relation] first-batch weighted gradient norms: " + json.dumps(_rep), flush=True)

            # ---- backward (train only) ------------------------------------
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # ---- accumulate -----------------------------------------------
            B = (cached_vt.shape[0] if using_cache else pixel_values.shape[0])
            for k in loss_types:
                v = _log_column_value(k, out, loss_dict)
                _epoch_accumulate(result, _r7_counts, k, v, B)

        # mean over the dataset (existing columns); R7 diagnostic columns: mean over the rows they were observed on
        n = len(loader.dataset)
        return _epoch_means(result, _r7_counts, n, loss_types)

    # ---------- writers + epoch loop ---------------------------------------
    train_writer, val_writer = get_summarywriter(loss_types, args.save_log_path)

    eval_every       = int(getattr(args, "eval_every",         5))
    distance_mode    = str(getattr(args, "dna_distance_mode",  "base"))
    codebook_size_cf = int(getattr(args, "codebook_size",      32))

    # ---------- Gumbel-tau cosine annealing config -------------------------
    # When `gumbel_tau_anneal` is on we override the static `gumbel_tau` set
    # at model build time with a cosine schedule from `gumbel_tau_init` down
    # to `gumbel_tau_final` across the full run. Effective `tau` is propagated
    # to every codon head via `model.set_gumbel_tau(...)` at the start of
    # each epoch. Higher tau early -> more exploration -> less code collapse.
    tau_anneal = bool(getattr(args, "gumbel_tau_anneal", True))
    tau_init   = float(getattr(args, "gumbel_tau_init",  2.0))
    tau_final  = float(getattr(args, "gumbel_tau_final", 0.3))
    def _gumbel_tau_for_epoch(e: int) -> float:
        if not tau_anneal:
            return float(getattr(args, "gumbel_tau", 1.0))
        denom = max(int(args.epoch) - 1, 1)
        cos_w = 0.5 * (1.0 + math.cos(math.pi * (e / denom)))
        return tau_final + (tau_init - tau_final) * cos_w

    # v78a: parse split epochs once
    _split_epochs_str = str(getattr(args, "split_epochs", ""))
    _split_epochs = set()
    if _split_epochs_str:
        try:
            _split_epochs = {int(x) for x in _split_epochs_str.split(",") if x.strip()}
        except ValueError:
            _split_epochs = set()
    _split_max = int(getattr(args, "split_max_per_epoch", 12))
    _run_training_time_eval = should_run_training_time_evaluation(
        p0_refit_active=_p0_refit
    )

    for e in range(args.epoch):

        # propagate annealed gumbel-softmax temperature to codon heads
        cur_tau = _gumbel_tau_for_epoch(e)
        model.set_gumbel_tau(cur_tau)

        # v33a: propagate current epoch to model so Sinkhorn router can
        # compute annealed epsilon (no-op when annealing is off).
        if hasattr(model, "set_current_epoch"):
            model.set_current_epoch(e)
        # (2026-10-08, Stage 3-C) scheduled-sampling probability / MIX alpha for this epoch
        if hasattr(model, "set_anchor_ss"):
            model.set_anchor_ss(_anchor_ss_p_for_epoch(e, args), _anchor_ss_gen)
        if hasattr(model, "set_anchor_mix_alpha"):
            model.set_anchor_mix_alpha(_anchor_mix_alpha_for_epoch(e, args))
        # (2026-10-13, Stage PD) two-stage student router: freeze it and route every
        # training forward with it from --free_router_freeze_epoch on.
        if _free_router_enter_stage2(model, e, args):
            print(f"[free-router] epoch {e}: stage 2 -- student frozen, training routes with it")

        # (c-1, 2026-09-20 branch arch-exp-2026-09) end of the VQ-free stage:
        # k-means the routed visual tokens into the codebook before this
        # epoch's first step (RNG states are restored inside).
        if (int(getattr(args, "vq_bypass_epochs", 0) or 0) > 0
                and e == int(args.vq_bypass_epochs)):
            from dna_utils.arch_exp import init_codebook_from_routed_visual
            print(f"[vq-bypass] codebook init at epoch {e}: "
                  f"{init_codebook_from_routed_visual(model, train_loader.dataset, args)}")

        # v112: hierarchical codon decomposition -- refresh text-similarity
        # clusters every N epochs after a warmup, by running k-means on the
        # codebook codewords. Cluster labels are stored as a buffer in the
        # criterion and consumed by _loss_hierarchical_cluster_codon.
        if float(getattr(criterion, "lambda_hierarchical_cluster_codon", 0.0)) > 0.0:
            _warmup = int(getattr(criterion, "hierarchical_cluster_warmup_epochs", 5))
            _refresh_every = max(1, int(getattr(criterion, "hierarchical_cluster_refresh_every", 5)))
            _not_init = not bool(criterion.hierarchical_cluster_initialized.item())
            _refresh_now = (
                e >= _warmup
                and (_not_init or ((e - _warmup) % _refresh_every == 0))
            )
            if _refresh_now:
                cb_buf = model.quantizer.get_effective_codebooks()   # [M, K_max, D]
                cb_mask = model.quantizer.get_effective_active_mask() # [M, K_max] bool
                _method = str(getattr(args, "hierarchical_cluster_method", "kmeans"))
                _diag = criterion.refresh_clusters(
                    cb_buf, cb_mask, method=_method,
                    seed=int(getattr(args, "random_seed", 42)),
                )
                print(f"[v112-hierarchical] epoch {e}: refreshed clusters -- "
                      f"C={_diag['C']}, active_per_cb={_diag['active_per_cb']}, "
                      f"elapsed={_diag['elapsed_sec']:.2f}s")

        # v78a: codeword split at scheduled epochs (BEFORE this epoch's training)
        if e in _split_epochs and hasattr(model.quantizer, "do_split"):
            print(f"[v78a] split hook at epoch {e}: sweeping train loader to "
                  f"collect z_per_cw + full-code collision pressure")
            with torch.no_grad():
                model.eval()
                z_per_cw, cp = _collect_split_data(model, train_loader, args.device,
                                                    M=model.num_codebooks,
                                                    K_max=model.quantizer.K_max)
            info = model.quantizer.do_split(
                max_splits=_split_max, z_per_cw=z_per_cw,
                collision_pressure=cp,
            )
            print(f"[v78a] split @ ep{e}: n_split={info['n_split_total']}, "
                  f"per_codebook={info['split_count_per_codebook']}, "
                  f"active_K={info['active_K_per_codebook']}")

        _sfx_groups = [g for g in optimizer.param_groups if g.get("name") == "clip_vision_suffix"]   # (2026-11-25, stage BB)
        if _sfx_groups:
            print(f"[clip-suffix] epoch {e}: effective lr {_sfx_groups[0]['lr']:.3e}, weight_decay {_sfx_groups[0]['weight_decay']}", flush=True)
        _tsfx_groups = [g for g in optimizer.param_groups if g.get("name") == "clip_text_suffix"]   # (2026-11-25, stage BB D-b)
        if _tsfx_groups:
            print(f"[clip-text-suffix] epoch {e}: effective lr {_tsfx_groups[0]['lr']:.3e}, weight_decay {_tsfx_groups[0]['weight_decay']}", flush=True)
        _set_epoch_training_mode(model, criterion, True)
        train_result = one_epoch(train=True, loader=train_loader, epoch=e)
        if scheduler is not None:
            scheduler.step()

        if not _run_training_time_eval:
            # E* is already fixed by stage 1. Running a validation loss here
            # would require consuming the official test split and serves no
            # selection purpose, so retain the CSV schema with explicit NaNs.
            val_result = {loss_name: float("nan") for loss_name in loss_types}
        else:
            with torch.no_grad():
                _set_epoch_training_mode(model, criterion, False)
                val_result = one_epoch(
                    train=False,
                    loader=(
                        val_query_loader
                        if val_query_loader is not None
                        else test_loader
                    ),
                    epoch=e,
                )

        # tensorboard
        for loss in loss_types:
            train_writer.add_scalar(f'train/loss/{loss}', train_result[loss], e)
            val_writer.add_scalar  (f'val/loss/{loss}',   val_result[loss],   e)

        # ---------- mid-training retrieval eval (every eval_every epochs)
        eval_row: dict = {}
        run_mid_eval = (
            _run_training_time_eval
            and eval_every > 0
            and ((e + 1) % eval_every == 0 or (e + 1) == args.epoch)
        )
        if run_mid_eval:
            try:
                model.eval()
                print(f"[mid-eval] running retrieval+collapse eval at epoch {e}")
                from evaluation_siglip2 import resolve_map_at_r as _resolve_map_at_r
                _mid_map_r = _resolve_map_at_r(getattr(args, "dataset", None))
                retrieval, collapse = _mid_train_eval(
                    model,
                    (val_query_loader if val_query_loader is not None else test_loader),
                    args.device,
                    distance_mode=distance_mode,
                    codebook_size=codebook_size_cf,
                    map_at_r=_mid_map_r,
                    db_loader=val_db_loader,
                )
                eval_row = {
                    "eval_mAP":                          retrieval["mAP"],
                    "eval_distance_mode":                distance_mode,
                    "eval_mean_positive_distance":       retrieval["mean_positive_distance"],
                    "eval_mean_negative_distance":       retrieval["mean_negative_distance"],
                    "eval_dead_code_ratio_mean":         float(np.mean(collapse["dead_code_ratio"])),
                    "eval_unique_code_ratio":            collapse["unique_code_ratio"],
                    "eval_duplicate_rate":               collapse["duplicate_rate"],
                    "eval_mean_base_normalized_entropy": collapse["mean_base_normalized_entropy"],
                    "eval_mean_per_codebook_unique_ratio": collapse.get(
                        "mean_per_codebook_unique_ratio", 0.0,
                    ),
                }
                if "mAP_at_R" in retrieval:
                    eval_row["eval_mAP_at_R"] = retrieval["mAP_at_R"]
                    eval_row["eval_mAP_R_cutoff"] = retrieval["mAP_R_cutoff"]
                for k, v in eval_row.items():
                    if not isinstance(v, str):
                        val_writer.add_scalar(f"eval/{k}", float(v), e)
                _map_r_str = (
                    f", mAP@{retrieval['mAP_R_cutoff']}(proxy)={retrieval['mAP_at_R']:.4f}"
                    if "mAP_at_R" in retrieval else ""
                )
                print(
                    f"[mid-eval] epoch {e}: mAP={retrieval['mAP']:.4f}{_map_r_str}, "
                    f"unique={collapse['unique_code_ratio']:.4f}, "
                    f"per-cb-unique={collapse.get('mean_per_codebook_unique_ratio', 0.0):.4f}, "
                    f"dead={float(np.mean(collapse['dead_code_ratio'])):.4f}"
                )
            except Exception as ex:
                _raise_mid_eval_if_campaign(args, ex)
                print(f"[mid-eval] WARNING: skipped due to error: {ex}")

        # ---------- per-epoch CSV append
        csv_row = {"epoch": e}
        for k in loss_types:
            csv_row[f"train_{k}"] = train_result.get(k, "")
            csv_row[f"val_{k}"]   = val_result  .get(k, "")
        csv_row.update(eval_row)
        csv_logger.log(csv_row)

        if ((e + 1) % args.print_epoch) == 0:
            print_one_epoch_info(e, [train_result, val_result])

        # Track best mid-eval mAP. Legacy/direct runs also persist best weights;
        # an admitted Phase-3 campaign keeps the metric tracking but omits that
        # non-authoritative second full state_dict (~630 MiB in current runs).
        # Under the P0 protocol this score comes from the held-out val split and
        # defaults to mAP@R (the reported paper metric); without P0 it is the
        # legacy test-split mAP.
        # Select on the metric that gets reported (mAP@R) whenever it is
        # available -- under both protocols. The baselines' checkpoints are
        # likewise chosen by mAP@R, so selecting on full mAP here would compare
        # two different selection criteria.
        _sel_key = (
            "eval_mAP_at_R"
            if (getattr(args, "val_select_metric", "mAP_at_R") == "mAP_at_R"
                and "eval_mAP_at_R" in eval_row)
            else "eval_mAP"
        )
        _eval_mAP = float(eval_row.get(_sel_key, -1.0)) if eval_row else -1.0
        if _eval_mAP > getattr(args, "_best_mid_mAP", -1.0):
            args._best_mid_mAP = _eval_mAP
            args._best_mid_epoch = int(e)
            args._best_mid_metric = _sel_key
            if _phase3_terminal_checkpoint_only(args):
                print(
                    f"[best-ckpt] new best mid-eval mAP={_eval_mAP:.4f} at "
                    f"epoch {e} — metric tracked; Phase-3 terminal-only "
                    "policy skips non-authoritative best checkpoint files"
                )
            else:
                best_model_path = os.path.join(args.save_model_state_path, "model_state_dict_best.pth")
                best_crit_path  = os.path.join(args.save_model_state_path, "criterion_state_dict_best.pth")
                from dna_utils.run_identity import bind_phase3_campaign_to_state_dict
                _best_state = bind_phase3_campaign_to_state_dict(
                    model.state_dict(), None)
                torch.save(_best_state, best_model_path)
                torch.save(criterion.state_dict(), best_crit_path)
                # F01: the best weights carry a DIFFERENT epoch from the final ones,
                # and the extraction epoch resolver reads the sidecar. Saving the
                # weights without one left the best checkpoint unusable by the
                # fail-closed resolver.
                from dna_utils.runtime_state import (
                    resolve_horizons as _rh, write_checkpoint_metadata as _wcm)
                _h = _rh(args)
                _wcm(best_model_path,
                     checkpoint_epoch_zero_based=int(e),
                     training_epoch_budget=int(args.epoch),
                     stop_after_epoch=getattr(args, "stop_after_epoch", None),
                     lr_schedule_horizon=_h.lr_schedule_horizon,
                     sinkhorn_schedule_horizon=_h.sinkhorn_schedule_horizon,
                     # The flags are --sinkhorn_epsilon_init/--sinkhorn_epsilon_final;
                     # reading `sinkhorn_eps` recorded None for every best sidecar,
                     # so a best checkpoint had no operating point to restore.
                     sinkhorn_epsilon_init=getattr(
                         args, "sinkhorn_epsilon_init", None),
                     sinkhorn_epsilon_final=getattr(
                         args, "sinkhorn_epsilon_final", None),
                     lr_scheduler=getattr(args, "lr_scheduler", None),
                     extra={
                         "checkpoint_role": "best_mid_eval",
                         "selection_metric": _sel_key,
                         "selection_value": float(_eval_mAP),
                     })
                print(f"[best-ckpt] new best mid-eval mAP={_eval_mAP:.4f} at epoch {e} — saved to model_state_dict_best.pth")

        # (2026-10-14) slim epoch checkpoints every --epoch_checkpoint_every epochs (the mid-eval epochs at K = 5)
        _eck = int(getattr(args, "epoch_checkpoint_every", 0) or 0)
        if _eck > 0 and (e + 1) % _eck == 0:
            _ecd = _save_epoch_checkpoint(model, args, e)
            print(f"[epoch-ckpt] epoch {e}: slim checkpoint -> {_ecd}")

        # Save ONLY the final-epoch checkpoint. Per-epoch intermediates were
        # ~1.5 GB each (SigLIP2 backbone serialized), filling /home quickly.
        # `args.best_save` is now a no-op for intermediate epochs.
        _stop_ep = getattr(args, "stop_after_epoch", None)
        _is_stop_point = (_stop_ep is not None and e >= int(_stop_ep))
        if (e + 1) == args.epoch or _is_stop_point:
            model_path = os.path.join(args.save_model_state_path, "model_state_dict.pth")
            crit_path  = os.path.join(args.save_model_state_path, "criterion_state_dict.pth")
            from dna_utils.run_identity import bind_phase3_campaign_to_state_dict
            _final_state = bind_phase3_campaign_to_state_dict(
                model.state_dict(),
                getattr(args, "_phase3_campaign_binding", None))
            torch.save(_final_state, model_path)
            # Persist the criterion too so its EMA buffer survives a resume.
            torch.save(criterion.state_dict(), crit_path)
            # F01: `_current_epoch` is a plain int, so it does NOT travel in the
            # state dict. Without this sidecar a reload infers at epoch 0, i.e.
            # at the INITIAL Sinkhorn epsilon rather than the annealed one the
            # weights were trained with.
            from dna_utils.runtime_state import (
                resolve_horizons as _rh, write_checkpoint_metadata as _wcm)
            _h = _rh(args)
            _wcm(model_path,
                 checkpoint_epoch_zero_based=int(e),
                 training_epoch_budget=int(args.epoch),
                 stop_after_epoch=_stop_ep,
                 lr_schedule_horizon=_h.lr_schedule_horizon,
                 sinkhorn_schedule_horizon=_h.sinkhorn_schedule_horizon,
                 sinkhorn_epsilon_init=getattr(args, "sinkhorn_epsilon_init", None),
                 sinkhorn_epsilon_final=getattr(args, "sinkhorn_epsilon_final", None),
                 lr_scheduler=str(getattr(args, "lr_scheduler", "cosine")),
                 extra={
                     # `--tag` is `nargs='+'`, so `args.tag` is a LIST. `str()`
                     # on it wrote "['p3fQ_flickr_A_v4_N4_s42']" into the
                     # checkpoint's provenance, and the campaign compares that
                     # field against the bare tag it asked for -- so every cell
                     # of P16C trained to completion and was then refused with
                     # `extra.identity`. Four cells, 129 minutes, nothing kept.
                     #
                     # The joined form is not a new convention: it is the same
                     # `"_".join(...)` that `_resolve_save_path` (above) uses to
                     # build the run directory this checkpoint sits in, so the
                     # identity now names the run the way everything else does.
                     "tag": ("_".join(args.tag)
                             if getattr(args, "tag", None) else ""),
                     "dataset": str(getattr(args, "dataset", "")),
                     "random_seed": int(getattr(args, "random_seed", 42)),
                     "num_semantic_parts": int(getattr(args, "num_semantic_parts", 0) or 0),
                     "num_codons_per_codebook": int(getattr(args, "num_codons_per_codebook", 3)),
                     **({"phase3_campaign":
                         getattr(args, "_phase3_campaign_binding")}
                        if getattr(args, "_phase3_campaign_binding", None)
                        is not None else {}),
                 })
            print(f"Final checkpoint saved to `{args.save_model_state_path}`")
            # For a legacy/direct run, if best differs from final, replace the
            # final file for downstream evaluation/extraction and retain the
            # best file. Phase-3 always takes the preservation branch above and
            # intentionally has no best file.
            if bool(getattr(args, "final_epoch_eval", False)) or \
                    bool(getattr(args, "keep_final_checkpoint", False)):
                print(f"[final-epoch-eval] keeping FINAL-epoch checkpoint "
                      f"(epoch {e}); best-ckpt swap SKIPPED (leakage-free protocol)")
            elif hasattr(args, "_best_mid_epoch") and args._best_mid_epoch != e:
                best_model_path = os.path.join(args.save_model_state_path, "model_state_dict_best.pth")
                if os.path.exists(best_model_path):
                    import shutil
                    _sel_src = "val" if getattr(args, "_val_protocol", False) else "test(LEAKY)"
                    print(f"[best-ckpt] swapping final checkpoint with best "
                          f"(epoch {args._best_mid_epoch}, "
                          f"{getattr(args, '_best_mid_metric', 'eval_mAP')}={args._best_mid_mAP:.4f} "
                          f"on {_sel_src}) for final eval")
                    # F01: copying the weights alone left the final sidecar
                    # describing the file that was just overwritten -- a SHA that
                    # matched nothing and an epoch belonging to another
                    # checkpoint, which is exactly what the resolver trusts.
                    from dna_utils.runtime_state import swap_best_into_final
                    swap_best_into_final(
                        best_model_path, model_path,
                        best_epoch_zero_based=int(args._best_mid_epoch))
                    best_crit_path = os.path.join(args.save_model_state_path, "criterion_state_dict_best.pth")
                    if os.path.exists(best_crit_path):
                        shutil.copy2(best_crit_path, crit_path)
                    # Reload model from best checkpoint for in-memory use too
                    model.load_state_dict(torch.load(best_model_path, map_location=args.device, weights_only=False))

        if _is_stop_point:
            _lr_now = optimizer.param_groups[0]["lr"]
            print(f"[refit-stop] stopping after epoch {e} (E* chosen on val); "
                  f"LR schedule left at T_max={args.epoch} so this matches epoch {e} "
                  f"of a full {args.epoch}-epoch run (lr now {_lr_now:.3e}). "
                  f"Trained on the FULL train split.")
            break

    args.save_arg()

    train_writer.flush(); train_writer.close()
    val_writer.flush();   val_writer.close()

    # ---------- end-of-training extraction + full evaluation -------------
    # Dataset launchers carry `-ev` for their normal/full-train path.  A P0
    # stage-1 run also goes through those launchers, but exists only to select
    # E* on held-out train data and must never consume the official test split.
    # Stage 2 has no `_val_protocol` flag and therefore performs the one
    # permitted official-test extraction/evaluation after scratch refitting.
    from p0_protocol import should_run_official_test_evaluation

    _official_test_eval_allowed = should_run_official_test_evaluation(
        evaluation_requested=getattr(args, "evaluation", False),
        val_protocol_active=getattr(args, "_val_protocol", False),
    )
    if (
        getattr(args, "evaluation", False)
        and not _official_test_eval_allowed
    ):
        print(
            "[p0-stage1] SKIP official-test extraction/evaluation: "
            "E* was selected on held-out train validation; official test is "
            "reserved for the scratch full-train refit."
        )
    if _official_test_eval_allowed:
        from extraction_siglip2 import extract_code as _extract_code
        from evaluation_siglip2 import evaluation as _evaluation
        # Optionally swap cache for final evaluation (e.g., train on FAIRrank
        # multi-view cache, evaluate on whole-image cache for paper-claim
        # inference mode). Restores after eval so any post-hoc analysis still
        # has training cache pointer if needed.
        _eval_cache = getattr(args, "eval_cache_dir", None)
        _saved_cache = args.siglip2_feature_cache_dir
        _saved_whiten = getattr(args, "text_whiten_npz", None)
        from p0_protocol import resolve_eval_text_whiten_path

        _eval_whiten = resolve_eval_text_whiten_path(
            training_text_whiten_path=_saved_whiten,
            explicit_eval_text_whiten_path=getattr(
                args, "eval_text_whiten_npz", None
            ),
        )
        if _eval_whiten and not os.path.exists(_eval_whiten):
            raise FileNotFoundError(
                "FINAL extraction text-whitening matrix does not exist: "
                f"{_eval_whiten}"
            )
        # AUTO-DETECT: if user did not set --eval_cache_dir, try stripping known
        # multi-view/crop suffixes from the training cache. This ensures viz +
        # final eval consistently use whole-image inference on any dataset that
        # trained on a FAIRrank/localL8K3 cache with a matching whole-image
        # sibling. User-provided --eval_cache_dir takes precedence.
        if not _eval_cache:
            _train_cache = str(_saved_cache).rstrip("/")
            for _sfx in ("_FAIRrankL8K3", "_localL8K3"):
                if _train_cache.endswith(_sfx):
                    _candidate = _train_cache[: -len(_sfx)]
                    if os.path.exists(_candidate):
                        _eval_cache = _candidate
                        print(f"[final-eval] AUTO-DETECT whole-image cache: {_train_cache} (train) -> {_eval_cache} (eval)")
                        args.eval_cache_dir = _eval_cache
                        break
        if _eval_cache and os.path.exists(_eval_cache):
            print(f"[final-eval] OVERRIDE cache: {_saved_cache} -> {_eval_cache}")
            args.siglip2_feature_cache_dir = _eval_cache
        args.text_whiten_npz = _eval_whiten
        if _eval_whiten != _saved_whiten:
            print(f"[final-eval] EXPLICIT text_whiten override: {_eval_whiten}")
        elif _eval_cache and _saved_whiten:
            print(
                "[final-eval] PRESERVE training text_whiten across cache "
                f"override: {_saved_whiten}"
            )
        try:
            print("[final-eval] running extraction ...")
            _extract_code(args)
        except Exception as ex:
            # A paper run whose final extraction failed has no codes to report.
            # Swallowing this produced tables traced to a stale extraction.
            raise RuntimeError(
                f"[final-eval] extraction failed: {ex}. This is fatal for a "
                f"paper run; the reported codes would come from a previous "
                f"extraction in the same directory.") from ex
        finally:
            # The explicit override is scoped to extraction. Post-eval
            # diagnostics and the in-memory training model retain the
            # training transform contract.
            args.text_whiten_npz = _saved_whiten
        try:
            print(f"[final-eval] running evaluation (distance_mode={distance_mode}) ...")
            from evaluation_siglip2 import resolve_map_at_r as _resolve_map_at_r
            _map_r = _resolve_map_at_r(getattr(args, "dataset", None))
            if _map_r is not None:
                print(f"[final-eval] paper mAP@R cutoff for {args.dataset} = {_map_r}")
            _evaluation(
                args.save_result_path,
                distance_mode=distance_mode,
                codebook_size=codebook_size_cf,
                map_at_r=_map_r,
                dataset_name=getattr(args, "dataset", None),
            )
        except Exception as ex:
            # The extraction above is fatal for exactly this reason, and the
            # evaluation is what turns those codes into the reported number.
            # Printing and continuing let a run finish with rc 0 and no metric
            # JSON at all, which downstream then reads as a completed cell.
            raise RuntimeError(
                f"[final-eval] evaluation failed: {ex}. This is fatal for a "
                f"paper run: the cell would exit successfully with no metrics, "
                f"and a reader cannot tell that from a cell that has them."
            ) from ex
        # Restore (post-eval compositional uses _cache below; keep it on eval cache too)
        # so compositional_eval reads correctly on the eval-cache features.

        # ---------- post-eval compositional analysis ---------------------
        # NMI + drop ablation + B0/B1/B2 lift. Each wrapped in try/except so
        # a single failure does not block the others or viz below. Disable
        # with --no-post_eval_compositional.
        if bool(getattr(args, "post_eval_compositional", True)):
            _rd = args.save_result_path
            _cache = getattr(args, "siglip2_feature_cache_dir", None)
            _droot = os.path.join(args.dataset_dir, args.dataset)
            try:
                print("[post-eval] pairwise NMI ...")
                import subprocess, sys
                subprocess.run([sys.executable,
                    os.path.join(os.path.dirname(__file__), "scripts/pairwise_nmi.py"),
                    "--results", _rd], check=False, timeout=600)
            except Exception as ex:
                print(f"[post-eval] pairwise_nmi failed: {ex}")
            try:
                import numpy as _np
                _ndb = int(_np.load(os.path.join(_rd, "extract_db.npz"))["base_indices"].shape[0])
                _subset = 1000 if _ndb > 25000 else 2000
                print(f"[post-eval] drop ablation (subset={_subset}) ...")
                import subprocess, sys
                subprocess.run([sys.executable,
                    os.path.join(os.path.dirname(__file__),
                                 "scripts/codebook_drop_ablation_fast.py"),
                    "--result_dir", _rd,
                    "--subset_queries", str(_subset),
                    "--num_codebooks", str(model.num_codebooks)],
                    check=False, timeout=1800)
            except Exception as ex:
                print(f"[post-eval] drop_ablation failed: {ex}")
            try:
                if _cache and os.path.exists(_cache):
                    print("[post-eval] compositional B0/B1/B2 ...")
                    import subprocess, sys
                    subprocess.run([sys.executable,
                        os.path.join(os.path.dirname(__file__),
                                     "compositional_eval.py"),
                        "--result_dir", _rd,
                        "--cache_dir", _cache,
                        "--dataset_root", _droot,
                        "--skip_grids"],
                        check=False, timeout=1200)
                else:
                    print(f"[post-eval] skipped compositional (cache_dir missing: {_cache})")
            except Exception as ex:
                print(f"[post-eval] compositional_eval failed: {ex}")

    # ---------- end-of-training diagnostic plots --------------------------
    # Routing heatmap + per-codebook t-SNE go into the run directory next to
    # log.csv / evaluation_*.json. Disable with --no_visualize.
    from p0_protocol import should_run_test_consuming_visualization

    _visualization_requested = bool(getattr(args, "visualize", True))
    _visualize_allowed = should_run_test_consuming_visualization(
        visualization_requested=_visualization_requested,
        val_protocol_active=getattr(args, "_val_protocol", False),
        p0_refit_active=_p0_refit,
    )
    if (
        getattr(args, "_val_protocol", False)
        and _visualization_requested
    ):
        print(
            "[p0-stage1] SKIP end-of-training visualization because the "
            "codebook t-SNE path consumes the official test split."
        )
        _visualize_allowed = False
    elif _p0_refit and _visualization_requested:
        print(
            "[p0-stage2] SKIP end-of-training visualization because the "
            "codebook t-SNE path would consume the official test after the "
            "single final extraction."
        )
    if _visualize_allowed:
        try:
            from dna_utils import visualize_routing, visualize_codebook_tsne
        except ImportError as ie:
            print(f"[visualize] skipped (missing dep: {ie})")
        else:
            qwen_jsonl = getattr(args, "qwen_text_cache_path", None)
            n_routing  = int(getattr(args, "viz_routing_samples", 12))
            n_tsne     = int(getattr(args, "viz_tsne_samples",    2000))
            # When --eval_cache_dir is set, rebuild a viz_trainset on the
            # whole-image cache so the routing heatmap reflects the
            # paper-claim inference mode (1 image, 196 tokens) rather than
            # the training-cache K-crop layout.
            _viz_trainset = trainset
            _eval_cache_for_viz = getattr(args, "eval_cache_dir", None)
            if _eval_cache_for_viz and os.path.exists(_eval_cache_for_viz):
                try:
                    print(f"[visualize] rebuilding viz_trainset on eval cache: {_eval_cache_for_viz}")
                    _viz_trainset, _, _ = load_dataset(
                        args.dataset_dir, args.dataset, setting='setting1',
                        train_transform=transform, test_transform=test_transform,
                        load_train=True, load_database=False, load_test=False,
                        return_index=True, return_paired_aug_img=False,
                        qwen_text_cache_path=qwen_jsonl,
                        siglip2_feature_cache_dir=_eval_cache_for_viz,
                        force_pixel_decode=False,
                    )
                except Exception as e:
                    print(f"[visualize] viz_trainset rebuild failed: {e} — falling back to trainset")
                    _viz_trainset = trainset
            try:
                # Use viz_trainset (whole-image cache when override is set).
                visualize_routing(
                    model, _viz_trainset,
                    save_path=os.path.join(args.save_result_path, "viz_routing_heatmap.png"),
                    qwen_jsonl_path=qwen_jsonl,
                    num_samples=n_routing,
                    device=args.device,
                )
            except Exception as e:
                print(f"[visualize_routing] failed: {e}")
            try:
                visualize_codebook_tsne(
                    model, testset,
                    save_path=os.path.join(args.save_result_path, "viz_codebook_tsne.png"),
                    num_samples=n_tsne,
                    device=args.device,
                )
            except Exception as e:
                print(f"[visualize_codebook_tsne] failed: {e}")


if __name__ == '__main__':
    args = Config()
    args.set_args()
    # Override the legacy nested layout (`result/<date>/<tag>/log/...` +
    # `result/<date>/<tag>/model_state/...`) with a flat per-run directory.
    # `set_args()` eagerly mkdir's those legacy paths even though we never
    # use them under SigLIP2. Capture and clean them up so `result/` is not
    # littered with empty `<date>/<tag>/log,model_state/` skeletons.
    legacy_log         = args.save_log_path
    legacy_model_state = args.save_model_state_path
    legacy_result_path = args.save_result_path

    flat_dir = _resolve_save_path(args)
    args.save_result_path      = flat_dir.rstrip(os.sep)
    args.save_log_path         = flat_dir
    args.save_model_state_path = flat_dir

    for _p in (legacy_log, legacy_model_state, legacy_result_path):
        try:
            if os.path.isdir(_p) and not os.listdir(_p):
                os.rmdir(_p)
        except OSError:
            pass
    _date_parent = os.path.dirname(legacy_result_path) if legacy_result_path else None
    try:
        if _date_parent and os.path.isdir(_date_parent) and not os.listdir(_date_parent):
            os.rmdir(_date_parent)
    except OSError:
        pass

    args.print_info()
    main(args)
