"""(2026-11-25, stage BB D-b) Mutation battery for the text-prefix builder tests. Each mutant is a COPY of build_text_prefix.py with ONE whole
condition changed; every test file runs against it through BUILDER_PATH. MUTANTS must all be detected (a test fails) and the unmodified
copy must pass. EQUIVALENT lists mutants that are expected NOT to be detected, with the reason (audit B1): they are reported, not counted
as detections. The real builder is never edited; copies live in a temporary directory."""
import os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(HERE), "build_text_prefix.py")
TESTS = sorted(os.path.join(HERE, f) for f in os.listdir(HERE) if f.startswith("test_text_prefix_") and f.endswith(".py"))
PY = sys.executable
CAUSAL = '        am, kw = create_causal_mask(config=text_model.config, inputs_embeds=h10, attention_mask=mask2d, past_key_values=None), {"is_causal": True}'
P1LINE = 'p1 = st["p1_n"] == n_expected * N_SLOTS and st["p1_min"] >= COS_MIN'
MUTANTS = [
    # suffix computation
    ("causal_mask_dropped_bidirectional", CAUSAL, '        am, kw = None, {"is_causal": False}'),
    ("mask_dropped_is_causal_kept", CAUSAL, '        am, kw = None, {"is_causal": True}'),            # causal under SDPA; caught by the eager runs
    ("eos_gather_off_by_one", "pooled = hn[torch.arange(hn.shape[0], device=hn.device), eos.to(hn.device).long()]",
     "pooled = hn[torch.arange(hn.shape[0], device=hn.device), (eos.to(hn.device).long() + 1).clamp(max=hn.shape[1] - 1)]"),
    ("only_block_11", "    for li in (PREFIX_LAYER, PREFIX_LAYER + 1):\n        h = text_model.encoder.layers[li](h, am, **kw)",
     "    for li in (PREFIX_LAYER + 1,):\n        h = text_model.encoder.layers[li](h, am, **kw)"),
    ("final_ln_skipped", "    hn = text_model.final_layer_norm(h)", "    hn = h"),
    ("projection_skipped", "    out = text_projection(pooled)\n", "    out = pooled\n"),
    ("storage_length_64", "MAX_LEN = 64; L_STORE = 16;", "MAX_LEN = 64; L_STORE = 64;"),
    ("sentinel_keeps_the_perturbed_positions", "    keep = ~future", "    keep = future"),
    # T0 tokens
    ("eos_lt_store_unchecked", '"eos_lt_store": bool(np.all(eos < L))', '"eos_lt_store": True'),
    ("mask_contiguity_unchecked", '"mask_contiguous": bool(np.array_equal(att.astype(bool), np.arange(ids.shape[1])[None, :] <= eos[:, None])),',
     '"mask_contiguous": True,'),
    ("argmax_identity_unchecked", '"eos_eq_argmax_ids": bool(np.all(eos == ids.argmax(-1))),', '"eos_eq_argmax_ids": True,'),
    ("first_eos_identity_unchecked", '"eos_eq_first_eos": bool(np.all(has_eos) and np.all(eos == first_eos)),', '"eos_eq_first_eos": True,'),
    ("token_at_eos_unchecked", '"token_at_eos_is_eos": bool(np.all((eos >= 0) & (eos < ids.shape[1])) and np.all(ids[ar, np.clip(eos, 0, ids.shape[1] - 1)] == EOS_ID)),',
     '"token_at_eos_is_eos": True,'),
    ("truncation_unchecked", '"not_truncated": bool(np.all(raw_len <= MAX_LEN)),', '"not_truncated": True,'),
    ("bos_unchecked", '"bos_first": bool(np.all(ids[:, 0] == BOS_ID)),', '"bos_first": True,'),
    ("token_failure_not_stopping", '    if not ok_tok:\n        stop("T0 FAILED (tokens): no weight loaded, nothing kept")',
     '    if False:\n        stop("T0 FAILED (tokens): no weight loaded, nothing kept")'),
    ("weights_loaded_before_t0", '    if problems:\n        stop("T0 FAILED (source): no weight loaded, nothing kept")',
     '    _visual_builder().load_pinned_clip(info.get("meta"), "cpu")\n    if problems:\n        stop("T0 FAILED (source): no weight loaded, nothing kept")'),
    ("weight_snapshot_vs_tokenizer_snapshot_unchecked", '    if ident.get("snapshot_dir") != snap:', "    if False:"),
    ("visual_build_identity_unchecked", '    if vis_ident.get("revision") != ident["revision"] or vis_ident.get("weight_sha256") != ident["weight_sha256"]:', "    if False:"),
    # T0 source
    ("slot_map_vs_meta_unchecked", '    if slots != meta.get("text_part_slot_map"):', "    if False:"),
    ("placeholder_slot_unchecked", '    if len(slots) != 1 + N_SLOTS or slots[0] != "PLACEHOLDER_ZEROS":', "    if False:"),
    ("row_alignment_unchecked", "    if ids != dids[:n]:", "    if False:"),
    ("donor_text_part_unchecked", "    elif dtp.shape[0] < n or not np.array_equal(np.asarray(tp), np.asarray(dtp[:n])):", "    elif False:"),
    ("column0_unchecked", "    elif np.any(np.asarray(tp[:, 0]) != 0):", "    elif False:"),
    ("has_text_rule_unchecked", "    if has.shape == (n,) and not np.array_equal(rule, has.astype(bool)):", "    if False:"),
    ("has_text_donor_unchecked", "    if has.shape != (n,) or not np.array_equal(has, dhas[:n]):", "    if False:"),
    ("caption_sha_unchecked", '    if not os.path.isfile(capf) or sha256_file(capf) != meta.get("captions_sha256"):', "    if not os.path.isfile(capf):"),
    ("tokenizer_contract_unchecked", "        if te.get(k) != v:", "        if False:"),
    ("donor_meta_sha_unchecked", '    if not os.path.isfile(os.path.join(donor, "meta.json")) or sha256_file(os.path.join(donor, "meta.json")) != meta.get("donor_meta_sha256"):',
     '    if not os.path.isfile(os.path.join(donor, "meta.json")):'),
    # main wiring
    ("p1_reads_the_wrong_columns", "np.asarray(tp[rr, 1:], np.float32)", "np.asarray(tp[rr, :4], np.float32)"),
    ("stored_mask_not_from_the_tokenizer", '            out["text_prefix_mask.bool.npy"][pos] = att3[rr][:, :, :L_STORE].astype(bool)',
     '            out["text_prefix_mask.bool.npy"][pos] = np.ones_like(att3[rr][:, :, :L_STORE], dtype=bool)'),
    # gate and finalisation
    ("gate_on_rounded_values", P1LINE, 'p1 = st["p1_n"] == n_expected * N_SLOTS and round(st["p1_min"], 6) >= COS_MIN'),
    ("p1_count_ignored", P1LINE, 'p1 = st["p1_min"] >= COS_MIN'),
    ("sentinel_control_not_required", "          and c_ < SENT_SAME and b_ > SENT_DIFF)", "          and c_ < SENT_SAME)"),
    # G1 / G2 (audit 11:0x)
    ("gtf_not_in_gate", '\n          and st["p0_gtf_max"] is not None and st["p0_gtf_max"] < P0_MAXABS)', ")"),
    ("gtf_not_finite_checked", 'if note_finite(st, bi, "get_text_features", g) and note_finite(st, bi, "get_text_features - reference", gdiff):', "if True:"),
    ("sentinel_finiteness_unchecked_in_gate", " and is_finite_number(c_) and is_finite_number(b_)\n", "\n"),
    ("note_sentinel_not_recording", '            st["nonfinite"].append(f"sentinel {k}: {s.get(k)!r}")', "            pass"),
    ("sentinel_not_noted_in_main", "note_sentinel(st, causal_sentinel(", 'st.__setitem__("sentinel", causal_sentinel('),
    ("sentinel_not_in_verdict", '    v["pass"] = bool(all(v.values()))', '    v["pass"] = bool(all(x for k, x in v.items() if k != "PC_pass"))'),
    ("p2_ignored", '    p2 = not st["nonfinite"]', "    p2 = True"),
    ("nonfinite_not_recorded", '        st["nonfinite"].append(f"batch {batch}: {name}")\n        return False', "        return True"),
    ("nonfinite_absorbed_into_p1", '    if ok:\n        st["p1_min"]', '    if True:\n        st["p1_min"]'),
    ("finalize_despite_failure", '    if not verdict["pass"]:\n        json.dump(dict(report, verdict=verdict, status="FAILED")',
     '    if False:\n        json.dump(dict(report, verdict=verdict, status="FAILED")'),
    ("meta_without_text_pass_flag", '"text_positive_controls": report, "text_positive_controls_pass": True})', '"text_positive_controls": report})'),
    ("out_dir_nonempty_allowed", "    if os.path.exists(out_dir) and os.listdir(out_dir):", "    if False:"),
    ("source_entry_unchecked", 'if not os.path.isfile(p) or os.path.islink(p) or f.endswith(".partial") or f == "FAILED_REPORT.json" or f in ARRAYS:',
     "if not os.path.isfile(p):"),
    # tokenizer identity
    ("tokenizer_loaded_by_name", "tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)",
     'tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16", local_files_only=True)'),
    ("tokenizer_hash_unchecked", "        if sha256_file(rp) != rec[rp]:", "        if False:"),
    ("tokenizer_special_ids_unchecked", "    if tok.bos_token_id != BOS_ID or tok.eos_token_id != EOS_ID:", "    if False:"),
]
EQUIVALENT = [
    ("padding_mask_dropped_keep_causal", 'attention_mask=mask2d, past_key_values=None), {"is_causal": True}',
     'attention_mask=torch.ones_like(mask2d), past_key_values=None), {"is_causal": True}',
     "audit B1: with a contiguous prefix the EOS row never attends to a padded key under causal attention, so dropping only the padding "
     "mask cannot change the pooled feature; this is why it is not used as a negative control"),
]


def run(path):
    env = dict(os.environ, BUILDER_PATH=path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="8")
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as bt:
        p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}/t", *TESTS], env=env, capture_output=True,
                           text=True, timeout=900)
    return p.returncode, ([l for l in p.stdout.splitlines() if l.strip()] or [""])[-1]


def main():
    src = open(SRC).read(); ok = True
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "build_text_prefix.py"); shutil.copy(SRC, base)
        rc, tail = run(base); print(f"baseline rc={rc} {tail}", flush=True); ok &= rc == 0
        if rc != 0:                                                  # run 1: a failing baseline made every mutant look detected
            print("BASELINE_FAILED: no mutant run (a mutant cannot be counted as detected against a failing baseline)"); return 1
        for name, a, b in MUTANTS:
            assert src.count(a) == 1, f"{name}: anchor found {src.count(a)} times"
            mp = os.path.join(td, f"m_{name}.py"); open(mp, "w").write(src.replace(a, b))
            rc, tail = run(mp); det = rc != 0; ok &= det
            print(f"{name}: rc={rc} {'DETECTED' if det else 'MISSED'} {tail}", flush=True)
        for name, a, b, why in EQUIVALENT:
            assert src.count(a) == 1, f"{name}: anchor found {src.count(a)} times"
            mp = os.path.join(td, f"e_{name}.py"); open(mp, "w").write(src.replace(a, b))
            rc, tail = run(mp)
            print(f"[equivalent, not counted] {name}: rc={rc} {'not detected (as expected)' if rc == 0 else 'DETECTED'} {tail} -- {why}", flush=True)
    print(f"{len(MUTANTS)} mutants; " + ("ALL_DETECTED" if ok else "BATTERY_FAILED")); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
