# T2CT scoring — dependency binding before the run (2026-11-30, no run, no model built, no data read)

PIN: ../PINS_T2SCORE.txt 26da4a29c403b5a48fc9ecd4ff649ce3649bda669b390d97993c973675360661 (666 lines).

1. Extraction (`stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py`): its imported files are recorded per entry in the
   sidecar and gated at run time by `t2sr_check verify` (imported_sources_pinned). Replay on a real current-tree artifact: the gate-1
   G-mech extraction sidecar `stageT2CT/out/gate1/gmech_sr_e004.json` (applied tree, codon_input_mix top2_weighted) lists 31 imported
   files; all 31 are in PINS_T2SCORE.json "sources" with the same sha (0 unpinned). It loads `evaluation_siglip2.py` and
   `scripts/regen_viz_routing.py` from the MAIN tree (/home/yschoi/GroundedDNA), which is what the PIN holds.
2. The other tool processes (`t2score_tool_closure.py`, output `T2SCORE_TOOL_CLOSURE_20261130.json`): t2sr_check, sr_score (with and
   without -I), t2_near, t2_table, t2_verdict, collision_decomp, u2_usage, tcx_output_cap, each imported as a module the way the runner
   starts it (flags, cwd TD, env): 38 project files in the union, all pinned with the same sha -> PASS (rc 0).
   Negative control: the same check with the tcsr_table line removed from a PIN copy fails at exactly that file (rc 1).
3. Imports written inside functions (not loaded by a module import), resolved to files: all pinned except four, none reachable here:
   - model_siglip2 __init__ -> dna_utils/clip_suffix_identity.py: only under --clip_vision_suffix (False in the T2 / CUR-B / XB args,
     absent in the older CTRL runs' args -> default False); the gate-1 extraction did not load it.
   - train_siglip2 main / _mid_train_eval / _phase3_* -> p0_protocol.py, scripts/seal_phase3_inputs.py (and the worktree
     evaluation_siglip2.py, which the resolver guessed; the real run loads the main-tree copy, pinned): training functions; collision_decomp
     uses only TR.get_transform.
   - scripts/slot_role_probe main() -> scripts/heldout_codon_decoding.py: main() is not called; the tools import parse_args_txt only.
