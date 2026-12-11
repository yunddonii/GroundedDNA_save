# TCRTSR package — AMEND1 (2026-11-27, after audit_TCRT_complete_TCRTSR_clearance_20261127 dae93b6c)

The package file TCRTSR_PACKAGE_20261127.md (sha 2a204be6…) is the fixed version the run was cleared with and is not edited.

**Current state.** Its header wording ("Status: prepared … manifest, pins and real static check are added once the six cells have
finished … the manifest sha in the runner is still the placeholder `@MAN_SHA@`") describes the draft. Its §6 records the final
state, which supersedes that wording:
- manifest 43b08bb5;
- runner e4c16f8a (MAN_SHA filled);
- PINS_TCRTSR 34b6317c / 823295ba;
- real static check 19/19 ok.

The run was cleared and started at 04:26:41 KST (tmux tcrtsr_coco_20261127).

**Scope of the October-equality observation (§6).**
- What it is: an owner-reported equivalence of the compared logs (45 epochs) and final training states (e044 tensors) for the two
  recipes and six runs compared.
- What it is not:
  - a proof that every internal computation or every input is equivalent;
  - a proof for other recipes or seeds;
  - a direct supervisor verification of the checkpoints.

**Fake-runner count.** The final log has 30 PASS lines; the supervisor confirmed 30.
