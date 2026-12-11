"""(2026-12-03, stageRO seed expansion) SEED_EXEC_MANIFEST.json = the s42 RO_EXEC_MANIFEST.json file set RE-HASHED NOW (every file must
still have its recorded s42 sha: the shared tree and the entry / wrapper are unchanged since the s42 lanes) with run_ro_lane.sh replaced by
its seed copy run_ro_seed_lane.sh, plus the 6 seed cmd files and their command manifest. run_ro_seed_lane.sh verifies it at lane start
(mismatch -> no cell runs, rc 7) and at lane end. Refuses to overwrite.  Usage: build_seed_exec_manifest.py
(f6 correction 1, 2026-12-03) Also: (i) the six active training source files the s42 set lacked, unchanged, each with exactly the sha
below now AND the same sha in the approved refit PIN stageROT/refit/PINS_ROTRF.txt (read only); (ii) the launcher launch_seed_lanes.sh
and the shared completion checker seed_completion.py (frozen, so the launcher's prelaunch check and the lane checks cover them)."""
import hashlib
import json
import os
import sys

SD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds"
RO_EXEC = os.path.join(os.path.dirname(SD), "RO_EXEC_MANIFEST.json")
RO_EXEC_SHA = "32c2de0cefc2b944fa0ca800252ab8f6f291bcfde63755d623406b3e758a052a"
CMD_MAN = os.path.join(SD, "cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")
WT = "/home/yschoi/gdna_textdiag"
ROTRF_PINS = f"{WT}/result/analysis/textdiag_2026-10/stageROT/refit/PINS_ROTRF.txt"      # read only
ADDED = {f"{WT}/result/analysis/textdiag_2026-10/stageCK/compact_save.py": "d40a2b85446960a215351d4af3a9e8f598955582ef61fda9e168fd6db8dd81f7",
         f"{WT}/dna_utils/cache_provenance.py": "144f6c0e51517010898ab4d43cea1d0a06d6ca375d55e5e721550dd06453c73b",
         f"{WT}/dna_utils/run_identity.py": "1ffc4e6b29f372e0b249325ad92bc67065069d7ca04af47748e925d9698f186d",
         f"{WT}/p0_protocol.py": "da9aee20f221e896ca2cec3371bb1568568ec831b2c7eaf4f2b0f5f68fade399",
         f"{WT}/val_split.py": "95e415c6f43b714fc349c44c5d449e667429bc0f15fb4af9c4389e82ca9eecc2",
         f"{WT}/evaluation_siglip2.py": "72b4d24de0175b3c3c9b72f44c1040681c59134c9443c3762e770400adf505a0"}
FROZEN = [os.path.join(SD, "launch_seed_lanes.sh"), os.path.join(SD, "seed_completion.py")]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = os.path.join(SD, "SEED_EXEC_MANIFEST.json")
    if os.path.exists(out):
        print(f"{out} exists; refusing"); return 1
    if sha(RO_EXEC) != RO_EXEC_SHA:
        print("RO_EXEC_MANIFEST.json is not the recorded s42 file"); return 1
    old = json.load(open(RO_EXEC))["files"]
    bad = [p for p, h in old.items() if not os.path.isfile(p) or sha(p) != h]
    if bad:
        print(f"files changed since the s42 lanes (refused): {bad}"); return 1
    files = {p: h for p, h in old.items() if os.path.basename(p) != "run_ro_lane.sh"}
    files[os.path.join(SD, "run_ro_seed_lane.sh")] = sha(os.path.join(SD, "run_ro_seed_lane.sh"))
    m = json.load(open(CMD_MAN))
    assert m["n_cells"] == 6 and m["all_negatives_refused"] and all(e["same_diff_as_s42"] for e in m["entries"])
    files[CMD_MAN] = sha(CMD_MAN)
    rotrf = {}
    for ln in open(ROTRF_PINS):
        if ln.strip():
            h, q = ln.rstrip("\n").split("  ", 1)
            rotrf[q] = h
    for q, h in ADDED.items():
        if not os.path.isfile(q) or sha(q) != h or rotrf.get(q) != h:
            print(f"active source {q}: current sha / refit PIN sha differ from the fixed {h} (refused)"); return 1
        files[q] = h
    for q in FROZEN:
        files[q] = sha(q)
    for e in m["entries"]:
        assert sha(e["cmd"]["path"]) == e["cmd"]["sha256"]
        files[e["cmd"]["path"]] = e["cmd"]["sha256"]
    rec = {"note": "CPD + RO seed lanes: the s42 RO exec file set (re-hashed, unchanged; run_ro_lane.sh replaced by run_ro_seed_lane.sh) + "
                   "the 6 seed cmd files + their command manifest + (f6) the 6 active training sources the s42 set lacked (= refit "
                   "PIN shas) + the launcher and the completion checker", "s42_exec_manifest": [RO_EXEC, RO_EXEC_SHA],
           "f6_added_active_sources": ADDED, "f6_rotrf_pins_read": [ROTRF_PINS, sha(ROTRF_PINS)], "f6_frozen": FROZEN,
           "n_files": len(files), "files": dict(sorted(files.items()))}
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(f"SEED_EXEC_MANIFEST.json files={len(files)} sha256 {sha(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
