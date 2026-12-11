"""(2026-12-03, stageRO seed expansion) SEED_EXEC_MANIFEST.json = the s42 RO_EXEC_MANIFEST.json file set RE-HASHED NOW (every file must
still have its recorded s42 sha: the shared tree and the entry / wrapper are unchanged since the s42 lanes) with run_ro_lane.sh replaced by
its seed copy run_ro_seed_lane.sh, plus the 6 seed cmd files and their command manifest. run_ro_seed_lane.sh verifies it at lane start
(mismatch -> no cell runs, rc 7) and at lane end. Refuses to overwrite.  Usage: build_seed_exec_manifest.py"""
import hashlib
import json
import os
import sys

SD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds"
RO_EXEC = os.path.join(os.path.dirname(SD), "RO_EXEC_MANIFEST.json")
RO_EXEC_SHA = "32c2de0cefc2b944fa0ca800252ab8f6f291bcfde63755d623406b3e758a052a"
CMD_MAN = os.path.join(SD, "cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")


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
    for e in m["entries"]:
        assert sha(e["cmd"]["path"]) == e["cmd"]["sha256"]
        files[e["cmd"]["path"]] = e["cmd"]["sha256"]
    rec = {"note": "CPD + RO seed lanes: the s42 RO exec file set (re-hashed, unchanged; run_ro_lane.sh replaced by run_ro_seed_lane.sh) + "
                   "the 6 seed cmd files + their command manifest", "s42_exec_manifest": [RO_EXEC, RO_EXEC_SHA],
           "n_files": len(files), "files": dict(sorted(files.items()))}
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(f"SEED_EXEC_MANIFEST.json files={len(files)} sha256 {sha(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
