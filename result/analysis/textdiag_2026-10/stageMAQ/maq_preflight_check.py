"""MAQ preflight acceptance (v2 recovery; supervision 'MAQ run1 실패 확정 …' item 2). The preflight runs maq_extract.py --preflight under the
BIOG wrapper; it performs no deployment forward, so a PASSING preflight ends with the wrapper's dedicated exit:
  rc 3 AND the log's last non-empty line is exactly "[postbio] the wrapper never saw a deployment forward".
Accepted only when, in addition, the record OUT.json
  - exists, was written after the stage start (mtime >= --started), has protocol "maq-preflight-v1" and pass True,
  - names the manifest's result_dir, checkpoint sha256, sr_codes sha256 and config.pt path + sha256,
  - reports num_semantic_parts 5 / num_local_parts 4 and equal state digests before / after.
Any other rc (including 0), another last line, a missing / stale / failing / foreign record refuses. Reads files only.
Usage: maq_preflight_check.py --rc RC --log LOG --record OUT.json --manifest maq_manifest.json --dataset DS --started EPOCH_S
       exit 0 accepted, 1 refused"""
import argparse
import json
import os
import sys

WRAPPER_LAST = "[postbio] the wrapper never saw a deployment forward"
PROTOCOL = "maq-preflight-v1"


def decide(rc, log, record, manifest, dataset, started):
    why = []
    if rc != 3:
        why.append(f"rc {rc} != 3")
    lines = [l for l in (open(log, errors="replace").read().splitlines() if os.path.isfile(log) else []) if l.strip()]
    if not lines or lines[-1].strip() != WRAPPER_LAST:
        why.append("the log does not end with the wrapper's no-deployment-forward line")
    if not os.path.isfile(record):
        why.append("no record")
        return why
    if os.path.getmtime(record) < started:
        why.append("the record is older than the stage start")
    try:
        r = json.load(open(record))
    except ValueError:
        return why + ["unreadable record"]
    m = json.load(open(manifest))[dataset]
    want = {"protocol": PROTOCOL, "pass": True, "result_dir": m["result_dir"], "checkpoint_sha256": m["checkpoint_sha256"],
            "sr_codes_sha256": m["sr_codes_sha256"], "num_semantic_parts": 5, "num_local_parts": 4}
    for k, v in want.items():
        if r.get(k) != v:
            why.append(f"{k} = {r.get(k)!r}, want {v!r}")
    cb = r.get("config_pt") or {}
    if os.path.realpath(str(cb.get("selected", ""))) != os.path.realpath(m["config_pt"]) or cb.get("sha256") != m["config_pt_sha256"]:
        why.append("config.pt binding differs from the manifest")
    if not r.get("state_digest") or r.get("state_digest") != r.get("state_digest_after"):
        why.append("state digest missing or changed")
    return why


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", type=int, required=True)
    for k in ("--log", "--record", "--manifest", "--dataset"):
        ap.add_argument(k, required=True)
    ap.add_argument("--started", type=float, required=True)
    a = ap.parse_args(argv)
    why = decide(a.rc, a.log, a.record, a.manifest, a.dataset, a.started)
    print("[maq-preflight] " + ("accepted" if not why else "REFUSED: " + "; ".join(why)))
    return 0 if not why else 1


if __name__ == "__main__":
    sys.exit(main())
