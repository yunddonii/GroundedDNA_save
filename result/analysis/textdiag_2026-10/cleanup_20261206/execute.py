"""Execute plan.json: for each checkpoint file (model_state_dict*.pth / criterion_state_dict*.pth) of the listed runs: record path, size,
sha256 of the current bytes, the sidecar's recorded checkpoint_sha256 (if any), then unlink. Folders and every other file stay.
Refuses if any target is referenced by the running stage pins (PINS_QR) or if plan.json changed since the dry run."""
import json, os, sys, hashlib, time
C = os.path.dirname(os.path.abspath(__file__))
plan_p = os.path.join(C, "plan.json"); want = sys.argv[1]
if hashlib.sha256(open(plan_p, "rb").read()).hexdigest() != want: sys.exit("plan.json changed; refusing")
plan = json.load(open(plan_p))
pins = open("/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageQR/PINS_QR.txt").read()
for r in plan["runs"]:
    if os.path.basename(r["dir"]) in pins: sys.exit(f"run referenced by PINS_QR: {r['dir']}")
led = open(os.path.join(C, "ledger.jsonl"), "a"); n = b = 0
for r in plan["runs"]:
    for fp, size in r["ckpt_files"]:
        if not fp.startswith(r["dir"] + "/") or os.path.islink(fp) or not os.path.isfile(fp): sys.exit(f"unexpected target {fp}")
        h = hashlib.sha256()
        with open(fp, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
        side = fp + ".runtime.json"; rec = None
        if os.path.exists(side):
            try: rec = json.load(open(side)).get("checkpoint_sha256")
            except Exception: rec = "unreadable"
        st = os.stat(fp)
        os.unlink(fp)
        led.write(json.dumps({"t": time.strftime("%F %T"), "run": os.path.basename(r["dir"]), "verdict": r["verdict"], "path": fp,
                              "bytes": st.st_size, "mtime": st.st_mtime, "sha256": h.hexdigest(), "sidecar_sha256": rec,
                              "sidecar_matches": (rec == h.hexdigest()) if rec else None, "op": "unlink"}) + "\n"); led.flush()
        n += 1; b += st.st_size
print(f"deleted {n} files, {b/2**20:.0f} MiB; folders kept: {sum(os.path.isdir(r['dir']) for r in plan['runs'])}/{len(plan['runs'])}")
