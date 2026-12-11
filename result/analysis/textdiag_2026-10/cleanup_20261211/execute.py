"""Execute plan.json (cleanup_20261211). Refuses if plan.json changed, if any open-stage pin changed since the dry run, if a target is now
named in an open pin, or if a target is not a regular non-link file inside its run folder with the planned name pattern. Per file: sha256
of the current bytes, the sidecar's checkpoint_sha256 (if any), unlink, then one flushed ledger row. Folders and every other file stay."""
import json, os, re, sys, hashlib, time
C = os.path.dirname(os.path.abspath(__file__)); plan_p = os.path.join(C, "plan.json")
if hashlib.sha256(open(plan_p, "rb").read()).hexdigest() != sys.argv[1]: sys.exit("plan.json changed; refusing")
plan = json.load(open(plan_p)); open_text = ""
for p, h in plan["open_pins_sha256"].items():
    b = open(p, "rb").read()
    if hashlib.sha256(b).hexdigest() != h: sys.exit(f"open pin changed since the dry run: {p}")
    if not p.endswith("PINS_BI.json"): open_text += b.decode(errors="ignore")
RX = {"D": re.compile(r"^(model_state_dict(_best)?\.pth|criterion_state_dict(_best)?\.pth)$"),
      "B": re.compile(r"^(model|criterion)_state_dict_best\.pth$"), "N": re.compile(r"^epoch_\d{3}\.pth$")}
for r in plan["runs"]:
    for f in r["files"]:
        fp = f["path"]
        if fp in open_text or (r["part"] != "N" and os.path.basename(r["root"]) in open_text): sys.exit(f"target named in an open pin: {fp}")
        if not fp.startswith(r["root"] + "/") or not RX[r["part"]].match(os.path.basename(fp)): sys.exit(f"unexpected target {fp}")
led = open(os.path.join(C, "ledger.jsonl"), "a"); n = b = 0; t0 = time.time(); gone = 0
for part in "DNB":
    for r in plan["runs"]:
        if r["part"] != part: continue
        for f in r["files"]:
            fp = f["path"]
            if not os.path.lexists(fp): gone += 1; continue
            if os.path.islink(fp) or not os.path.isfile(fp): sys.exit(f"not a regular file now: {fp}")
            h = hashlib.sha256()
            with open(fp, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""): h.update(chunk)
            side = fp + ".runtime.json"; rec = None
            if os.path.exists(side):
                try: rec = json.load(open(side)).get("checkpoint_sha256")
                except Exception: rec = "unreadable"
            st = os.stat(fp); os.unlink(fp)
            led.write(json.dumps({"t": time.strftime("%F %T"), "part": part, "run": os.path.basename(r["root"]), "verdict": r["verdict"],
                                  "path": fp, "bytes": st.st_size, "nlink_before": st.st_nlink, "mtime": st.st_mtime, "sha256": h.hexdigest(),
                                  "sidecar_sha256": rec, "sidecar_matches": (rec == h.hexdigest()) if rec else None, "op": "unlink"}) + "\n")
            led.flush(); n += 1; b += st.st_size
        print(f"[{part}] {r['tag'][:60]} done; cumulative {n} files {b/2**20:.0f} MiB ({time.time()-t0:.0f} s)", flush=True)
kept = sum(os.path.isdir(r["root"]) for r in plan["runs"])
print(f"deleted {n} files, {b/2**20:.0f} MiB; already absent {gone}; folders kept {kept}/{len(plan['runs'])}")
