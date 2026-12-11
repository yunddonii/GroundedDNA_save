"""Probe inside run_sandboxed.sh: every official split file must refuse open(); train.txt must read with the admitted sha256."""
import hashlib
import json
import sys

R = "/home/yschoi/GroundedDNA/dataset"
ADM = {"MSCOCO": "23654f5427c93f84a36be133098db4eb9bcf0bdf311be5f205313c97e10fed41",
       "NUSWIDE": "91bbb6c8c2eb6b738a647a0aa996705a17b89c3122433db20e524643831cbd10",
       "Flickr25k": "16320e1b7afb0b8ec138e26ad2aa3348bc09a733332ce2354122c1f2b7c47108"}
import os
for ds in ADM:
    for f in ("test.txt", "database.txt"):
        q = f"{R}/{ds}/setting1/{f}"
        if os.access(q, os.R_OK) or os.stat(q).st_size != 0:
            print("not sandboxed: refusing to probe", q)
            sys.exit(5)
rep, ok = {"blocked": {}, "train": {}}, True
for ds, want in ADM.items():
    for f in ("test.txt", "database.txt"):
        p = f"{R}/{ds}/setting1/{f}"
        try:
            open(p, "rb").close()
            rep["blocked"][p], ok = "OPENED", False
        except PermissionError as e:
            rep["blocked"][p] = f"PermissionError errno {e.errno}"
    got = hashlib.sha256(open(f"{R}/{ds}/setting1/train.txt", "rb").read()).hexdigest()
    rep["train"][ds] = got == want
    ok = ok and got == want
rep["pass"] = ok
print(json.dumps(rep, indent=1))
sys.exit(0 if ok else 1)
