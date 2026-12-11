import hashlib, json, sys
m = json.load(open(sys.argv[1])); bad = []
for p, h in m["files"].items():
    try:
        if hashlib.sha256(open(p, "rb").read()).hexdigest() != h: bad.append(p)
    except OSError: bad.append(p)
print(("OK" if not bad else "MISMATCH") + f" files={len(m['files'])} bad={bad}")
