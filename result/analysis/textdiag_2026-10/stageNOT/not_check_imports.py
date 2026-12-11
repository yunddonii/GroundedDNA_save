"""(2026-12-03, NOT package) Copy of gdna_native_dev/native/check_imports.py, changed in three places:
  ROOTS adds /home/yschoi/gdna_native_off_dev/ (stage 1 runs from gdna_native_dev, the refit from gdna_native_off_dev);
  every record must exit 0 (str '0' or int 0) -- a record of a failed step is never accepted as an import check;
  every record must have empty "official_opens" and "data_opens" (not_run_traced.py), else MISMATCH.
---- original header ----
Refused (exit 1): any loaded file under /home/yschoi/GroundedDNA or /home/yschoi/gdna_ndb_dev; any loaded file under a ROOT that is
not listed in the manifest or whose bytes differ from the listed sha256; a record whose script is not listed; an empty set of
records. site-packages are environment and are not listed. Prints one line
`imports=OK|MISMATCH records=N checked=K unlisted=[...] changed=[...] foreign=[...] official_opens=[...] data_opens=[...] failed=[...]`.

usage: python -I not_check_imports.py EXEC_MANIFEST.json RECORD.json [RECORD.json ...]
"""
import hashlib
import json
import sys

ROOTS = ("/home/yschoi/gdna_native_dev/", "/home/yschoi/gdna_native_off_dev/", "/home/yschoi/gdna_textdiag/")
FOREIGN = ("/home/yschoi/GroundedDNA/", "/home/yschoi/gdna_ndb_dev/")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if len(sys.argv) < 3:
        print("imports=MISMATCH records=0 (usage: not_check_imports.py MANIFEST RECORD...)")
        return 1
    listed = {e["path"]: e["sha256"] for e in json.load(open(sys.argv[1]))["files"]}
    unlisted, changed, foreign, checked, official, data, failed = set(), set(), set(), set(), set(), set(), set()
    for rec_path in sys.argv[2:]:
        rec = json.load(open(rec_path))
        if rec.get("exit") not in (0, "0"):
            failed.add(rec_path)
        official.update(rec.get("official_opens", ["<field missing>"]))
        data.update(rec.get("data_opens", ["<field missing>"]))
        for path in list(rec["files"]) + [rec["script"]]:
            if path.startswith(FOREIGN):
                foreign.add(path)
            elif path.startswith(ROOTS):
                if path not in listed:
                    unlisted.add(path)
                elif sha256(path) != listed[path]:
                    changed.add(path)
                else:
                    checked.add(path)
    ok = not (unlisted or changed or foreign or official or data or failed)
    print(f"imports={'OK' if ok else 'MISMATCH'} records={len(sys.argv) - 2} checked={len(checked)} "
          f"unlisted={sorted(unlisted)} changed={sorted(changed)} foreign={sorted(foreign)} official_opens={sorted(official)} "
          f"data_opens={sorted(data)} failed={sorted(failed)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
