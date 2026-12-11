"""(2026-12-03, user order "refit을 해줘": CURRENT COCO official codes are unreadable on /data (EIO), so re-train the CURRENT COCO refit.)
Commands = the CURRENT COCO refit commands of the 11-05 official run (stageV6/cmds_terminal_coco) with exactly: tag RF -> RFR (refit repeat,
so no record is confused with the 11-05 run dirs) and the stage-V8 storage entry (run dirs to /home/yschoi/GroundedDNA/result). No flag is
added or removed. --check verifies every written file against that rule token by token. Usage: gen_currf.py [--write | --check]"""
import os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; V6 = os.path.join(TD, "stageV6"); OUT = os.path.join(TD, "stageCURT/cmds")
ENTRY = [os.path.join(TD, "stageV8/storage_entry_r7.py"), "--route", "/home/yschoi/GroundedDNA", "--"]
SRC = [("cmds_terminal_coco", "td1_coco_V6c1fK64apG0PSLT10W15RF", ["smoke1_s42", "N44_s42", "N44_s43", "N44_s44"])]


def build():
    out = {}
    for sub, stem, ends in SRC:
        for e in ends:
            src = os.path.join(V6, sub, f"{stem}_{e}.cmd"); toks = open(src).read().split()
            assert toks[:2] == ["python", "train_siglip2.py"] and "--routing_plan_detach_pool" not in toks, src
            i = toks.index("--tag"); old = toks[i + 1]; assert old == f"{stem}_{e}", (old, src)
            new = old.replace("RF_", "RFR_", 1); assert new.endswith("RFR_" + e), new
            t = list(toks); t[i + 1] = new
            out[new] = (src, ["python"] + ENTRY + t[1:])
    return out


def check():
    ok = True
    for tag, (src, want) in build().items():
        p = os.path.join(OUT, tag + ".cmd")
        got = open(p).read().split() if os.path.exists(p) else None
        s = open(src).read().split()
        extra = [x for x in (got or []) if x not in s]
        missing = [x for x in s if x not in (got or [])]
        good = got == want and sorted(extra) == sorted(ENTRY + [tag]) and missing == [tag.replace("RFR_", "RF_", 1)]
        print(f"{'OK ' if good else 'BAD'} {tag}  added={extra} removed={missing}"); ok &= good
    print("check", "PASS" if ok else "FAIL", len(build()), "commands"); return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        for tag, (src, toks) in build().items():
            p = os.path.join(OUT, tag + ".cmd"); assert not os.path.exists(p), p
            with open(p, "x") as f:
                f.write(" ".join(toks) + "\n")
        sys.exit(0 if check() else 1)
    sys.exit(0 if check() else 1)
