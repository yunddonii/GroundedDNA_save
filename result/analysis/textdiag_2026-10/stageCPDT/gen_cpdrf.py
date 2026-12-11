"""(2026-11-30, user order "CPD 공식 테스트를 보고 다시 비교해줘") CPD refit commands = the CURRENT refit commands used for the 11-05 / 10-29
official runs (stageV6/cmds_terminal_coco, stageV6/cmds_refit_nf) with exactly: tag RF -> CPDRF, + --routing_plan_detach_pool, and the
stage-V8 storage entry (run dirs to /home/yschoi/GroundedDNA/result; /data is read-only). --check verifies every written file against
that rule token by token. Usage: gen_cpdrf.py [--write | --check]"""
import os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; V6 = os.path.join(TD, "stageV6"); OUT = os.path.join(TD, "stageCPDT/cmds")
ENTRY = [os.path.join(TD, "stageV8/storage_entry_r7.py"), "--route", "/home/yschoi/GroundedDNA", "--"]
SRC = [("cmds_terminal_coco", "td1_coco_V6c1fK64apG0PSLT10W15RF", ["smoke1_s42", "N44_s42", "N44_s43", "N44_s44"]),
       ("cmds_refit_nf", "td1_nus_V6fK64apG0PSRF", ["N9_s42", "N9_s43", "N9_s44"]),
       ("cmds_refit_nf", "td1_flickr_V6fK64apG0PSRF", ["N9_s42", "N9_s43", "N9_s44"])]
FLAG = "--routing_plan_detach_pool"


def build():
    out = {}
    for sub, stem, ends in SRC:
        for e in ends:
            src = os.path.join(V6, sub, f"{stem}_{e}.cmd"); toks = open(src).read().split()
            assert toks[:2] == ["python", "train_siglip2.py"] and FLAG not in toks, src
            i = toks.index("--tag"); old = toks[i + 1]; assert old == f"{stem}_{e}", (old, src)
            new = old.replace("RF_", "CPDRF_", 1); assert new.endswith("CPDRF_" + e), new
            t = list(toks); t[i + 1] = new
            out[new] = (src, ["python"] + ENTRY + t[1:] + [FLAG])
    return out


def check():
    ok = True
    for tag, (src, want) in build().items():
        p = os.path.join(OUT, tag + ".cmd")
        got = open(p).read().split() if os.path.exists(p) else None
        s = open(src).read().split()
        extra = [x for x in (got or []) if x not in s]
        good = got == want and sorted(extra) == sorted(ENTRY + [tag, FLAG])
        print(f"{'OK ' if good else 'BAD'} {tag}  added={extra}"); ok &= good
    print("check", "PASS" if ok else "FAIL", len(build()), "commands"); return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        for tag, (src, toks) in build().items():
            p = os.path.join(OUT, tag + ".cmd"); assert not os.path.exists(p), p
            with open(p, "x") as f:
                f.write(" ".join(toks) + "\n")
        sys.exit(0 if check() else 1)
    sys.exit(0 if check() else 1)
