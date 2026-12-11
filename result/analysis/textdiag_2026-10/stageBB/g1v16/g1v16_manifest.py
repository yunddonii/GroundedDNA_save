"""(G1V16 manifest v2, 2026-11-27 18:09, supervision b7320b4a section 3: + the reference run's args.txt in RUN_FILES, the one comparison
input check_g1v16 Part B reads that v1 did not record; v1 kept in v1_preserved/)
(G1V16, 2026-11-27: a COPY of tools/g1v15_manifest.py (unchanged there) with only the arm table = {vb2} (the VB2 reference smoke,
stageBB/cmds + PINS_BB_VB2) and the tool list = g1v16.sh, check_g1v16.py, g1v16_manifest.py + the reused, unchanged G1V15 tools
check_g1v15.py, refpin_gate.py, optimizer_order_check.py + child + its result (which covers VB2/text_adapter_lr None and 0.002).)
(2026-11-25, stage BB D-b; supervision 15:1x item 1) G1V15 manifest: fix BEFORE the run exactly which reference outputs and which tools
G1V15 uses, and check them again before training, after each comparison and at the end.
  make   --out M      resolve each arm's reference run (exactly one directory for its tag, else refuse) and its training log; record the
                      sha256 of log.csv, config.pt, model_state_dict.pth, criterion_state_dict.pth, model_state_dict.pth.runtime.json and the
                      training log; the reference command and its pin file; the tools g1v15.sh, check_g1v15.py, refpin_gate.py,
                      g1v15_manifest.py, optimizer_order_check.py + its child + its result JSON (which must say pass true);
                      POST_APPLY_SHA256.txt. Exclusive create (never overwritten).
  verify --manifest M every recorded file still has its hash; each reference tag still resolves to exactly the recorded directory (a second
                      directory for the tag appearing later is a refusal); the optimizer-order result still says pass true. exit 0 / 1.
  get    --manifest M --arm {cpd,fz} --key {ref_dir,ref_log}   print one recorded path (the runner passes only these to the comparator)."""
import argparse, glob, hashlib, json, os, sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; V8 = f"{TD}/stageV8"; BB = f"{TD}/stageBB"
R = "/home/yschoi/GroundedDNA/result"
DEV = "/home/yschoi/gdna_bb_dev/db_text_suffix_20261125"; TOOLS = f"{DEV}/tools"; G16 = f"{BB}/g1v16"
SUF = "+bs+64+e+60+proj_lr+0.001"
ARMS = {"vb2": {"tag": "td1_flickr_V6fK64apG0PSVB2SMK_s42", "log": f"{BB}/out/VB2_smoke/td1_flickr_V6fK64apG0PSVB2SMK_s42.log",
                "cmd": f"{BB}/cmds/td1_flickr_V6fK64apG0PSVB2SMK_s42.cmd", "pins": f"{BB}/PINS_BB_VB2.txt"}}
RUN_FILES = ("log.csv", "config.pt", "model_state_dict.pth", "criterion_state_dict.pth", "model_state_dict.pth.runtime.json",
             "args.txt")                                                   # (v2) read by check_g1v16 Part B
TOOL_FILES = tuple(f"{G16}/{f}" for f in ("g1v16.sh", "check_g1v16.py", "g1v16_manifest.py")) + tuple(
    f"{TOOLS}/{f}" for f in ("check_g1v15.py", "refpin_gate.py", "optimizer_order_check.py", "optimizer_order_child.py",
                             "optimizer_order_check_20261125.json"))
OPT_RESULT = f"{TOOLS}/optimizer_order_check_20261125.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def dirs(tag):
    return sorted(glob.glob(os.path.join(R, f"*_{tag}{SUF}")))


def opt_pass():
    try:
        return json.load(open(OPT_RESULT)).get("pass") is True
    except Exception:
        return False


def make(out):
    assert not os.path.exists(out), f"{out} exists"
    if not opt_pass():
        raise SystemExit(f"refused: {OPT_RESULT} does not say pass true")
    m = {"arms": {}, "tools": {}, "post_apply": {}}
    for arm, a in ARMS.items():
        d = dirs(a["tag"])
        if len(d) != 1:
            raise SystemExit(f"refused: {arm} reference tag {a['tag']} resolves to {len(d)} directories")
        files = {}
        for f in RUN_FILES:
            p = os.path.join(d[0], f)
            if not os.path.isfile(p):
                raise SystemExit(f"refused: {arm} reference file missing: {p}")
            files[p] = sha(p)
        for p in (a["log"], a["cmd"], a["pins"]):
            if not os.path.isfile(p):
                raise SystemExit(f"refused: {arm} file missing: {p}")
            files[p] = sha(p)
        m["arms"][arm] = {"ref_tag": a["tag"], "ref_dir": d[0], "ref_log": a["log"], "files": files}
    for f in TOOL_FILES:
        m["tools"][f] = sha(f)
    m["post_apply"][f"{DEV}/POST_APPLY_SHA256.txt"] = sha(f"{DEV}/POST_APPLY_SHA256.txt")
    json.dump(m, open(out, "x"), indent=1)
    print(f"{out}: {sum(len(a['files']) for a in m['arms'].values())} reference files, {len(m['tools'])} tools")


def verify(path):
    m = json.load(open(path)); bad = []
    for arm, a in m["arms"].items():
        d = dirs(a["ref_tag"])
        if d != [a["ref_dir"]]:
            bad.append(f"{arm}: tag resolves to {d}, recorded {a['ref_dir']}")
        for p, h in a["files"].items():
            if not os.path.isfile(p) or sha(p) != h:
                bad.append(f"{arm}: {p} changed or missing")
    for sec in ("tools", "post_apply"):
        for p, h in m[sec].items():
            if not os.path.isfile(p) or sha(p) != h:
                bad.append(f"{sec}: {p} changed or missing")
    if not opt_pass():
        bad.append("optimizer-order result does not say pass true")
    print("manifest OK" if not bad else "manifest FAILED: " + "; ".join(bad[:10]))
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make"); s.add_argument("--out", required=True)
    s = sub.add_parser("verify"); s.add_argument("--manifest", required=True)
    s = sub.add_parser("get"); s.add_argument("--manifest", required=True); s.add_argument("--arm", choices=sorted(ARMS), required=True)
    s.add_argument("--key", choices=("ref_dir", "ref_log"), required=True)
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.out); return 0
    if a.cmd == "verify":
        return verify(a.manifest)
    print(json.load(open(a.manifest))["arms"][a.arm][a.key]); return 0


if __name__ == "__main__":
    sys.exit(main())
