"""CJ terminal base check (ADDENDUM1_CJ_SUPERVISION_87.md section 3). (a) Re-hash the 36 comparator text files and compare with
aux/BASE_TEXT_MANIFEST_20261205_after_launch.json. (b) Compare the BU0 P / L main metrics per seed in out/table/TABLE_CJ.json with the
stored stageLRM/out/table/TABLE_LRM.json (BU0@P / BU0@L, 'arm' values). Exact float equality. Writes OUT (refuses to overwrite)."""
import hashlib, json, os, sys, time
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
MAN = os.path.join(TD, "stageCJ", "aux", "BASE_TEXT_MANIFEST_20261205_after_launch.json")
LRM = os.path.join(TD, "stageLRM", "out", "table", "TABLE_LRM.json")
LRM_SHA = "68d72b772393409d774c39af38d7878c5edaf54917c5ce94e95ba0fcbcfab36f"
CJ = os.path.join(TD, "stageCJ", "out", "table", "TABLE_CJ.json")
MAIN = ["eval_mAP_at_R", "eval_unique_code_ratio", "eval_dead_code_ratio_mean"]
out = sys.argv[1]
assert not os.path.exists(out)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
man = json.load(open(MAN))
files = [{"path": e["path"], "ok": os.path.isfile(e["path"]) and sha(e["path"]) == e["sha256"]} for e in man["entries"]]
lrm_ok = sha(LRM) == LRM_SHA
lrm, cj = json.load(open(LRM)), json.load(open(CJ))
cmp = []
for ep in ("P", "L"):
    lc = {c["dataset"]: c for c in lrm["results"][f"BU0@{ep}"]["cells"]}
    for c in cj["results"][ep]["cells"]:
        for s, v in c["per_seed"].items():
            for k in MAIN:
                a, b = v["bu0"][k], lc[c["dataset"]]["per_seed"][s]["arm"][k]
                cmp.append({"endpoint": ep, "dataset": c["dataset"], "seed": s, "metric": k, "table_cj_bu0": a, "table_lrm_bu0": b, "equal": a == b})
r = {"checked": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "manifest_sha256": sha(MAN), "files_ok": sum(f["ok"] for f in files), "files_n": len(files),
     "table_lrm_sha_ok": lrm_ok, "bu0_metric_equal": sum(x["equal"] for x in cmp), "bu0_metric_n": len(cmp),
     "pass": all(f["ok"] for f in files) and len(files) == 36 and lrm_ok and all(x["equal"] for x in cmp) and len(cmp) == 54,
     "files": files, "bu0_metric_compare": cmp}
json.dump(r, open(out, "x"), indent=1)
print({k: r[k] for k in ("checked", "files_ok", "files_n", "table_lrm_sha_ok", "bu0_metric_equal", "bu0_metric_n", "pass")})
