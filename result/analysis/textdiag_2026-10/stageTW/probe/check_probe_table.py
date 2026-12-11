"""Small synthetic check of probe_table.py (stage TW; no real run is read). Cases: all valid; wrong window; log mismatch (V4);
validation-row mismatch (V5, whole dataset); constant k (saturated, not counted); existing out_dir; failing cells_check."""
import copy, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_table as PT  # noqa: E402

BIN_EDGES = [0.0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90, 1.0]


def mode_block(rt, mean_k, one, rho=-0.8, const=False):
    return {"routing_mode": PT.ROUTE_MODE[rt], "repeat_first_batch_bitwise_equal": True, "state_unchanged": True, "self_check_k_equal_share": 1.0,
            "n_patches": 1000, "share_k": [one, 0.4, 0.3, round(0.6 - one, 5)], "mean_k": mean_k, "one_slot_share": one,
            "k_hist_entropy_norm": (0.0 if const else 0.8), "k_constant": const, "spearman_q1_k": (None if const else rho), "mean_q1": 0.45,
            "by_q1_bin": [{"q1_bin": [lo, hi], "n": 10, "share": 0.1, "mean_k": 2.0} for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:])],
            "zero_or_tiny_rows": 0, "rows_total": 1000, "inactive_slot_share": 0.0, "has_text_share": ([1.0] if rt == "T" else None),
            "pre_mass_at_or_below_floor_rows": 0, "pre_eligible_excluded_by_post_rows": 0, "kept_mass_at_or_below_floor_rows": 0,
            "eligible_mass_not_preserved_rows": 0, "eligible_max_rel_mass_deviation": 1e-7}


def build(root):
    ind, runs = os.path.join(root, "in"), os.path.join(root, "runs"); os.makedirs(ind); os.makedirs(runs)
    for arm in PT.ARMS:
        for ds in PT.DS:
            for s in PT.SEEDS:
                tag = f"{PT.FAM[ds]}{arm}_N59_s{s}"
                run = os.path.join(runs, f"261210+x_setting1_{tag}+bs+64+e+60+proj_lr+0.001"); os.makedirs(run)
                mk = 2.0 if arm == "BU0TW" else 2.5; one = 0.3 if arm == "BU0TW" else 0.2
                with open(os.path.join(run, "log.csv"), "w") as f:
                    f.write("epoch,val_routing_mean_effective_k,val_routing_fraction_top1\n")
                    for e in range(60):
                        f.write(f"{e},{mk + 0.00003},{one - 0.00002}\n")
                for lab, ep in PT.endpoints(ds):
                    d = {"run": run, "runtime_epoch": int(ep), "window": list(PT.WINDOW[arm][ds]), "full_range": False, "images": 500,
                         "validation_rows_sha256": f"rows_{ds}", "modes": {"D": mode_block("D", mk, one), "T": mode_block("T", mk - 0.5, one + 0.2)}}
                    json.dump(d, open(os.path.join(ind, f"{arm}_{ds}_s{s}_e{ep}.json"), "w"))
    cc = os.path.join(root, "cc.json"); json.dump({"mode": "cells", "arm": "BU0TW", "pass": True}, open(cc, "w"))
    return ind, cc


def edit(ind, name, fn):
    p = os.path.join(ind, name); d = json.load(open(p)); fn(d); json.dump(d, open(p, "w"))


def run(root, ind, cc, sub):
    od = os.path.join(root, sub); rc = PT.main(["--in_dir", ind, "--cells_check", cc, "--out_dir", od])
    return rc, (json.load(open(os.path.join(od, "PROBE_TW.json"))) if rc == 0 else None)


def main():
    res = []
    def chk(name, cond):
        res.append((name, bool(cond))); print(("PASS " if cond else "FAIL ") + name)
    base = tempfile.mkdtemp(prefix="twpt_", dir=os.environ.get("TMPDIR"))
    try:
        r0 = os.path.join(base, "c0"); os.makedirs(r0); ind, cc = build(r0)
        rc, o = run(r0, ind, cc, "t")
        chk("all valid: rc 0 and 36/36", rc == 0 and o["n_valid"] == 36 and not o["entry_problems"])
        chk("all valid: paired d mean k = -0.5", o["paired"]["coco|42|P|D"]["d_mean_k"] == -0.5)
        chk("all valid: label 3/3 both arms", o["labels"]["nus|L|D"] == {"BU0": {"observed_in": "3/3", "saturated_seeds": []},
                                                                        "BU0TW": {"observed_in": "3/3", "saturated_seeds": []}})
        chk("clamp coverage carried into readings and the table", o["readings"]["coco|BU0|42|P|D".replace("coco|BU0", "BU0|coco")]["kept_mass_at_or_below_floor_rows"] == 0
            and "clamp rows" in open(os.path.join(r0, "t", "PROBE_TW.md")).read())
        chk("existing out_dir refused (rc 4)", run(r0, ind, cc, "t")[0] == 4)
        bad = os.path.join(r0, "bad.json"); json.dump({"mode": "cells", "arm": "BU0TW", "pass": False}, open(bad, "w"))
        chk("failing cells_check refused (rc 2)", run(r0, ind, bad, "t2")[0] == 2)

        r1 = os.path.join(base, "c1"); os.makedirs(r1); ind, cc = build(r1)
        edit(ind, "BU0TW_flickr_s43_e009.json", lambda d: d.update(window=[0.6, 0.95]))
        rc, o = run(r1, ind, cc, "t")
        chk("wrong window: entry invalid", rc == 0 and any(k.startswith("BU0TW|flickr|43|P") and "V2" in v[0] for k, v in o["entry_problems"].items()))
        chk("wrong window: paired NOT ESTABLISHED only for that seed", o["paired"]["flickr|43|P|D"] == "NOT ESTABLISHED"
            and isinstance(o["paired"]["flickr|42|P|D"], dict) and isinstance(o["paired"]["flickr|43|L|D"], dict))

        r2 = os.path.join(base, "c2"); os.makedirs(r2); ind, cc = build(r2)
        edit(ind, "BU0_coco_s44_e059.json", lambda d: d["modes"]["D"].update(mean_k=2.6))
        rc, o = run(r2, ind, cc, "t")
        chk("log mismatch (V4): entry invalid", o["paired"]["coco|44|L|D"] == "NOT ESTABLISHED" and "BU0|coco|44|L" in o["entry_problems"])

        r3 = os.path.join(base, "c3"); os.makedirs(r3); ind, cc = build(r3)
        edit(ind, "BU0TW_nus_s42_e009.json", lambda d: d.update(validation_rows_sha256="other"))
        rc, o = run(r3, ind, cc, "t")
        chk("row mismatch (V5): all 12 NUS entries invalid, others valid", o["n_valid"] == 24
            and all(k.split("|")[1] == "nus" for k in o["entry_problems"]))

        r4 = os.path.join(base, "c4"); os.makedirs(r4); ind, cc = build(r4)
        edit(ind, "BU0TW_coco_s42_e044.json", lambda d: d["modes"]["T"].update(k_constant=True, spearman_q1_k=None, k_hist_entropy_norm=0.0))
        rc, o = run(r4, ind, cc, "t")
        chk("constant k: saturated listed, 2/3, entry still valid", o["n_valid"] == 36
            and o["labels"]["coco|P|T"]["BU0TW"] == {"observed_in": "2/3", "saturated_seeds": [42]}
            and o["paired"]["coco|42|P|T"]["d_rho"] is None)
    finally:
        shutil.rmtree(base)
    n = sum(ok for _, ok in res); print(f"{n}/{len(res)} checks passed")
    return 0 if n == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
