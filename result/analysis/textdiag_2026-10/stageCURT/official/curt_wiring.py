"""(2026-12-03, CURT official stage) readout wiring check of the encode path for CURRENT, NO forward, training-run checkpoints only (no
official data, nothing under /data). Adapted from stageROT/official/rot_wiring.py: the expected readout is the UNCHANGED shared student
(free_router_readout 'shared' = default; free_router.w_v [768, 768]; no w_c / w_o), which curt_verify.wiring_ok requires in the encode
phase. Endpoints: (1) the CURRENT refit-repeat smoke checkpoint (stageCURT smoke1_s42: today's tree, the RFR command), (2) CPD refit
COCO s42 e044 (CURRENT + plan detach; 11-30 args.txt without the readout keys -> the default applies). Both go through the encode path's
own loader (stageT/dense_test_codes.load_run, called by remote_test_codes.mode_encode): strict=False plus its no-missing / no-unexpected
non-backbone key assert. Negative control (must raise 'readout mismatch'): the CPD + RO refit checkpoint (per_slot_lowrank) loaded into the
shared model built from the CPD refit args.
Usage: curt_wiring.py OUT.json   (exclusive)"""
import copy, glob, json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import remote_test_codes as RTC  # noqa: E402
DTC, MS = RTC.DTC, RTC.DTC.MS
import torch  # noqa: E402
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"


def one(pat):
    g = glob.glob(os.path.join(R, pat)); assert len(g) == 1, (pat, g); return g[0]


def shared_ok(w):
    t = w["router_tensors"]
    return bool(w["router_readout"] == w["model_free_router_readout"] == "shared" and t.get("w_v") == [768, 768]
                and "w_c" not in t and "w_o" not in t)


def check(ep):
    args, model, epoch = DTC.load_run(ep, "cpu")
    sd = torch.load(os.path.join(ep, "model_state_dict.pth"), map_location="cpu", weights_only=False)
    ms = {k: tuple(v.shape) for k, v in model.state_dict().items() if "backbone." not in k}
    ck = {k: tuple(v.shape) for k, v in sd.items() if "backbone." not in k}
    w = RTC.wiring(args, model)
    r = {"endpoint": ep, "epoch_resolved": epoch, "wiring": w, "key_sets_equal": set(ms) == set(ck), "shapes_equal": all(ms[k] == ck.get(k) for k in ms),
         "n_keys": len(ms), "free_router_keys": sorted(k for k in ck if k.startswith("free_router."))}
    r["ok"] = bool(r["key_sets_equal"] and r["shapes_equal"] and shared_ok(w))
    return r


def must_raise(fn):
    try:
        fn()
    except Exception as ex:   # noqa: BLE001 -- the expected refusal
        return {"raised": True, "type": type(ex).__name__, "readout_mismatch": "readout mismatch" in str(ex), "msg": str(ex)[:300]}
    return {"raised": False}


def main(out):
    assert not os.path.exists(out), out
    smoke = one("*_td1_coco_V6c1fK64apG0PSLT10W15RFR_smoke1_s42" + SUF)
    cpd = os.path.join(one("*_td1_coco_V6c1fK64apG0PSLT10W15CPDRF_N44_s42" + SUF), "epoch_ckpt", "e044")
    ro = os.path.join(one("*_td1_coco_V6c1fK64apG0PSLT10W15CPDRORF_N59_s42" + SUF), "epoch_ckpt", "e044")
    rec = {"tool": os.path.abspath(__file__), "endpoints": [check(smoke), check(cpd)], "negative": {}}
    args = DTC.parse_args_txt(os.path.join(cpd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0

    def load_into(a, ck):
        m = MS.SigLIP2SemanticOTModel(a); return m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    rec["negative"]["n1_RO_ckpt_into_shared_model"] = must_raise(lambda: load_into(copy.deepcopy(args), os.path.join(ro, "model_state_dict.pth")))
    neg = all(v["raised"] and v["readout_mismatch"] for v in rec["negative"].values())
    rec["pass"] = bool(all(x["ok"] for x in rec["endpoints"]) and neg); rec["negative_ok"] = neg
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"pass": rec["pass"], "endpoints_ok": [x["ok"] for x in rec["endpoints"]], "negative_ok": neg,
                      "wiring": [x["wiring"] for x in rec["endpoints"]]})); return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
