"""(2026-12-03) Readout wiring check of the encode path, NO forward, validation-run checkpoints only (no official data).
For the CPD + RO validation run (CPDXBRO_N59_s42) of each dataset at P and L: the encode path's own loader (stageT/dense_test_codes.load_run,
called by remote_test_codes.mode_encode) builds the model from the endpoint's args.txt and loads the checkpoint (strict=False plus its
assert: no missing non-backbone key, no unexpected key; FreeAnchorRouter._load_from_state_dict adds a readout-mismatch error that torch
raises under strict=False too). Recorded per endpoint: remote_test_codes.wiring(); checkpoint key set == model non-backbone key set;
every shape equal; free_router.w_c [4,192,768], w_o [4,768,192], no w_v; epoch resolved. Negative controls (must raise): (n1) the CPDXB
base checkpoint (shared readout) into the RO-args model; (n2) the RO checkpoint into a model built with --free_router_readout shared.
Static evidence of caption-free student routing is read from the source (line numbers + text) and stored.
Usage: rot_wiring.py OUT.json   (exclusive)"""
import copy, glob, json, os, re, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import remote_test_codes as RTC  # noqa: E402
DTC, MS = RTC.DTC, RTC.DTC.MS
import torch  # noqa: E402
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"; WT = "/home/yschoi/gdna_textdiag"
RUNS = {"coco": ("td1_coco_V6c1fK64apG0PSLT10W15CPDXBRO_N59_s42", "td1_coco_V6c1fK64apG0PSLT10W15CPDXB_N59_s42", 44),
        "nus": ("td1_nus_V6fK64apG0PSCPDXBRO_N59_s42", "td1_nus_V6fK64apG0PSCPDXB_N59_s42", 9),
        "flickr": ("td1_flickr_V6fK64apG0PSCPDXBRO_N59_s42", "td1_flickr_V6fK64apG0PSCPDXB_N59_s42", 9)}


def one(pat):
    g = glob.glob(os.path.join(R, pat)); assert len(g) == 1, (pat, g); return g[0]


def check(ep):
    args, model, epoch = DTC.load_run(ep, "cpu")
    sd = torch.load(os.path.join(ep, "model_state_dict.pth"), map_location="cpu", weights_only=False)
    ms = {k: tuple(v.shape) for k, v in model.state_dict().items() if "backbone." not in k}
    ck = {k: tuple(v.shape) for k, v in sd.items() if "backbone." not in k}
    w = RTC.wiring(args, model); t = w["router_tensors"]
    r = {"endpoint": ep, "epoch_resolved": epoch, "wiring": w, "key_sets_equal": set(ms) == set(ck), "shapes_equal": all(ms[k] == ck.get(k) for k in ms),
         "n_keys": len(ms), "free_router_keys": sorted(k for k in ck if k.startswith("free_router."))}
    r["ok"] = bool(r["key_sets_equal"] and r["shapes_equal"] and w["router_readout"] == w["model_free_router_readout"] == "per_slot_lowrank"
                   and w["router_rank"] == 192 and t.get("w_c") == [4, 192, 768] and t.get("w_o") == [4, 768, 192] and "w_v" not in t)
    return r


def must_raise(fn):
    try:
        fn()
    except Exception as ex:   # noqa: BLE001 -- the expected refusal
        return {"raised": True, "type": type(ex).__name__, "readout_mismatch": "readout mismatch" in str(ex), "msg": str(ex)[:300]}
    return {"raised": False}


def static_evidence():
    out = {}
    for f, pats in ((os.path.join(WT, "extraction_siglip2.py"), [r"cached_text_part_raw=None", r"assert outputs\[\"routing_mode\"\] in"]),
                    (os.path.join(WT, "model_siglip2.py"), [r"compute_text_path = bool\(self\.training and has_real_text\)",
                                                            r"routing_mode = \"free_router\"", r"if not route_with_text:"])):
        lines = open(f).read().split("\n")
        out[f] = {p: [(i + 1, lines[i].strip()) for i in range(len(lines)) if re.search(p, lines[i])] for p in pats}
    return out


def main(out):
    assert not os.path.exists(out), out
    rec = {"tool": os.path.abspath(__file__), "datasets": {}, "negative": {}, "static": static_evidence()}; ok = True
    for ds, (ro, base, P) in RUNS.items():
        d = one(f"*_{ro}{SUF}"); rec["datasets"][ds] = [check(os.path.join(d, "epoch_ckpt", f"e{e:03d}")) for e in (P, 59)]
        ok &= all(x["ok"] for x in rec["datasets"][ds]); print(ds, [x["ok"] for x in rec["datasets"][ds]], flush=True)
    ep_ro = os.path.join(one(f"*_{RUNS['nus'][0]}{SUF}"), "epoch_ckpt", "e059"); ep_b = os.path.join(one(f"*_{RUNS['nus'][1]}{SUF}"), "epoch_ckpt", "e059")
    args = DTC.parse_args_txt(os.path.join(ep_ro, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0

    def load_into(a, ck):
        m = MS.SigLIP2SemanticOTModel(a); return m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    rec["negative"]["n1_base_ckpt_into_RO_model"] = must_raise(lambda: load_into(copy.deepcopy(args), os.path.join(ep_b, "model_state_dict.pth")))
    a2 = copy.deepcopy(args); a2.free_router_readout = "shared"
    rec["negative"]["n2_RO_ckpt_into_shared_model"] = must_raise(lambda: load_into(a2, os.path.join(ep_ro, "model_state_dict.pth")))
    neg = all(v["raised"] and v["readout_mismatch"] for v in rec["negative"].values())
    st = all(all(v for v in d.values()) for d in rec["static"].values())
    rec["pass"] = bool(ok and neg and st); rec["negative_ok"] = neg; rec["static_found"] = st
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"pass": rec["pass"], "negative_ok": neg, "static_found": st})); return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
