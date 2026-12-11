"""Synthetic input checks for ndb_score.check_cell (supervision items 1 / 2), on COPIES of the smoke fixture lane.
Each variant corrupts exactly one input of the quaternary GreedyHash Flickr cell (re-sealing the sha256 links where
needed so that only the intended check can fire) and must be refused with the expected reason; the unmodified copy must
pass. Usage: check_scorer_inputs.py FIXTURE_LANE WORK_DIR   (WORK_DIR must not exist; it is deleted afterwards)"""
import hashlib, json, os, shutil, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ndb_score as NS  # noqa: E402

CELL = "greedyhash:Flickr25k:quaternary"
TAG = "greedyhash_q4_flickr25k"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def reseal(lane):
    raw = f"{lane}/codes/{TAG}_s42.npz"; s = sha(raw)
    for name, key in ((f"{TAG}_s42.json", "npz_sha256"), (f"{TAG}_s42_gf.json", "source_sha256")):
        p = f"{lane}/codes/{name}"; m = json.load(open(p)); m[key] = s; json.dump(m, open(p, "w"), indent=1)


def edit_json(lane, name, **kv):
    p = f"{lane}/codes/{name}"; m = json.load(open(p)); m.update(kv); json.dump(m, open(p, "w"), indent=1)


def rewrite_npz(lane, fname, key, fn):
    p = f"{lane}/codes/{fname}"; z = dict(np.load(p)); z[key] = fn(z[key]); np.savez(open(p, "wb"), **z)


def _put256(a):
    b = np.asarray(a).astype(np.int16)        # widen first so 256 is stored as 256 (astype(int8) would make it 0)
    b.flat[7] = 256
    assert int(b.max()) == 256
    return b


VARIANTS = {
    "V0_unmodified": (lambda L: None, None),
    "V1_wrong_raw_npz_sha": (lambda L: edit_json(L, f"{TAG}_s42.json", npz_sha256="0" * 64), "RAW npz bytes != the extractor sidecar"),
    "V2_float_raw_bases": (lambda L: (rewrite_npz(L, f"{TAG}_s42.npz", "q_bases", lambda a: a.astype(np.float64) + 0.9), reseal(L)),
                           "q_bases dtype float64 is not integer"),
    "V3_out_of_range_256": (lambda L: (rewrite_npz(L, f"{TAG}_s42.npz", "g_bases", _put256), reseal(L)),
                            "g_bases values outside 0..3"),
    "V4_float_gf_codes": (lambda L: rewrite_npz(L, f"{TAG}_s42_gf.npz", "q_dna", lambda a: a.astype(np.float32)),
                          "q_dna dtype float32 is not integer"),
    "V5_epoch_mismatch": (lambda L: edit_json(L, f"{TAG}_s42.json", epoch_file="epoch_004.pth"), "selected epoch mismatch"),
    "V6_alphabet_mismatch": (lambda L: edit_json(L, f"{TAG}_s42.json", code_alphabet="binary"), "code_alphabet binary != arm quaternary"),
    "V7_method_mismatch": (lambda L: edit_json(L, f"{TAG}_s42.json", method="oh"), "method mismatch"),
}


def main(fixture, work):
    os.makedirs(work)
    ctx = NS.Ctx("flickr")
    results, ok = {}, True
    try:
        for name, (mutate, expect) in VARIANTS.items():
            lane = os.path.join(work, name)
            shutil.copytree(fixture, lane)
            for p in [f"{lane}/logs/lane_selection.jsonl"]:            # point the copy's records at the copy
                text = open(p).read()                                    # read BEFORE truncating for write
                open(p, "w").write(text.replace(fixture, lane))
            for root, _, fs in os.walk(lane):
                for f in fs:
                    if f.endswith(".json") and (f.startswith(TAG) or f.startswith("greedyhash_flickr25k") or f == "p0_selection_only.json"):
                        q = os.path.join(root, f); text = open(q).read()
                        open(q, "w").write(text.replace(fixture, lane))
            mutate(lane)
            lanes, records = NS.read_lanes([lane])
            _, accepted, refused, _ = NS.classify(records)
            c = accepted[CELL]
            data, errs = NS.check_cell(c, ctx)
            passed = (not errs and data is not None) if expect is None else (data is None and any(expect in e for e in errs))
            results[name] = {"expected": expect or "accepted", "errors": errs, "pass": bool(passed)}
            ok &= passed
            print(f"{name}: {'PASS' if passed else 'FAIL'} {errs}", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({"all_pass": bool(ok)}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])))
