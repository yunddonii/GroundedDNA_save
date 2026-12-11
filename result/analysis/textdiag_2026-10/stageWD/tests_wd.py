"""stageWD/tests_wd.py -- fixtures for the 2026-11-25 follow-up (W1 finite gate, W3 fidelity pass). CPU only.

  CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5 python tests_wd.py --wdiag PATH --out OUT.json

PATH is wdiag.py or a mutant copy. Integration fixtures run the real measurement path (run_batch + check_reach) on CPD Flickr e004,
opt_train batch 0, with a NaN / Inf injected into W, the total loss, g_W or g_total; each must end in NonFiniteError and never in a
reported reach. Unit fixtures cover the derived-statistic gate, explicit NA, the JSON writer and the five-condition fidelity pass.
Exit 0 only if every fixture behaves as expected; failing fixtures are printed as 'FIXTURE FAIL <name>'.
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile

import torch

CK = ("/home/yschoi/GroundedDNA/result/261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42+bs+64+e+60+proj_lr+0.001"
      "/epoch_ckpt/e004")
HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    spec = importlib.util.spec_from_file_location("wdiag_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wdiag", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.lexists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    wd = load(os.path.abspath(a.wdiag))
    res = {}

    def record(name, ok, detail):
        res[name] = {"ok": bool(ok), "detail": str(detail)[:400]}
        print(("FIXTURE OK   " if ok else "FIXTURE FAIL ") + name + " :: " + str(detail)[:300], flush=True)

    # ---------------- integration fixtures: the real measurement path ----------------
    args = wd.load_args(CK)
    bat = json.load(open(os.path.join(HERE, "batches", "flickr25k.json")))
    tr, _, _, _ = wd.build_trainset(args)
    pristine = wd.pristine_model(args, os.path.join(CK, "model_state_dict.pth"))
    rows = bat["trainset_index_batches"][0]
    wd.assert_rows_opt(tr, rows, args)
    batch = wd.collate(tr, rows)
    f1, f2, ck = wd.trainer_inputs(batch, pristine)
    LSmod = wd.LS
    o_cfwd = LSmod.DNACodonHashLoss.forward
    o_grad = torch.autograd.grad

    def run(name, inject_loss=None, inject_grad=None, expect_nonfinite=True):
        calls = {"n": 0}

        def cfwd(self, *pa, **kw):
            ld = o_cfwd(self, *pa, **kw)
            if inject_loss is not None:
                key, val = inject_loss
                ld[key] = ld[key] + val             # keeps the graph: the gradient becomes non-finite too
            return ld

        def grad(outputs, inputs, *pa, **kw):
            g = list(o_grad(outputs, inputs, *pa, **kw))
            calls["n"] += 1
            if inject_grad is not None and calls["n"] == inject_grad[0]:
                for i, x in enumerate(g):          # first non-None gradient tensor gets one bad element
                    if x is not None:
                        x = x.clone(); x.view(-1)[0] = inject_grad[1]; g[i] = x
                        break
            return tuple(g)
        LSmod.DNACodonHashLoss.forward = cfwd
        torch.autograd.grad = grad
        try:
            r = wd.run_batch(pristine, args, 4, f1, f2, ck, seed=1000)
            wd.check_reach(r)
            outcome, nonfinite = f"no error; visual_adapter frac {r['groups']['visual_adapter']['frac_tensors_gW_nonzero']}", False
            finite_ok = True
        except wd.NonFiniteError as e:
            outcome, nonfinite, finite_ok = f"NonFiniteError: {e}", True, False
        except Exception as e:               # noqa: BLE001
            outcome, nonfinite, finite_ok = f"{type(e).__name__}: {e}", False, False
        finally:
            LSmod.DNACodonHashLoss.forward = o_cfwd
            torch.autograd.grad = o_grad
        record(name, nonfinite if expect_nonfinite else finite_ok, outcome)

    nan, inf = float("nan"), float("inf")
    run("T0_clean_batch_passes", expect_nonfinite=False)
    run("T1_W_nan", inject_loss=("loss_wasserstein", nan))
    run("T2_W_inf", inject_loss=("loss_wasserstein", inf))
    run("T3_total_nan", inject_loss=("loss", nan))
    run("T4_total_neginf", inject_loss=("loss", -inf))
    run("T5_gW_nan", inject_grad=(1, nan))          # call 1 = grad(lambda_W * W)
    run("T6_gW_inf", inject_grad=(1, inf))
    run("T7_gtotal_nan", inject_grad=(2, nan))      # call 2 = grad(total)
    run("T8_gtotal_inf", inject_grad=(2, inf))

    # ---------------- unit fixtures ----------------
    def raises(fn, exc):
        try:
            fn()
            return False, "no error"
        except exc as e:
            return True, f"{type(e).__name__}: {e}"
        except Exception as e:               # noqa: BLE001
            return False, f"{type(e).__name__}: {e}"

    ok, d = raises(lambda: wd.require_finite_stats({"visual_adapter": {"rel_norm": float("nan")}}), wd.NonFiniteError)
    record("T9a_stats_nan_rejected", ok, d)
    ok, d = raises(lambda: wd.require_finite_stats({"visual_adapter": {"cos_gW_grest": float("inf")}}), wd.NonFiniteError)
    record("T9b_stats_inf_rejected", ok, d)
    ok, d = raises(lambda: wd.require_finite_stats({"visual_adapter": {"rel_norm": "nan"}}), wd.NonFiniteError)
    record("T9c_stats_string_other_than_NA_rejected", ok, d)
    try:
        wd.require_finite_stats({"visual_adapter": {"rel_norm": wd.NA, "na_reason": {"rel_norm": "norm_gtotal == 0"}}})
        record("T9d_stats_NA_allowed", True, "NA accepted")
    except Exception as e:                   # noqa: BLE001
        record("T9d_stats_NA_allowed", False, repr(e))
    # explicit NA: a group whose total gradient and g_W are both zero
    names = ["visual_adapter.w", "text_adapter.0.w"]
    gw = [torch.ones(3), torch.zeros(2)]
    gt = [torch.ones(3) * 2, torch.zeros(2)]
    try:
        rd = wd.readings(names, gw, gt)
        g0 = rd["text_adapter_slot0"]
        ok = (g0["rel_norm"] == wd.NA and g0["na_reason"].get("rel_norm") == "norm_gtotal == 0"
              and g0["cos_gW_grest"] == wd.NA and g0["na_reason"].get("cos_gW_grest") == "norm_gW == 0"
              and rd["visual_adapter"]["na_reason"] == {} and abs(rd["visual_adapter"]["rel_norm"] - 0.5) < 1e-12)
        record("T10_explicit_NA", ok, json.dumps({"slot0": g0, "va_rel": rd["visual_adapter"]["rel_norm"]}))
    except Exception as e:                   # noqa: BLE001
        record("T10_explicit_NA", False, repr(e))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.json")
        ok, d = raises(lambda: wd.dump_json({"x": float("nan")}, p), ValueError)
        record("T11a_json_nan_refused", ok, d)
        ok, d = raises(lambda: wd.dump_json({"x": float("inf")}, os.path.join(td, "y.json")), ValueError)
        record("T11b_json_inf_refused", ok, d)
    good = dict(input_mismatch=[], comparison={"W": {"n_fail": 0}}, grads_only_in_harness=[], args_diffs={}, rows_in_opt_train=True)
    try:
        ok = wd.fidelity_pass(**good) is True
        record("T12a_fidelity_pass_all_good", ok, "pass True" if ok else "pass False")
        for k, v in (("input_mismatch", ["f1.x"]), ("comparison", {"W": {"n_fail": 1}}), ("grads_only_in_harness", ["p"]),
                     ("args_diffs", {"lambda_wasserstein": {"args_txt": "0.15", "trainer": "0.3"}}), ("rows_in_opt_train", False)):
            bad = dict(good); bad[k] = v
            r = wd.fidelity_pass(**bad)
            record(f"T12_fidelity_fails_on_{k}", r is False, f"pass {r}")
    except Exception as e:                   # noqa: BLE001
        record("T12_fidelity_pass", False, repr(e))

    n_fail = sum(not v["ok"] for v in res.values())
    out = {"wdiag": os.path.abspath(a.wdiag), "n": len(res), "n_fail": n_fail, "fixtures": res}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    print(f"FIXTURES {len(res) - n_fail}/{len(res)} as expected", flush=True)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
