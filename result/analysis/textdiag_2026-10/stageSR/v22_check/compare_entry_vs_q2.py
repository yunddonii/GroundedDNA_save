"""Compare the one real v2.2 entry run (Flickr e009 s42, BU0TW_s42 vs BU0_s42) with the stored Q2 rescore, and check its sidecar.

Shared keys must be exactly equal (models and paired bootstrap). Keys only in the entry output must all belong to the ambiguous
group (scored for report only); keys only in Q2 are listed (expected none). The sidecar must describe the output file as it is now.
Usage: compare_entry_vs_q2.py <entry out json> <report json (must not exist)>
"""
import hashlib
import json
import os
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
Q2 = os.path.join(TD, "stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json")
SR = os.path.join(TD, "stageSR")
AMBIG = ("ambiguous", "portrait", "plant_life")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def leaves(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(leaves(v, f"{pre}/{k}" if pre else str(k)))
    elif isinstance(d, list) and d and isinstance(d[0], (dict, list)):
        for i, v in enumerate(d):
            out.update(leaves(v, f"{pre}[{i}]"))
    else:
        out[pre] = d
    return out


def compare(a, b):
    la, lb = leaves(a), leaves(b)
    shared = sorted(set(la) & set(lb))
    mism = [k for k in shared if la[k] != lb[k]]
    only_a = sorted(set(la) - set(lb))
    only_b = sorted(set(lb) - set(la))
    return {"shared": len(shared), "mismatch": len(mism), "mismatch_first": mism[:10],
            "only_entry": len(only_a), "only_entry_non_ambiguous": [k for k in only_a if not any(x in k for x in AMBIG)],
            "only_q2": only_b}


def main():
    out, report = sys.argv[1], sys.argv[2]
    assert not os.path.lexists(report)
    new = json.load(open(out))
    q2 = json.load(open(Q2))
    ref = q2["results"]["e009_s42"]
    rep = {"entry_out": os.path.abspath(out), "entry_out_sha256": sha(out), "q2": Q2, "q2_sha256": sha(Q2), "checks": {}}
    ck = rep["checks"]
    ck["inputs_same_sha"] = {m: new["inputs"][m]["sha256"] == ref["inputs"][m]["sha256"] for m in ref["inputs"]}
    ck["models"] = {m: compare(new["models"][m], ref["models"][m]) for m in ref["models"]}
    ck["bootstrap"] = compare(new["bootstrap_vs_BU0_s42"]["BU0TW_s42"], ref["bootstrap_vs_BU0_s42"]["BU0TW_s42"])
    side = json.load(open(out + ".contract.json"))
    perq = os.path.splitext(out)[0] + "_perquery.npz"
    ck["sidecar"] = {
        "output_sha_matches_file": side["output"]["sha256"] == sha(out),
        "output_inode_matches_file": side["output"]["inode"] == os.lstat(out).st_ino,
        "perquery_sha_matches_file": side["perquery"]["sha256"] == sha(perq),
        "dataset_flickr": side["dataset"] == "flickr" == new["dataset"],
        "contract_v22": side["sr_contract"] == "v2.2" and side["contract_state"] == "v2.2",
        "mode_score": side["mode"] == "score",
        "real_scorer_main": side["scorer_main_replaced_for_test"] is False,
        "entry_sha_current": side["entry"]["sha256"] == sha(os.path.join(SR, "sr_score_v22.py")),
        "adapter_sha_current": side["adapter"]["sha256"] == sha(os.path.join(SR, "sr_axes_v22.py")),
        "contract_sha_current": side["contract_module"]["sha256"] == sha(os.path.join(SR, "sr_contract_v22.py")),
        "frozen_shas": side["frozen_scorer_sha256"] == {
            "sr_score": "9742a53082ad9965103a8841279955237516dfa1cca4041ba0ea7ab2c8818aa6",
            "sr_axes": "044f330c31d92698a36a3cc3603442e4aeba052ac3c024cc9c7378a02fd97380",
            "sr_data": "a85ff08971ce19db9f1ba874ca09dc6703e911d6e7d21d84eea1ea1256422282",
            "sr_metrics": "f2016dcc875e6211a7f90ea481b2b90f25a8c01936589f6cebf1ec3946ae5ec6"},
        "train_admission_flickr": side["train_admission"]["train_txt_sha256"]
        == "16320e1b7afb0b8ec138e26ad2aa3348bc09a733332ce2354122c1f2b7c47108",
        "inputs_match_output": side["inputs"] == new["inputs"],
        "no_tmp_left": not os.path.lexists(out + ".contract.json.tmp"),
    }
    ok = (all(ck["inputs_same_sha"].values())
          and all(c["mismatch"] == 0 and c["shared"] > 0 and not c["only_q2"] and not c["only_entry_non_ambiguous"]
                  for c in list(ck["models"].values()) + [ck["bootstrap"]])
          and all(ck["sidecar"].values()))
    rep["pass"] = ok
    with open(report, "x") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({"pass": ok, "models": {m: (c["shared"], c["mismatch"], c["only_entry"]) for m, c in ck["models"].items()},
                      "bootstrap": (ck["bootstrap"]["shared"], ck["bootstrap"]["mismatch"], ck["bootstrap"]["only_entry"]),
                      "sidecar_all": all(ck["sidecar"].values())}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
