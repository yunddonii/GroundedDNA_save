"""TCRT static check (supervision 41f9502c, 3: "record the flags / defaults as the CURRENT parser interprets them and confirm the arm
difference"). Parses every generated command's trainer tokens with the real parser (config.Config.build_parser, the parser the trainer
uses) WITHOUT running anything, writes the full parsed namespaces, and checks per seed that B26 and TC26 differ in exactly
{tag, cibhash_dynamic_tau_space} with raw -> centered, and that the smoke differs from TC26 s42 in exactly {tag, stop_after_epoch}.
Usage: parse_pair.py OUT.json   (exit 0 pass, 1 fail, 2 refused: OUT exists)"""
import json
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, HERE)
import gen_tcrt as G  # noqa: E402


def trainer_tokens(cmd):
    t = shlex.split(cmd)
    i = [k for k, x in enumerate(t) if os.path.basename(x) == "train_siglip2.py"]
    assert len(i) == 1, cmd[:120]
    return t[i[0] + 1:]


def parse_all():
    sys.path.insert(0, WT)
    os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
    from config import Config
    p = Config.build_parser()
    assert p is not None, "no parser"
    out = {}
    for tag, cmd in G.commands().items():
        ns = p.parse_args(trainer_tokens(cmd))
        out[tag] = {k: (v if isinstance(v, (bool, int, float, str, type(None))) else repr(v)) for k, v in sorted(vars(ns).items())}
    return out


def diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def check(parsed):
    ok = {}
    for s in G.SEEDS:
        b, t = parsed[G.tag("B26", s)], parsed[G.tag("TC26", s)]
        d = diff(b, t)
        ok[f"s{s} parsed B26 vs TC26 differ in exactly tag + cibhash_dynamic_tau_space"] = d == ["cibhash_dynamic_tau_space", "tag"]
        ok[f"s{s} B26 raw, TC26 centered"] = b.get("cibhash_dynamic_tau_space") == "raw" and t.get("cibhash_dynamic_tau_space") == "centered"
        for k, v in {"cibhash_dynamic_tau": True, "cibhash_dynamic_tau_alpha": 0.3, "cibhash_dynamic_tau_skip_global": True,
                     "cibhash_ntxent_source": "visual_token", "use_gumbel_softmax": False, "hash_target_mode": "siglip_cos",
                     "num_semantic_parts": 5, "random_seed": s, "stop_after_epoch": 44, "epoch_checkpoint_every": 5}.items():
            ok[f"s{s} parsed {k} = {v} (both arms)"] = b.get(k) == v and t.get(k) == v
    sm, t42 = parsed[G.smoke_tag()], parsed[G.tag("TC26", 42)]
    ok["smoke vs TC26 s42 differ in exactly stop_after_epoch + tag"] = diff(sm, t42) == ["stop_after_epoch", "tag"] and sm.get("stop_after_epoch") == G.SMOKE_STOP
    return ok


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    if os.path.exists(argv[1]):
        print(f"{argv[1]} exists; refusing")
        return 2
    parsed = parse_all()
    ok = check(parsed)
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    good = bool(ok) and all(ok.values())
    json.dump({"checks": ok, "pass": good, "parsed": parsed}, open(argv[1], "w"), indent=1)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
