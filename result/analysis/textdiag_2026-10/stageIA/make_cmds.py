"""IA commands (2026-11-03; directive_independent_attention_20261103.txt section 4) = the selected parents' exact commands with:
new tag; entry ia_entry.py --ia 1; --routing_space clip_dense added; --lambda_plan_distill 0; --lambda_wasserstein 0; the top-p mask flags
(--routing_adaptive_topp, --routing_adaptive_topp_min/_max) and --plan_distill_target postmask removed (IA has no mask / plan to distil).
Everything else (seed, epochs, horizons, caches, split, every other loss weight) is unchanged. Also writes the smoke commands:
Flickr 1-epoch IA (--stop_after_epoch 1) and Flickr 1-epoch default-off parity (--ia 0, the parent's exact flags)."""
import os, shlex

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
ENTRY = os.path.join(HERE, "ia_entry.py")
PAR = {"coco": ("stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "td1_coco_V6c1fK64apG0PSLT10IA_N44_s42"),
       "nus": ("stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "td1_nus_V6fK64apG0PSIA_N9_s42"),
       "flickr25k": ("stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "td1_flickr_V6fK64apG0PSIA_N9_s42")}
DROP = {"--routing_adaptive_topp": 0, "--routing_adaptive_topp_min": 1, "--routing_adaptive_topp_max": 1, "--plan_distill_target": 1}
SET = {"--lambda_plan_distill": "0", "--lambda_wasserstein": "0"}


def edit(tokens, tag, ia):
    assert tokens[:2] == ["python", "train_siglip2.py"], tokens[:2]
    out, i = ["python", ENTRY, "--ia", "1" if ia else "0", "--", "train_siglip2.py"], 2
    seen = set()
    while i < len(tokens):
        t = tokens[i]
        if t == "--tag":
            out += [t, tag]; i += 2; continue
        if ia and t in DROP:
            seen.add(t); i += 1 + DROP[t]; continue
        if ia and t in SET:
            seen.add(t); out += [t, SET[t]]; i += 2; continue
        out.append(t); i += 1
    if ia:
        assert seen == set(DROP) | set(SET), sorted(set(DROP) | set(SET) - seen)
        assert "--routing_space" not in tokens
        out += ["--routing_space", "clip_dense"]
    return out


for ds, (p, tag) in PAR.items():
    tok = shlex.split(open(os.path.join(TD, p)).read())
    open(os.path.join(HERE, "cmds", tag + ".cmd"), "w").write(" ".join(edit(tok, tag, True)) + "\n")
    if ds == "flickr25k":
        for name, ia in (("td1_flickr_IASMK1_s42", True), ("td1_flickr_IA0SMK1_s42", False)):
            t = edit(tok, name, ia); j = t.index("--stop_after_epoch"); t[j + 1] = "1"
            open(os.path.join(HERE, "smoke", name + ".cmd"), "w").write(" ".join(t) + "\n")
print("ok")
