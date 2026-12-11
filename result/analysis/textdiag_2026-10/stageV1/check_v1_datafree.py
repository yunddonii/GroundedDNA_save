"""T2-V1 data-free check (2026-11-05; decision_d1_completed_v1_conditional_20261105 section 3A). No GPU, no checkpoint, no model, no training.
Part 1: smoke_probe.py + probe_judge on a fake two-forward loop with a real DataLoader: the correct V1 / control pair passes and each deliberate fault fails; the wrapper draws no random number.
Part 2: summarize_v1.py on the REAL FNE-LEO scorer outputs in a temp overlay: its screen must equal the stored FNE verdict, and each deliberate fault gives INCOMPLETE or FAIL as stated.
Part 3: the exact-recipe gates (check_cells, args_bad) on real run dirs.
Exit 0 only if every expectation holds."""
import glob, importlib.util, json, os, shutil, sys, tempfile, types
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); FNE = os.path.join(TD, "stageFNE")


def load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


P = load("smoke_probe"); S = load("summarize_v1"); K = P.KEYS; fails = []; RUN_DIR = S.run_dir


def expect(name, got, want):
    print(f"{'ok  ' if got == want else 'FAIL'} {name}: {got}"); (got == want) or fails.append(name)


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.quantizer = types.SimpleNamespace(_revive_step=torch.zeros((), dtype=torch.long))

    def forward(self, cached_visual_tokens_raw=None, cached_visual_global=None, pixel_values=None):
        if self.training:
            self.quantizer._revive_step.add_(1)
        return cached_visual_tokens_raw.sum()


class DS(torch.utils.data.Dataset):
    def __init__(self, same=False):
        g = torch.Generator().manual_seed(7); self.d = {k: torch.rand(8, 3, 4, generator=g) for ks in K.values() for k in ks}
        if same:
            for a, b in zip(K["clean"], K["aug0"]):
                self.d[b] = self.d[a].clone()

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.d.items()}


def run(first, second="aug1", third=False, seed=0, same=False, mixed=False):
    torch.manual_seed(seed); d = tempfile.mkdtemp(); p = P.Probe(os.path.join(d, "p.json"), "x"); un = P.install(Fake, p); m = Fake(); m.train(); dl = DataLoader(DS(same), batch_size=4, shuffle=True, drop_last=True)
    for _ in range(2):
        for b in dl:
            gk = K["aug0"][1] if mixed else K[first][1]
            m(cached_visual_tokens_raw=b[K[first][0]], cached_visual_global=b[gk], pixel_values=None)
            m(cached_visual_tokens_raw=b[K[second][0]], cached_visual_global=b[K[second][1]], pixel_values=None)
            if third:
                m(cached_visual_tokens_raw=b[K[second][0]], cached_visual_global=b[K[second][1]], pixel_values=None)
        m.eval(); m(cached_visual_tokens_raw=b[K["clean"][0]], cached_visual_global=b[K["clean"][1]]); m.train()
    p.dump(); un(); j = json.load(open(p.out)); shutil.rmtree(d); return j


def rng_after(wrapped):
    torch.manual_seed(3); un = P.install(Fake, P.Probe(os.devnull, "x")) if wrapped else None; seen = []
    for b in DataLoader(DS(), batch_size=4, shuffle=True, drop_last=True):
        seen.append(P.fp(b[K["clean"][1]]))
    if un:
        un()
    return seen, P.fp(torch.get_rng_state())


# Part 1
B = 4
v, c = run("clean"), run("aug0")
expect("V1 + control pass", all(S.probe_judge(v, c, B).values()), True)
expect("wrapper: same batches, same CPU RNG state as unwrapped", rng_after(True) == rng_after(False), True)
for name, a, b in (("V1 still reads aug0", run("aug0"), c), ("control reads clean", v, run("clean")), ("V1 second forward clean", run("clean", second="clean"), c), ("control second forward aug0", v, run("aug0", second="aug0")),
                   ("V1 third train forward", run("clean", third=True), c), ("different batch order", run("clean", seed=1), c), ("clean equals aug0 in the data", run("clean", same=True), run("aug0", same=True)),
                   ("V1 tokens clean but global aug0", run("clean", mixed=True), c)):
    j = S.probe_judge(a, b, B); expect(f"fault fails: {name} {[k for k, x in j.items() if not x][:2]}", all(j.values()), False)
bad = json.loads(json.dumps(v)); bad["rng_unchanged_by_probe"] = False; expect("fault fails: probe changed RNG", all(S.probe_judge(bad, c, B).values()), False)
bad = json.loads(json.dumps(v)); bad["revive_step_before_f1_f2_and_next_batch"] = [0, 1, 1]; expect("fault fails: one forward wrote no EMA", all(S.probe_judge(bad, c, B).values()), False)
expect("fault fails: wrong batch budget", all(S.probe_judge(v, c, B + 1).values()), False)

# Part 2: the real FNE-LEO outputs through the V1 summary. Hash-0 lines are added to temp copies only, so the verdict must equal the stored FNE one (same AP inputs).
tmp = tempfile.mkdtemp(); stored = json.load(open(os.path.join(FNE, "summary_fne_s42.json"))); FT = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15FNELEO_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSFNELEO_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSFNELEO_N9_s42"}
shutil.copytree(os.path.join(FNE, "out", "FNELEO"), os.path.join(tmp, "V1C")); PB = os.path.join(S.RA, "postbio", "decoding_BIOG"); SRN = S.SR.GROUPS; hs = {}
for g in S.GROUPS:
    ds, pre, e, _ = SRN[g]; src = os.path.join(PB, ds, f"{pre}_s42__{e}.json"); dst = os.path.join(tmp, "cur", f"{g}_s42.json"); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(src, dst)
    open(dst[:-5] + ".log", "w").write("[hash] PYTHONHASHSEED=0\n[postbio] mode BIOG: deployment forwards 9\n"); hs[g] = dst
    lp = os.path.join(tmp, "V1C", "decoding", f"{g}_s42.log"); t = open(lp).read(); open(lp, "w").write("[hash] PYTHONHASHSEED=0\n" + t)
S.OUT, S.TAG, S.CUR_HS0 = tmp, FT, hs; S.cell_rc0 = lambda t: True; S.run_dir = lambda t: None
for g in S.GROUPS:
    r = S.cell(g); expect(f"{g}: complete on real outputs", r["missing"], [])
    if not r["missing"]:
        expect(f"{g}: screen equals the stored FNE verdict", r["criteria"], stored[g]["criteria"])
        expect(f"{g}: advance false when the FNE gate was false, or pair/U-N say so", r["advance"]["pair down"], stored[g]["d"]["pair"] < stored[g]["c"]["pair"])
g = "nus_base"; lp = os.path.join(tmp, "V1C", "decoding", f"{g}_s42.log"); t = open(lp).read(); open(lp, "w").write(t.split("\n", 1)[1])
expect("fault INCOMPLETE: V1 decoder without the hash-0 line", any("hash-0" in x for x in S.cell(g)["missing"]), True); open(lp, "w").write(t)
sv = S.TAG[g]; S.TAG[g] = "wrong_tag"; expect("fault INCOMPLETE: scorer output from another run", len(S.cell(g)["missing"]) > 0, True); S.TAG[g] = sv
pm = os.path.join(tmp, "V1C", "mideval", f"{g}_s42.json"); j = json.load(open(pm)); o = j["eval_mAP_at_R"]; j["eval_mAP_at_R"] = float("nan"); json.dump(j, open(pm, "w"))
expect("fault INCOMPLETE: non-finite mAP", any("mAP" in x for x in S.cell(g)["missing"]), True); j["eval_mAP_at_R"] = o - 0.05; json.dump(j, open(pm, "w"))
r = S.cell(g); expect("fault FAIL: mAP lowered by .05 fails the screen", r["criteria"]["mAP delta >= -.008"], False); j["eval_mAP_at_R"] = o; json.dump(j, open(pm, "w"))
shutil.rmtree(tmp)
# Part 3: the exact-recipe gates on real run dirs: the FNE runs differ from their parents only in tag and paths, so check_cells must pass; an SGP smoke differs in proj_lr, so args_bad must name it.
S.run_dir = RUN_DIR; S.RR = S.RES; S.TAG = FT; S.cell_rc0 = lambda t: True
expect("check_cells on the real FNE run dirs", S.check_cells(), True)
sm = glob.glob("/data/yschoi/gdna_fixedh_route/result/*_td1_flickr_V6fK64apG0PSLR05SMK1_s42+*")[0]; pa = S.args_of(S.parent_dir("flickr25k_base"))
expect("args_bad names the only h change in a real smoke", sorted(S.args_bad(S.args_of(sm), pa, S.PATHS | {"stop_after_epoch", "eval_every"}, S.ONLY_NEW["flickr25k_base"])), ["proj_lr"])
a = S.args_of(sm); a["surprise_flag"] = "1"; expect("args_bad catches an unknown new flag", "parser additions" in S.args_bad(a, pa, S.PATHS | {"stop_after_epoch", "eval_every", "proj_lr"}, S.ONLY_NEW["flickr25k_base"]), True)
print(f"\n{'ALL EXPECTATIONS HELD' if not fails else 'FAILED: ' + str(fails)}"); sys.exit(1 if fails else 0)
