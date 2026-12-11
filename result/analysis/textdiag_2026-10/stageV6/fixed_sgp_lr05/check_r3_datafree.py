"""Amendment r3 minimal data-free checks: a trailing NaN no longer slips past the gate; the selected seed's probe is in the membership check and must match the fixed target. Fixture = copies of stored A0 outputs in a temp dir; no model, no scorer."""
import copy, json, os, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.argv = ["x"]
import summarize_lr05 as T                                    # noqa: E402
fails = []; n = f"{T.G}_s{T.S}.json"
def chk(name, got, want):
    print(f"{'ok ' if got == want else 'BAD'} {name}: {got}")
    if got != want:
        fails.append(name)
tmp = tempfile.mkdtemp(prefix="r3chk_", dir=os.environ.get("R2CHK_TMP") or None); T.OUT = tmp
sd = json.load(open(os.path.join(T.RA, "postbio", "decoding_BIOG", "flickr25k", T.A0N))); sg = json.load(open(os.path.join(T.RA, "postbio", "BIOG", "cb2", T.A0N)))
AXK = T.AX
def probe(order="o", member="m"):
    return {"axes": {ax: {"order_sha256": order, "membership_sha256": member} for ax in AXK}}
def setup(hs=9, dec=None, gs=None, seedprobe=None, target=True):
    shutil.rmtree(tmp); os.makedirs(os.path.join(tmp, "diag", f"hs{hs}", "decoding")); os.makedirs(os.path.join(tmp, "A0", "near", "gstrat"))
    p = os.path.join(tmp, "diag", f"hs{hs}", "decoding", n); json.dump(dec if dec is not None else sd, open(p, "w")); open(p[:-5] + ".log", "w").write(f"[hash] PYTHONHASHSEED={hs}\n[postbio] mode BIOG: deployment forwards 79\n")
    json.dump(gs if gs is not None else sg, open(os.path.join(tmp, "A0", "near", "gstrat", n), "w"))
    for h in (0, 1, 6):
        json.dump(probe(order=f"o{h}"), open(os.path.join(tmp, "diag", f"vocab_probe_hs{h}.json"), "w"))
    if target:
        json.dump({ax: {"order_sha256": "o", "membership_sha256": "m"} for ax in AXK}, open(os.path.join(tmp, "diag", "restore_target.json"), "w"))
    if seedprobe != "missing":
        json.dump(seedprobe if seedprobe is not None else probe(), open(os.path.join(tmp, "diag", f"vocab_probe_hs{hs}.json"), "w"))
setup(); chk("control: equal fixture with a matching seed probe -> True", T.parity_diag(9), True); chk("match_target true", T.match_target(9), True)
nan = float("nan")
for lv in ("codon", "codeword"):
    d = copy.deepcopy(sd); d[lv]["own_slot"][3] = nan; setup(dec=d); chk(f"{lv} trailing NaN -> False", T.parity_diag(9), False)
    d = copy.deepcopy(sd); d[lv]["own_slot"][0] = nan; setup(dec=d); chk(f"{lv} leading NaN -> False", T.parity_diag(9), False)
g = copy.deepcopy(sg); g["codon"]["lexical"]["per_axis"][AXK[3]]["lift_own"] = nan; setup(gs=g); chk("gstrat trailing NaN -> False", T.parity_diag(9), False)
g = copy.deepcopy(sg); g["codon"]["lexical"]["S"]["value"] = nan; setup(gs=g); chk("gstrat S NaN -> False", T.parity_diag(9), False)
setup(seedprobe="missing"); chk("seed probe missing -> False", T.parity_diag(9), False); chk("match_target missing -> False", T.match_target(9), False)
setup(seedprobe=probe(member="other")); chk("seed membership differs -> False", T.parity_diag(9), False)
sp = probe(); sp["axes"][AXK[3]]["order_sha256"] = "x"; setup(seedprobe=sp); chk("seed order differs on one axis -> False", T.parity_diag(9), False); chk("match_target one axis off -> False", T.match_target(9), False)
setup(target=False); chk("target file missing -> False", T.parity_diag(9), False)
shutil.rmtree(tmp); print(f"checks failed: {len(fails)}", fails); sys.exit(1 if fails else 0)
