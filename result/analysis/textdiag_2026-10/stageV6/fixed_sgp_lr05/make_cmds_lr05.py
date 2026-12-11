"""FIXED-SGP x proj_lr .0005 commands (2026-11-05; PREREGISTRATION.md here). Parent commands + storage entry prefix + new tag + --proj_lr 0.0005. Asserted diffs."""
import os, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.dirname(HERE); ROUTE = "/data/yschoi/gdna_fixedh_route"
B0 = shlex.split(open(os.path.join(V, "cmds_v6f", "td1_flickr_V6fK64apG0PS_N9_s42.cmd")).read())
A0 = shlex.split(open(os.path.join(V, "cmds_cb2", "td1_flickr_V6fK64apG0PSAe15LA02KN_N9_s42.cmd")).read())
TB, TA = "td1_flickr_V6fK64apG0PSLR05_N9_s42", "td1_flickr_V6fK64apG0PSAe15LA02KNLR05_N9_s42"
SGP = {"--routing_space": "clip_dense", "--sinkhorn_epsilon_init": "0.15", "--sinkhorn_epsilon_final": "0.015", "--sinkhorn_lambda_a": "0.02", "--text_code_kl_path": "notext"}


def parse(t):
    d = {}; i = 0
    while i < len(t):
        if i + 1 < len(t) and not t[i + 1].startswith("--"):
            d[t[i]] = t[i + 1]; i += 2
        else:
            d[t[i]] = True; i += 1
    return d


def build(tok, tag, stop=None):
    assert tok[:2] == ["python", "train_siglip2.py"] and "--proj_lr" not in tok and "-lr3" not in tok and "--text_adapter_lr" not in tok
    t = list(tok[2:]); i = t.index("--tag"); t[i + 1] = tag
    if stop is not None:
        j = t.index("--stop_after_epoch"); t[j + 1] = str(stop)
    return ["python", os.path.join(HERE, "storage_entry.py"), "--route", ROUTE, "--", "train_siglip2.py"] + t + ["--proj_lr", "0.0005"]


B1, A1 = build(B0, TB), build(A0, TA)
n = len(["python", os.path.join(HERE, "storage_entry.py"), "--route", ROUTE, "--", "train_siglip2.py"])
pb, pa = parse(B1[n:]), parse(A1[n:]); p0b, p0a = parse(B0[2:]), parse(A0[2:])
db = {k: (p0b.get(k), pb.get(k)) for k in set(p0b) | set(pb) if p0b.get(k) != pb.get(k)}; da = {k: (p0a.get(k), pa.get(k)) for k in set(p0a) | set(pa) if p0a.get(k) != pa.get(k)}
assert set(db) == {"--tag", "--proj_lr"} and db["--proj_lr"] == (None, "0.0005"), db
assert set(da) == {"--tag", "--proj_lr"} and da["--proj_lr"] == (None, "0.0005"), da
dab = {k: (pb.get(k), pa.get(k)) for k in set(pa) | set(pb) if pa.get(k) != pb.get(k)}; assert set(dab) == set(SGP) | {"--tag"}, dab
assert all(pa[k] == v for k, v in SGP.items()), "A1 SGP values"
for name, tok in ((TB, B1), (TA, A1)):
    open(os.path.join(HERE, "cmds", name + ".cmd"), "w").write(" ".join(tok) + "\n")
open(os.path.join(HERE, "cmds", "td1_flickr_V6fK64apG0PSLR05SMK1_s42.cmd"), "w").write(" ".join(build(B0, "td1_flickr_V6fK64apG0PSLR05SMK1_s42", stop=1) + ["--eval_every", "1"]) + "\n")
print("B1 vs B0:", db); print("A1 vs A0:", da); print("A1 vs B1:", dict(sorted(dab.items())))
