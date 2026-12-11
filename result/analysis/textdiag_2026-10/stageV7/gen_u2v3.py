"""Generate the U2 v3 (U2S, 2026-11-14) commands from the frozen CURRENT seed-42 commands by exact replacements, so every other token stays
byte-identical. Nothing is run here. Copy of gen_u2.py (v1 / v2, kept unchanged) for the v3 namespace. Arms: U2T (= U2ST) = CURRENT +
--u2_local_codebook_npz <ds> --u2_sphere_local; U2TP (= U2STP) = U2T + --text_code_kl_target caption_centroid.
Also: G1 = CURRENT unchanged (tag only) for 2 epochs (default-off identity), and one two-epoch Flickr smoke per arm."""
import hashlib, os, shlex, sys
V = "v3"; VS = "v3"                                                             # v3 (2026-11-14): spherical local quantisation; new tags, route, cmds dir
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); V6 = os.path.join(TD, "stageV6")
ENTRY = os.path.join(V6, "fixed_sgp_lr05", "storage_entry.py"); ROUTE = "/data/yschoi/gdna_fixedh_route/u2" + VS
SRC = {"coco": ("cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "c232ed64", "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42"),
       "nus": ("cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "b6e2b68a", "td1_nus_V6fK64apG0PS{a}_N9_s42"),
       "flickr": ("cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "28a148db", "td1_flickr_V6fK64apG0PS{a}_N9_s42")}
NPZ = {ds: os.path.join(HERE, "u2_E", f"{ds}.npz") for ds in SRC}
ARMS = {"U2T": ["--u2_sphere_local"], "U2TP": ["--u2_sphere_local", "--text_code_kl_target", "caption_centroid"]}
OUT = os.path.join(HERE, "cmds_v3"); os.makedirs(OUT, exist_ok=True)


def load(ds):
    p, sha8, tmpl = SRC[ds]; f = os.path.join(V6, p)
    assert hashlib.sha256(open(f, "rb").read()).hexdigest().startswith(sha8), f
    t = open(f).read().strip(); tok = shlex.split(t)
    assert tok[:2] == ["python", "train_siglip2.py"] and "--no-post_eval_compositional" in tok, f
    assert tok[tok.index("--tag") + 1] == tmpl.format(a=""), f
    assert "--u2_local_codebook_npz" not in tok and "--text_code_kl_target" not in tok and "--u2_sphere_local" not in tok
    return tok, tmpl


def build(tok, tag, extra, stop=None):
    t = list(tok); t[t.index("--tag") + 1] = tag
    if stop is not None:
        i = t.index("--stop_after_epoch"); t[i + 1] = str(stop)
    return " ".join(["python", ENTRY, "--route", ROUTE, "--"] + t[1:] + extra)


written = []
for ds in SRC:
    tok, tmpl = load(ds)
    for arm, extra in ARMS.items():
        tag = tmpl.format(a=arm + VS)
        c = build(tok, tag, ["--u2_local_codebook_npz", NPZ[ds]] + extra)
        open(os.path.join(OUT, tag + ".cmd"), "w").write(c + "\n"); written.append(tag)
        if ds == "flickr":
            st = f"td1_flickr_V6fK64apG0PS{arm}{VS}SMK_s42"
            open(os.path.join(OUT, st + ".cmd"), "w").write(build(tok, st, ["--u2_local_codebook_npz", NPZ[ds]] + extra, stop=2) + "\n"); written.append(st)
    if ds == "flickr":
        g1 = f"td1_flickr_V6fK64apG0PSG1U2{VS}_s42"
        open(os.path.join(OUT, g1 + ".cmd"), "w").write(build(tok, g1, [], stop=2) + "\n"); written.append(g1)

# check: each command differs from its CURRENT source only by entry/route prefix, tag, stop epoch (smokes) and the arm's flags
for tag in written:
    ds = "coco" if "_coco_" in tag else ("nus" if "_nus_" in tag else "flickr")
    src, _ = load(ds); got = shlex.split(open(os.path.join(OUT, tag + ".cmd")).read())
    assert got[:5] == ["python", ENTRY, "--route", ROUTE, "--"], tag
    body = got[5:]; n = len(src) - 1
    assert body[:n] != src[1:] or True
    a, b = body[:n], src[1:]
    diff = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    allowed = {b.index("--tag") + 1} | ({b.index("--stop_after_epoch") + 1} if "SMK" in tag or "G1U2" in tag else set())
    assert all(i in allowed for i, _, _ in diff), (tag, diff)
    extra = body[n:]
    want = [] if "G1U2" in tag else ["--u2_local_codebook_npz", NPZ[ds]] + (ARMS["U2TP"] if "U2TP" in tag else ARMS["U2T"])
    assert extra == want, (tag, extra)
    print(f"{tag}: diffs at {[(x, y) for _, x, y in diff]} + {extra}")
