"""FIXED-FNE x lambda_text_hash_ntxent .025 commands (2026-11-04; PREREGISTRATION.md here). A1 = the A0 FNE Flickr command with the tag and
the one coefficient changed; B1 = the CURRENT Flickr command behind fne_entry.py --fne off --relation none with the same two changes."""
import os, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.dirname(HERE); TD = os.path.dirname(F)
A0 = shlex.split(open(os.path.join(F, "cmds", "td1_flickr_V6fK64apG0PSFNELEO_N9_s42.cmd")).read())
P0 = shlex.split(open(os.path.join(TD, "stageV6", "cmds_v6f", "td1_flickr_V6fK64apG0PS_N9_s42.cmd")).read())
TA, TB = "td1_flickr_V6fK64apG0PSFNELEOTH025_N9_s42", "td1_flickr_V6fK64apG0PSTH025_N9_s42"


def sub(tok, tag):
    out = list(tok); i = out.index("--tag"); out[i + 1] = tag
    j = out.index("--lambda_text_hash_ntxent"); assert out[j + 1] == "0.05", out[j + 1]; out[j + 1] = "0.025"
    assert out.count("--lambda_text_hash_ntxent") == 1 and out.count("--tag") == 1
    return out


A1 = sub(A0, TA)
assert P0[:2] == ["python", "train_siglip2.py"]
B1 = sub(["python", os.path.join(F, "fne_entry.py"), "--fne", "off", "--relation", "none", "--"] + P0[1:], TB)
# checks: token diffs
diffA = [(a, b) for a, b in zip(A0, A1) if a != b]; assert diffA == [("td1_flickr_V6fK64apG0PSFNELEO_N9_s42", TA), ("0.05", "0.025")], diffA
i0 = A0.index("train_siglip2.py"); i1 = B1.index("train_siglip2.py")
assert A1[i0 + 1:] == [TA if t == TB else t for t in B1[i1 + 1:]], "A1 and B1 trainer args differ beyond the tag"
assert A1[:i0] [:3] == ["python", os.path.join(F, "fne_entry.py"), "--fne"] and A1[3] == "on" and B1[3] == "off"
assert B1[i1 + 1:] == sub(P0, TB)[2:], "B1 trainer args != CURRENT parent args with tag + coefficient"
diffP = [(a, b) for a, b in zip(P0[2:], B1[i1 + 1:]) if a != b]; assert diffP == [("td1_flickr_V6fK64apG0PS_N9_s42", TB), ("0.05", "0.025")], diffP
for name, tok in ((TA, A1), (TB, B1)):
    open(os.path.join(HERE, "cmds", name + ".cmd"), "w").write(" ".join(tok) + "\n")
print("A1 vs A0:", diffA); print("B1 vs CURRENT parent (trainer args):", diffP); print("A1 vs B1 entry:", A1[:i0 + 1][2:6], "vs", B1[:i1 + 1][2:6])
