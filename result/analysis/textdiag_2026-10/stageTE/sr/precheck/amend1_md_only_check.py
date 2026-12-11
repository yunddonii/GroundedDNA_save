"""AMEND1 A2 check (2026-12-12): te_results.py differs from its pre-AMEND1 copy only inside md(), and inside md() only in the one
"retained" sentence. Method: parse both files; every top-level statement other than `def md` must have an identical ast.dump; for md(),
the ast.dump with every string constant blanked must be identical, and exactly one string constant (adjacent literals are joined by the parser) must
be replaced, by the same string with OLD_SEG -> NEW_SEG. Positive controls (in memory, files never written): a one-token change in choose(),
a change of another md() string and a changed constant outside md() must each be reported. Exit 0 only if the real pair passes AND every
control is caught.
Usage: python -I -B amend1_md_only_check.py"""
import ast
import collections
import hashlib
import os
import sys

B = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTE/sr"
PRE = os.path.join(B, "v1_preserved", "te_results_pre_amend1_0120d8d5.py")
NEW = os.path.join(B, "te_results.py")
OLD_SEG = ("'retained' means no neighbour satisfied the fixed acceptance rule on this round; it does not show a local optimum")
NEW_SEG = ("'retained' means no alternative window was selected; read each neighbour's status and the 'why' text (the reason can be "
           "that no neighbour was admissible, or that a tie-break input was missing). It does not show a local optimum")


class Blank(ast.NodeTransformer):
    def visit_Constant(self, n):
        return ast.copy_location(ast.Constant(value="") if isinstance(n.value, str) else n, n)


def strs(node):
    return collections.Counter(n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str))


def compare(src_pre, src_new):
    """Return a list of problems (empty = only the A2 sentence of md() changed)."""
    a, b = ast.parse(src_pre), ast.parse(src_new)
    prob = []
    if len(a.body) != len(b.body):
        return [f"top-level statement count {len(a.body)} != {len(b.body)}"]
    for x, y in zip(a.body, b.body):
        nx = getattr(x, "name", type(x).__name__)
        if isinstance(x, ast.FunctionDef) and x.name == "md" and isinstance(y, ast.FunctionDef) and y.name == "md":
            if ast.dump(Blank().visit(ast.parse(ast.unparse(x)))) != ast.dump(Blank().visit(ast.parse(ast.unparse(y)))):
                prob.append("md(): structure differs beyond string constants")
            sx, sy = strs(x), strs(y)
            removed, added = sx - sy, sy - sx
            ok = (sum(removed.values()) == 1 and sum(added.values()) == 1 and OLD_SEG in next(iter(removed))
                  and next(iter(added)) == next(iter(removed)).replace(OLD_SEG, NEW_SEG, 1))
            if not ok:
                prob.append(f"md(): string change is not exactly the A2 sentence (removed {list(removed)}, added {list(added)})")
        elif ast.dump(x) != ast.dump(y):
            prob.append(f"top-level {nx} differs")
    return prob


res = []


def expect(name, cond):
    res.append(bool(cond))
    print(("OK  " if cond else "BAD ") + name, flush=True)


pre, new = open(PRE).read(), open(NEW).read()
h = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
print(f"pre  {PRE} sha256 {h(pre)}\nnew  {NEW} sha256 {h(new)}")
p = compare(pre, new)
expect(f"R1 real pair: only the A2 sentence of md() changed; problems {p}", not p)
expect("R2 the real pair is not byte-identical (the edit is present)", pre != new)
n_top = len(ast.parse(new).body)
expect(f"R3 both files parse; {n_top} top-level statements each", n_top == len(ast.parse(pre).body))

m1 = new.replace("    lo = min(k.values())\n", "    lo = max(k.values())\n", 1)
expect("K1 control: min -> max in choose() is reported", m1 != new and any("choose" in x for x in compare(pre, m1)))
m2 = new.replace("Known rule limits: R1 is own-slot AP", "Known rule limits: R1 is the own-slot AP", 1)
expect("K2 control: another md() string changed is reported", m2 != new and any(x.startswith("md(): string") for x in compare(pre, m2)))
m3 = new.replace("w(\"\")\n    for ds in DS:\n        d = out[\"decision\"][ds]", "w(\" \")\n    for ds in DS:\n        d = out[\"decision\"][ds]", 1)
expect("K3 control: a second md() string (an empty line) changed is reported", m3 != new and any(x.startswith("md()") for x in compare(pre, m3)))
m4 = new.replace("def mean(xs):", "def mean(xs, _unused=None):", 1)
expect("K4 control: a signature change outside md() is reported", m4 != new and any("mean" in x for x in compare(pre, m4)))
print(f"[amend1-md-only] {sum(res)}/{len(res)} hold")
sys.exit(0 if all(res) else 1)
