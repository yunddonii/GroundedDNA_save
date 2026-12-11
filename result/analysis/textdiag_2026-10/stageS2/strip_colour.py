"""No-colour arm of S2 (amendment 4): the v3 captions with colour and material words removed by a deterministic rule.

Rule per field (all five fields): delete every colour name and colour/texture adjective (validate_pilot.COLOUR_ADJ plus
the colour names below), any hyphenated word containing one, and any material word (A3 colour/material list) standing in
front of the head noun; the head noun itself is never deleted; orphaned "and"/"or"/commas are tidied; "an" before a
consonant becomes "a". A phrase that would become empty is kept unchanged and counted.
Amendment 5 (2026-10-09, after the first full run failed its positive control): the protected head is `protected_head`,
not the scoring head rule. When the head chunk holds no word outside the stop and colour/texture lists (a colour or
texture homograph used as the noun: "orange" the fruit, "plain" the landform), the chunk's rightmost non-stop word is the
head and is kept. The scoring rule (validate_pilot.head_noun, used by a3_v2_s2 and colour_risk) is unchanged.
Positive controls (written to the report; the run fails unless they hold): no listed colour word remains outside a
protected head noun; the head noun is unchanged on >= 99 % of object/scene phrases; no field is empty.
Usage: strip_colour.py --inp V3_JSONL --out NOCOLOUR_JSONL --report REPORT.json
"""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
from a3_v2 import COLOUR, STOP, VERB_HINT  # noqa: E402
from validate_pilot import COLOUR_ADJ, PREP, front_modifiers, head_noun, words  # noqa: E402

PURE_COLOUR = set("""red orange yellow green blue purple pink brown black white gray grey beige tan cream ivory gold golden silver bronze navy
teal turquoise maroon olive violet magenta cyan amber crimson scarlet lavender khaki dark pale bright colorful colourful multicolored""".split())
ANYWHERE = COLOUR_ADJ | PURE_COLOUR
FIELDS = ["C_global", "C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
NOUN_FIELDS = ["C_primary_object", "C_secondary_object", "C_scene_type"]
TOK = re.compile(r"[A-Za-z][A-Za-z\-']*")
CONJ_BEFORE = re.compile(r"\b(and|or)\s+(?=(and|or|with|on|in|at|of|near|behind|beside|under|over|by|from|to)\b|[,.;]|$)", re.I)


def protected_head(s):
    """Head kept by the strip rule (amendment 5): the scoring head rule; or, when that finds no head, the LAST word of
    the head chunk (cut exactly as in validate_pilot.head_noun) if it is a colour/texture word -- a homograph used as the
    noun ("orange" the fruit, "grassy plain"). A colour word followed by a stop-list noun ("dark background", "black
    top") is not protected and is stripped as before."""
    h = head_noun(s)
    if h is not None:
        return h
    cut = []
    for w in words(s):
        content_seen = any(x not in STOP and x not in COLOUR_ADJ for x in cut)
        if cut and (w in PREP or (content_seen and (w in VERB_HINT or (w.endswith("ing") and len(w) > 4)))):
            break
        cut.append(w)
    if not cut or cut[-1] not in COLOUR_ADJ:
        return None
    return cut[-1]


def strip(s):
    h = protected_head(s); fm = front_modifiers(s); removed = []
    norm = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
    def drop(w):
        lw = w.lower()
        if h is not None and norm(lw) == h:
            return False
        if lw in ANYWHERE:
            return True
        if "-" in lw and any(p in ANYWHERE for p in lw.split("-")):
            return True
        return lw in fm and lw in COLOUR
    out, last = [], 0
    for m in TOK.finditer(s):
        if drop(m.group(0)):
            out.append(s[last:m.start()]); removed.append(m.group(0).lower()); last = m.end()
    out.append(s[last:]); t = "".join(out)
    t = re.sub(r"\s+", " ", t).strip()
    for _ in range(3):
        t = CONJ_BEFORE.sub("", t)
        t = re.sub(r"^(and|or)\s+", "", t, flags=re.I); t = re.sub(r"\s+(and|or)\s*$", "", t, flags=re.I)
        t = re.sub(r"\s+,", ",", t); t = re.sub(r",\s*,", ",", t); t = re.sub(r"^[,\s]+|[,\s]+$", "", t); t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\b([Aa])n\s+(?=[^aeiouAEIOU\W])", r"\1 ", t)
    return (t if t else s), removed, (not t)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--report", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    n_phr = n_changed = n_empty_kept = head_same = head_tot = left = 0; examples = []
    with open(a.out, "w") as f:
        for r in rows:
            c = dict(r.get("codebook_texts") or {}); new = {}; rem_all = {}
            for k in FIELDS:
                s = str(c.get(k, "") or "")
                t, rem, was_empty = strip(s)
                new[k] = t; n_phr += 1; n_changed += bool(rem); n_empty_kept += was_empty
                if rem:
                    rem_all[k] = rem
                if k in NOUN_FIELDS:
                    h0, h1 = protected_head(s), protected_head(t); head_tot += 1; head_same += (h0 == h1)
                hq = protected_head(t)
                left += any(w in ANYWHERE and w != hq for w in words(t))
                if rem and len(examples) < 12:
                    examples.append([s, t])
            r2 = dict(r); r2["codebook_texts"] = new; r2["colour_stripped"] = True; r2["removed_words"] = rem_all
            r2["prompt_version"] = str(r.get("prompt_version", "")) + "_nocolour"
            f.write(json.dumps(r2) + "\n")
    rep = {"rows": len(rows), "phrases": n_phr, "phrases_changed": n_changed, "share_changed": round(n_changed / max(1, n_phr), 4),
           "empty_after_strip_kept_original": n_empty_kept, "head_noun_unchanged_share": round(head_same / max(1, head_tot), 4),
           "phrases_with_listed_word_left": left, "examples": examples}
    rep["pass"] = rep["head_noun_unchanged_share"] >= .99 and left == 0
    json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "examples"}), "\n", "\n".join(f"  {x} -> {y}" for x, y in examples[:8]))
    if not rep["pass"]:
        raise SystemExit("positive controls FAILED")


if __name__ == "__main__":
    main()
