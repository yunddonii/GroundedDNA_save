"""SR contract v2 section 3.2: shared caption text rules (tokenisation, plural normalisation, phrase candidates, matching).

Pure functions, no I/O. Used by build_lexicons.py (candidates from opt_train captions only) and sr_axes.py (image matching).
"""
import re

TOKEN_RE = re.compile(r"[a-z]+")

PREPOSITIONS = ("in", "on", "at", "near", "by", "along", "inside", "outside", "under", "over", "across", "through",
                "beside", "behind")
DETERMINERS = ("a", "an", "the", "some", "his", "her", "their", "its")
STOP_WORDS = frozenset(PREPOSITIONS) | {"and", "or", "with", "of", "that", "while", "as"}
MAX_PHRASE = 3
ACTION_MIN_LEN = 5
MIN_IMAGES = 20
CONSENSUS = 2


def normalise(tok: str) -> str:
    """Plural rule of the contract, applied identically to lexicon building and matching."""
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    for suf in ("ches", "shes", "sses", "xes", "zes"):
        if tok.endswith(suf):
            return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
        return tok[:-1]
    return tok


def tokens(caption: str):
    """Lower-case, split on [a-z]+, normalise every token."""
    return [normalise(t) for t in TOKEN_RE.findall(caption.lower())]


def is_ing(tok: str) -> bool:
    return tok.endswith("ing") and len(tok) >= ACTION_MIN_LEN


def action_candidates(toks):
    """Set of -ing tokens (length >= 5) in one caption."""
    return {t for t in toks if is_ing(t)}


def place_candidates(toks):
    """Contract 3.2 place candidate generation for one caption: preposition [determiner] then the longest run of up to
    MAX_PHRASE tokens that stops at a stop word, an -ing token or the caption end; emits the run's last token (unigram)
    and last two tokens (bigram, as 'a b') when the run has >= 2 tokens."""
    uni, bi = set(), set()
    n = len(toks)
    for i, t in enumerate(toks):
        if t not in PREPOSITIONS:
            continue
        j = i + 1
        if j < n and toks[j] in DETERMINERS:
            j += 1
        run = []
        while j < n and len(run) < MAX_PHRASE:
            w = toks[j]
            if w in STOP_WORDS or is_ing(w):
                break
            run.append(w)
            j += 1
        if run:
            uni.add(run[-1])
            if len(run) >= 2:
                bi.add(run[-2] + " " + run[-1])
    return uni, bi


def match_action(toks, lexicon):
    """Action elements in one caption: token equality with the lexicon."""
    return {t for t in toks if t in lexicon}


def match_place(toks, unigrams, bigrams):
    """Place elements in one caption: left-to-right scan, bigram first (consumes two tokens), else unigram.
    Applies at every position (not only after a preposition)."""
    out = set()
    i, n = 0, len(toks)
    while i < n:
        if i + 1 < n and (toks[i] + " " + toks[i + 1]) in bigrams:
            out.add(toks[i] + " " + toks[i + 1])
            i += 2
            continue
        if toks[i] in unigrams:
            out.add(toks[i])
        i += 1
    return out


def consensus(per_caption_sets, k=CONSENSUS):
    """Elements present in >= k of an image's captions."""
    cnt = {}
    for s in per_caption_sets:
        for e in s:
            cnt[e] = cnt.get(e, 0) + 1
    return {e for e, c in cnt.items() if c >= k}
