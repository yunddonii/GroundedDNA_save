"""SR contract v2 section 3.2, step 2: manual curation of the opt_train candidates (word meaning only; no model output
exists or is read). Every candidate must be classified exactly once (asserted). Decisions were made from the candidate
lists and, for ambiguous -ing words, from their next-word contexts in opt_train captions (logged in CURATION_NOTES.md).

Writes lexicon_action.txt, lexicon_action_excluded.txt, lexicon_place.txt, lexicon_place_excluded.txt, lexicon_sha256.json.
Usage: curate_lexicons.py --cand_dir lexicon_build --out_dir .
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sr_text as T  # noqa: E402

# ---- action: exclude words that are not action verbs in these captions ------------------------------------------
ACTION_EXCLUDE = {
    "building": "noun (a building)",
    "being": "auxiliary of the passive (being held / pulled); no action content",
    "during": "preposition",
    "living": "noun modifier (living room)",
    "something": "noun",
    "thing": "noun",
    "parking": "noun modifier (parking lot / meter)",
    "swing": "base form, not an -ing participle; also a noun (on a swing)",
    "setting": "mostly noun (place / table setting)",
    "dining": "noun modifier (dining table / room)",
    "topping": "noun (pizza topping)",
    "containing": "stative relation (a plate containing food), not an action",
    "landing": "mostly noun modifier (landing gear / strip)",
    "including": "preposition",
    "painting": "mostly noun (painting of)",
    "clothing": "noun",
    "railing": "noun",
    "ceiling": "noun",
    "surrounding": "adjective / descriptive participle",
    "wedding": "noun",
    "gathering": "mostly noun (a gathering of)",
    "loading": "mostly noun modifier (loading platform / dock)",
    "frosting": "noun",
    "featuring": "descriptive participle (photo featuring)",
    "rolling": "half noun modifier (rolling suitcase / pin), half verb; ambiguous",
    "watering": "noun modifier (watering hole / can)",
    "missing": "adjective",
    "siting": "misspelling of sitting; not merged (no spelling map)",
}

# ---- place: keep only places / terrain / indoor spaces / floor-ground surfaces / sky-weather --------------------------
PLACE_KEEP_UNI = {
    "field", "street", "grass", "water", "room", "beach", "snow", "court", "road", "ground", "park", "track", "ocean",
    "sidewalk", "wall", "sky", "floor", "city", "kitchen", "bathroom", "station", "hill", "enclosure", "dirt",
    "intersection", "slope", "restaurant", "runway", "airport", "river", "zoo", "mountain", "house", "sand", "forest",
    "pasture", "bridge", "lake", "yard", "shore", "rain", "tarmac", "platform", "store", "sun", "market", "path", "town",
    "bedroom", "curb", "lawn", "dock", "pavement", "garden", "trail", "office", "sea", "carpet", "hillside",
}
PLACE_KEEP_BI = {
    "tenni court", "train track", "baseball field", "train station", "skate park", "street corner",
    "railroad track", "bus stop", "side walk",
}
FUNCTION = {"it", "to", "is", "a", "the", "are", "s", "for", "them", "him", "itself", "one", "another", "other", "next",
            "together", "way"}
POSITION = {"top", "front", "side", "middle", "back", "edge", "end", "foreground", "background", "distance", "center",
            "bottom", "corner", "area", "surface", "line", "direction", "view"}
ADJECTIVE = {"black", "white", "blue", "red", "wooden", "filled", "covered", "full", "surrounded", "fenced", "short",
             "wild", "plain"}
TIME_EVENT = {"day", "night", "time", "game", "event", "action", "motion"}
PEOPLE_BODY = {"hand", "mouth", "body", "face", "head", "arm", "lap", "people", "man", "woman", "person", "crowd",
               "group"}


def coco_category_forms():
    """Normalised COCO 80 category names, plus the head token of every multi-word name (e.g. table of dining table)."""
    import sr_data as D
    forms = set()
    for name in D.coco_category_names_alphabetical():
        toks = T.tokens(name)
        forms.add(" ".join(toks))
        forms.add(toks[-1])
    forms |= {"cellphone", "bike", "plane", "sofa"}          # single-token spellings / synonyms of category names
    return forms


def place_reason(c, cat_forms):
    if c in cat_forms:
        return "COCO category name, its normalised form or head token / synonym (object axis O)"
    if c in FUNCTION:
        return "function word"
    if c in POSITION:
        return "position / generic location word, not a specific place"
    if c in ADJECTIVE:
        return "adjective / participle"
    if c in TIME_EVENT:
        return "time / event, not a place (contract L = places, terrain, indoor spaces, ground surfaces, sky-weather)"
    if c in PEOPLE_BODY:
        return "person / body part"
    if " " in c:
        return "not a proper place bigram (adjective+noun, object, function words or covered by kept unigrams)"
    return "object, clothing, material or ambiguous word, not a place"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_cands(path):
    with open(path) as f:
        return [line.rstrip("\n").split("\t")[0] for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    act = read_cands(os.path.join(a.cand_dir, "candidates_action.tsv"))
    uni = read_cands(os.path.join(a.cand_dir, "candidates_place_unigram.tsv"))
    bi = read_cands(os.path.join(a.cand_dir, "candidates_place_bigram.tsv"))
    assert set(ACTION_EXCLUDE) <= set(act), sorted(set(ACTION_EXCLUDE) - set(act))
    assert PLACE_KEEP_UNI <= set(uni), sorted(PLACE_KEEP_UNI - set(uni))
    assert PLACE_KEEP_BI <= set(bi), sorted(PLACE_KEEP_BI - set(bi))
    cat = coco_category_forms()
    assert not (PLACE_KEEP_UNI & cat) and not (PLACE_KEEP_BI & cat), "a kept place word is a COCO category form"
    keep_act = sorted(c for c in act if c not in ACTION_EXCLUDE)
    keep_pl = sorted(PLACE_KEEP_UNI) + sorted(PLACE_KEEP_BI)
    excl_pl = [(c, place_reason(c, cat)) for c in uni + bi if c not in PLACE_KEEP_UNI and c not in PLACE_KEEP_BI]
    assert len(keep_act) + len(ACTION_EXCLUDE) == len(act)
    assert len(keep_pl) + len(excl_pl) == len(uni) + len(bi)
    out = {}
    files = {
        "lexicon_action.txt": "".join(f"{c}\n" for c in keep_act),
        "lexicon_action_excluded.txt": "".join(f"{c}\t{ACTION_EXCLUDE[c]}\n" for c in sorted(ACTION_EXCLUDE)),
        "lexicon_place.txt": "".join(f"{c}\n" for c in keep_pl),
        "lexicon_place_excluded.txt": "".join(f"{c}\t{r}\n" for c, r in sorted(excl_pl)),
    }
    for name, text in files.items():
        p = os.path.join(a.out_dir, name)
        with open(p, "w") as f:
            f.write(text)
        out[name] = sha(p)
    out["counts"] = {"action_kept": len(keep_act), "action_excluded": len(ACTION_EXCLUDE),
                     "place_unigram_kept": len(PLACE_KEEP_UNI), "place_bigram_kept": len(PLACE_KEEP_BI),
                     "place_excluded": len(excl_pl), "candidates": {"action": len(act), "uni": len(uni), "bi": len(bi)}}
    out["curate_lexicons_sha256"] = sha(os.path.abspath(__file__))
    out["candidates_meta_sha256"] = sha(os.path.join(a.cand_dir, "candidates_meta.json"))
    with open(os.path.join(a.out_dir, "lexicon_sha256.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
