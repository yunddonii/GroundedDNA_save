# Lexicon curation notes (SR contract v2 section 3.2)

Curated from the opt_train candidate lists only (lexicon_build/, candidates_meta.json rows_source = opt_train,
9,000 images, 45,026 captions). No model code, extraction or score existed or was read. Decisions are encoded in
curate_lexicons.py (every candidate classified exactly once; asserted).

Rules applied by meaning:
- Action: keep words used as verbs in these captions (light verbs such as going / getting / having kept: they are
  verbs). Exclude nouns, noun modifiers, prepositions, the passive auxiliary "being", descriptive / stative participles
  and one misspelling. The contract's literal wording lists nouns as the exclusion example; excluding prepositions,
  the auxiliary and descriptive participles is my reading of "action word" and is reported as a clarification.
- Place: keep places, terrain, indoor spaces, floor / ground surfaces, sky-weather. Exclude COCO category names, their
  normalised forms, the head token of multi-word category names (table, light, sign, phone, ball, glass, hydrant, ...)
  and four single-token synonyms (cellphone, bike, plane, sofa); function, position, adjective, time / event, person /
  body words; objects and ambiguous words. Bigrams are kept only for compound place names whose head unigram alone is
  ambiguous or a different place type (tennis court -> "tenni court" after the plural rule, train / railroad track,
  baseball field, train station, skate park, street corner, bus stop, side walk). "parking lot" cannot be a candidate:
  "parking" is an -ing stop token in the generation rule.

Evidence for ambiguous -ing words (next-word counts in opt_train captions, top 6):
- setting: <END> 41, with 17, on 15, up 9 -> mostly noun (place setting) -> excluded
- parking: lot 159, meter 113 -> noun modifier -> excluded
- living: room 515 -> excluded; dining: table 53, room 34 -> excluded
- painting: of 28, <END> 13 -> noun -> excluded; topping: <END> 37, on 27 -> noun -> excluded
- swing: at 61, <END> 26 (base form verb / noun) -> excluded (not an -ing form)
- containing: a 23 (a plate containing ...) -> stative -> excluded
- landing: gear 12, strip 11 vs on 13 -> mostly noun modifier -> excluded
- watering: hole 13, can 9 -> excluded; loading: platform 7, area 3, dock 2 -> excluded
- rolling: suitcase 6, pin 2 vs down / in / through / on 8 -> ambiguous -> excluded
- gathering: <END> 9, of 8 -> noun -> excluded
- being: held 24, pulled 21, flown 17 -> passive auxiliary -> excluded
- surrounding / featuring / missing -> descriptive -> excluded
- kept as verbs: boarding (in 9, a 8, down 6), serving (a 6, plate 5), going (down 120), coming (down 36),
  having (a 40, fun 14), leading (to 11, a 10), racing (down 8), facing (a 12, each 10), overlooking (a 23),
  displaying (a 10), sticking (out 37), passing (by 34), working (on 50), making (a 52)

Written 2026-11-25 01:41:46 KST
