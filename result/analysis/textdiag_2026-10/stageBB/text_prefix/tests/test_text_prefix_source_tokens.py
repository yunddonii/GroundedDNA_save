"""(2026-11-25, stage BB D-b; audit_BB_Db_design_builderprep B1 / B2) T0 of the text-prefix builder on synthetic data: caption strings,
the has_text rule, source-cache checks (each misalignment has its own targeted fixture) and token checks. No model, no real data."""
import json, os, sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tp_fixtures as FX  # noqa: E402

B = FX.builder()


def test_caption_strings_follow_build_v6_cache_exactly():
    cap = {"a": {"x": " two  words ", "y": None}, "b": {"x": "w"}}
    assert B.caption_strings(["a", "b", "c"], cap, ["x", "y"]) == [" two  words ", "", "w", "", "", ""]   # unstripped; missing / None -> ''


def test_has_text_rule():
    cap = {"a": {"x": "w", "y": "v"}, "b": {"x": "w", "y": "  "}, "p": {"x": "w", "y": "v"}}
    assert B.has_text_rule(["a", "b", "p", "z"], cap, {"p"}, ["x", "y"]).tolist() == [True, False, False, False]


def test_good_source_has_no_problem(tmp_path):
    src, _ = FX.fake_tree(tmp_path)
    info, P = B.check_source(src)
    assert P == [] and info["n"] == 4 and info["fields"] == FX.FIELDS


def _problems(tmp_path, mutate):
    src, donor = FX.fake_tree(tmp_path); mutate(src, donor); return B.check_source(src)[1]


@pytest.mark.parametrize("name,mutate,needle", [
    ("slot order swapped", lambda s, d: json.dump({"slots": ["PLACEHOLDER_ZEROS"] + FX.FIELDS[::-1]}, open(os.path.join(s, "SLOT_MAP.json"), "w")), "SLOT_MAP"),
    ("slot 0 not the placeholder", lambda s, d: (json.dump({"slots": ["C_global"] + FX.FIELDS}, open(os.path.join(s, "SLOT_MAP.json"), "w")),
                                                 FX.set_meta(s, text_part_slot_map=["C_global"] + FX.FIELDS)), "PLACEHOLDER_ZEROS"),
    ("row shift", lambda s, d: json.dump(json.load(open(os.path.join(d, "image_ids.json")))[1:5], open(os.path.join(s, "image_ids.json"), "w")), "alignment"),
    ("text_part one value differs", lambda s, d: (lambda a: (a.__setitem__((2, 3, 7), a[2, 3, 7] + 1), np.save(os.path.join(s, "text_part.f16.npy"), a)))(
        np.load(os.path.join(s, "text_part.f16.npy"))), "bit for bit"),
    ("text_part rows shifted", lambda s, d: np.save(os.path.join(s, "text_part.f16.npy"), np.load(os.path.join(d, "text_part.f16.npy"))[1:5]), "bit for bit"),
    ("caption file changed", lambda s, d: FX.set_meta(s, captions_sha256="0" * 64), "caption"),
    ("donor meta changed", lambda s, d: FX.set_meta(s, donor_meta_sha256="0" * 64), "donor meta"),
    # only the donor changes, so the source still agrees with the caption rule and ONLY the donor comparison can name it
    # (battery run 2: the earlier fixture changed the source and was also caught by the rule check, so the donor check went untested)
    ("has_text differs from donor", lambda s, d: np.save(os.path.join(d, "has_text.bool.npy"), np.array([True, False, True, True, True, True])),
     "donor has_text"),
    ("tokenizer contract differs", lambda s, d: FX.set_meta(s, text_encoder={"max_length": 77, "padding": "max_length", "features": "get_text_features"}), "max_length"),
    ("visual prefix not passed", lambda s, d: FX.set_meta(s, positive_controls_pass=False), "visual prefix"),
    ("N differs", lambda s, d: FX.set_meta(s, N=5), "meta N"),
])
def test_each_source_misalignment_is_named(tmp_path, name, mutate, needle):
    P = _problems(tmp_path, mutate)
    assert any(needle in p for p in P), (name, P)


def test_column0_nonzero_is_refused(tmp_path):
    src, donor = FX.fake_tree(tmp_path)
    for d in (src, donor):                                          # the same change in both, so only the column-0 rule can catch it
        a = np.load(os.path.join(d, "text_part.f16.npy")); a[0, 0, 0] = 1; np.save(os.path.join(d, "text_part.f16.npy"), a)
    assert any("column 0" in p for p in B.check_source(src)[1])


def test_has_text_rule_disagreement_is_refused(tmp_path):
    src, donor = FX.fake_tree(tmp_path)
    capf = os.path.join(donor, "captions_axes_v6r1.jsonl"); rows = [json.loads(l) for l in open(capf)]
    rows[1]["codebook_texts"]["C_action"] = "   "; open(capf, "w").write("".join(json.dumps(r) + "\n" for r in rows))   # hard link: src sees it
    FX.set_meta(src, captions_sha256=FX.sha(capf))
    assert any("build_v6_cache rule" in p for p in B.check_source(src)[1])


# ---------------------------------------------------------------- tokens

def test_good_tokens_pass():
    ids, att, raw = FX.tokens([0, 3, 7, 13])
    c, ok, eos, st = B.token_checks(ids, att, raw)
    assert ok and all(c.values()) and eos.tolist() == [1, 4, 8, 14] and st["eos_max"] == 14
    assert np.array_equal(B.reconstruct_mask(eos), att[:, :16].astype(bool))


def _flag(ids, att, raw):
    c, ok, _, _ = B.token_checks(ids, att, raw); return ok, {k for k, v in c.items() if not v}


def test_eos_at_or_beyond_storage_length_fails():
    ok, bad = _flag(*FX.tokens([3, 14]))                            # eos = 15 < 16 passes
    assert ok
    ok, bad = _flag(*FX.tokens([3, 15]))                            # eos = 16
    assert not ok and bad == {"eos_lt_store"}


def test_wrong_bos_fails():
    ids, att, raw = FX.tokens([3, 4]); ids[1, 0] = 5
    ok, bad = _flag(ids, att, raw); assert not ok and bad == {"bos_first"}


def test_early_endoftext_breaks_the_eos_identities():
    ids, att, raw = FX.tokens([5, 4]); ids[0, 2] = 49407           # a second <|endoftext|> before the mask end
    ok, bad = _flag(ids, att, raw); assert not ok and {"eos_eq_argmax_ids", "eos_eq_first_eos"} <= bad


def test_non_contiguous_mask_fails():
    ids, att, raw = FX.tokens([5, 4]); att[0, 3] = 0; att[0, 7] = 1  # same sum, a hole
    ok, bad = _flag(ids, att, raw); assert not ok and "mask_contiguous" in bad


def test_token_at_eos_not_endoftext_fails():
    ids, att, raw = FX.tokens([5, 4]); ids[1, 5] = 1234            # eos(mask) = 5 points at a content token
    ok, bad = _flag(ids, att, raw); assert not ok and "token_at_eos_is_eos" in bad


def test_truncated_caption_fails():
    ids, att, raw = FX.tokens([5, 4]); raw[0] = 70
    ok, bad = _flag(ids, att, raw); assert not ok and bad == {"not_truncated"}


def test_wrong_length_fails():
    ids, att, raw = FX.tokens([5, 4], L=77)
    ok, bad = _flag(ids, att, raw); assert not ok and "shape" in bad
