"""Amendment S-3 (2026-10-22, user decision "C1 C2 함께 비교"): MS-COCO slot 2 redesigned as ONE object instead of the list (addendum P: the list
content is scene evidence, its sharing split between slot 2 and the scene slot). Exact replacements on prompt_v6r2_coco.txt (unchanged; the r2
person rule for the primary is kept):
  r3a (C1) C_other_object: the largest other countable kind (one noun / 1-3 words), "person" for other people, part of the primary if none;
  r3b (C2) C_used_object: the object the primary holds / uses / rides / eats / plays with / carries (clothing excluded); otherwise EXACTLY the
           C1 rule, so the two prompts differ only by the interaction rule.
Writes prompt_v6r3a_coco.txt and prompt_v6r3b_coco.txt.
"""
import hashlib, os

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = None  # the r2 C_other_things clause, located by its first and last sentence
FALLBACK = ('the largest other countable object, person or animal that is clearly visible and is not of the same kind as the primary thing, '
            'written as one noun or a short noun phrase of 1 to 3 words without color words, for example "table", "traffic light", "person", '
            '"frisbee". Write "person" for any other person. Never name surfaces or spread-out stuff such as sky, clouds, grass, trees as a group, '
            'water, snow, sand, road, floor, walls or a field. If no other countable thing is visible, name one part of the primary thing, for '
            'example "wheels" or "tail".')
C1 = '- "C_other_object": ' + FALLBACK
C2 = ('- "C_used_object": the object the primary thing is holding, using, riding, eating, playing with or carrying, written as one noun or a '
      'short noun phrase of 1 to 3 words without color words, for example "frisbee", "skateboard", "horse", "pizza", "laptop", "umbrella"; '
      'clothing worn by the primary thing does not count. If the primary thing is not holding, using, riding, eating, playing with or carrying '
      'anything, name instead ' + FALLBACK)


def main():
    s = open(os.path.join(HERE, "prompt_v6r2_coco.txt")).read()
    i = s.index('- "C_other_things":'); j = s.index("\n", i)
    old = s[i:j]; assert old.endswith('"wheels" or "tail".'), old[-60:]
    assert s.count('"C_other_things": ""') == 1
    for tag, clause, field in (("r3a", C1, "C_other_object"), ("r3b", C2, "C_used_object")):
        t = s[:i] + clause + s[j:]
        t = t.replace('"C_other_things": ""', f'"{field}": ""')
        assert "C_other_things" not in t and t.count(f'"{field}"') == 2
        open(os.path.join(HERE, f"prompt_v6{tag}_coco.txt"), "w").write(t)
        print(tag, field, hashlib.sha256(t.encode()).hexdigest(), len(t.split()), "words")


if __name__ == "__main__":
    main()
