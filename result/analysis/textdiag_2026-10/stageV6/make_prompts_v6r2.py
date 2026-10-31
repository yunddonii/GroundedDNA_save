"""Amendment S-2 (2026-10-22, user decision): MS-COCO only — a person as the primary thing is named by age group and sex from a fixed
vocabulary plus exactly one appearance feature. Exact text replacement on prompt_v6r1_coco.txt (unchanged); writes prompt_v6r2_coco.txt.
"""
import hashlib, os

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = ('written as a noun phrase of 1 to 4 words: one concrete noun with at most two appearance words (age, size, clothing, or one color), for '
       'example "dog", "old stone bridge", "child in black clothes", "red sailboat". Do not say what it is doing, what it holds or where it is.')
NEW = ('written as a noun phrase of 1 to 5 words: one concrete noun with at most two appearance words (size, material, or one color), for '
       'example "dog", "old stone bridge", "red sailboat". If the primary thing is a person, name the age group and sex with exactly one of '
       'these nouns: baby, boy, girl, young man, young woman, man, woman, elderly man, elderly woman, and add exactly one appearance feature '
       '(the hair or one piece of clothing), for example "man with blond hair", "girl in red dress", "elderly woman in black coat". If the age '
       'or sex cannot be seen (far away, seen from behind, covered), write "person" with one appearance feature, for example "person in '
       'blue jacket". If several people are equally prominent, write "group of adults" or "group of children". Do not say what it is doing, '
       'what it holds or where it is.')


def main():
    s = open(os.path.join(HERE, "prompt_v6r1_coco.txt")).read()
    assert s.count(OLD) == 1, s.count(OLD)
    s = s.replace(OLD, NEW)
    open(os.path.join(HERE, "prompt_v6r2_coco.txt"), "w").write(s)
    print("coco", hashlib.sha256(s.encode()).hexdigest(), len(s.split()), "words")


if __name__ == "__main__":
    main()
