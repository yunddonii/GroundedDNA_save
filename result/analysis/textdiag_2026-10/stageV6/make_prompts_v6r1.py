"""Amendment S-1 (2026-10-21): the one allowed prompt revision, written as exact text replacements on the axes_v6 prompts.

Causes read from the round-0 pilot (eval_{nus,flickr,coco}.json): pose words for things that cannot act and the pose examples in the action
clause (G6), the COCO list repeating the primary kind / repeating kinds / exceeding 4 items, and the scene naming listed things (G3 COCO),
colour words in condition / scene and "background" in condition / scene (reported checks R3 / R4). Writes prompt_v6r1_{nus,flickr,coco}.txt
next to the round-0 files, which stay unchanged. Every replacement must match exactly once.
"""
import hashlib, os

HERE = os.path.dirname(os.path.abspath(__file__))
COND_OLD = 'Do not name any thing or place in this field.'
COND_NEW = ('Never write a color word here (write "clear sky", not "clear blue sky"). If the image shows only a plain or dark backdrop, describe '
            'only the light, for example "studio light" or "dim light". Do not name any thing or place in this field.')
LIST_OLD = ('written as plain nouns separated by commas, the largest first, at most 4 (if there are more, keep the 4 largest), for example '
            '"table, cup, fork", "car, traffic light", "person, frisbee". Name each kind once even when there are several of it. Include people as '
            '"person" when they are not the primary thing.')
LIST_NEW = ('written as plain nouns separated by commas, the largest first, at most 4 nouns: stop after the fourth, for example "table, cup, fork", '
            '"car, traffic light", "person, frisbee". Write each kind only once (write "person" once even when there are many people). Never include '
            'the kind of the primary thing again, even when several of it are visible. Include people as "person" when they are not the primary '
            'thing. Never write a color word here.')
AGENT = ('For a person or an animal, name what it is doing, for example walking, looking, talking, eating, playing, climbing or grazing; write '
         'standing, sitting or lying only when it is doing nothing else. Never write standing or sitting for a thing that cannot act (a tree, a '
         'building, a rock, a sign, furniture, food); give its state instead, for example "leaning", "towering", "lit", "open", "stacked", '
         '"sliced", "swaying".')
ACT = {
    "nus": [('"flowing fast", "flying", "floating", "standing upright", "lying flat", "moored", "parked", "reflected", "growing upward", "blooming".',
             '"flowing fast", "flying", "floating", "moored", "parked", "reflected", "growing upward", "blooming". ' + AGENT)],
    "flickr": [('for example "smiling", "posing", "sleeping", "running", "sitting still", "looking up", "jumping". For things that do not act, describe '
                'their state or motion, for example "parked", "floating", "flowing", "blooming", "standing upright".',
                'for example "smiling", "sleeping", "running", "looking up", "jumping". For things that do not act, describe their state or motion, '
                'for example "parked", "floating", "flowing", "blooming". ' + AGENT)],
    "coco": [('for example "swinging", "riding", "eating", "throwing", "skiing downhill", "sitting still", "parked". For things that do not act, '
              'describe their state, for example "parked", "lying flat", "standing upright", "hanging".',
              'for example "swinging", "riding", "eating", "throwing", "skiing downhill", "parked". For things that do not act, describe their state, '
              'for example "parked", "hanging", "open", "stacked". ' + AGENT)]}
SCENE_OLD = ('time of day, the light, or brightness words such as dark or bright in this field.')
SCENE_NEW = ('time of day, the light, or brightness words such as dark or bright in this field. Never write a color word or the word background '
             'here, and do not repeat anything already named in the other fields. If no place can be seen (a plain or dark backdrop, or a very '
             'close view), write exactly "plain backdrop".')


def main():
    for ds in ("nus", "flickr", "coco"):
        s = open(os.path.join(HERE, f"prompt_v6_{ds}.txt")).read()
        reps = [(SCENE_OLD, SCENE_NEW)] + ACT[ds] + ([(LIST_OLD, LIST_NEW)] if ds == "coco" else [(COND_OLD, COND_NEW)])
        for old, new in reps:
            assert s.count(old) == 1, (ds, old[:60], s.count(old))
            s = s.replace(old, new)
        open(os.path.join(HERE, f"prompt_v6r1_{ds}.txt"), "w").write(s)
        print(ds, hashlib.sha256(s.encode()).hexdigest(), len(s.split()), "words")


if __name__ == "__main__":
    main()
