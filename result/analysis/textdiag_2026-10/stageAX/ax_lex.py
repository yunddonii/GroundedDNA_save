"""stageAX: hand-written lexicons + rule-based tagger for caption content types (CPU only, no nltk / spacy).

Every list below was written by hand for this analysis (2026-12-02). Rules are deliberately simple and their
limits are stated next to each rule. Nothing here is a mined vocabulary and nothing is meant as prompt text.

Known limits (apply to every number computed with this module):
  * No POS tagger. A word is a noun / verb / attribute only if it is in a hand list (or matches a stated rule).
    Out-of-list nouns are invisible (coverage is reported by the scripts as the unclassified-word residual).
  * Plural / inflection stripping is lexicon-driven: a suffix is removed only if the result is a listed word.
  * Ambiguous words get one fixed reading with a local-context rule (e.g. 'orange' = colour only before a noun).
  * A word is assigned to ONE content type, except where noted (see PLACE vs STUFF).
"""
import re

# ---------------------------------------------------------------- tokenisation
MWE = [  # multiword expressions merged into one token before lookup (longest first at use time)
    "in front of", "on top of", "in the middle of", "next to", "close to", "out of", "on the side of",
    "black and white", "living room", "dining room", "dining table", "hot dog", "hot dogs", "fire hydrant",
    "stop sign", "parking meter", "parking meters", "traffic light", "traffic lights", "teddy bear", "teddy bears",
    "tennis racket", "tennis racquet", "baseball bat", "baseball glove", "baseball mitt", "cell phone",
    "cell phones", "wine glass", "wine glasses", "hair dryer", "hair drier", "blow dryer", "parking lot",
    "city street", "train station", "train tracks", "railroad tracks", "bus stop", "tennis court",
    "baseball field", "baseball diamond", "ice cream", "fire truck", "street sign", "street light",
    "street lights", "stuffed animal", "stuffed animals", "computer mouse", "remote control", "video game",
    "soccer ball", "tennis ball", "skate park", "ski slope", "sports ball", "polar bear", "brown bear",
    "double decker", "double-decker", "stop light", "palm tree", "palm trees", "close up", "close-up",
    "potted plant", "toilet paper", "cutting board", "frisbee golf", "coffee table", "night stand",
    "light pole", "sail boat", "motor cycle", "air plane", "jet liner", "train car", "bath tub",
    "shower curtain", "home plate", "pitcher's mound", "wii remote", "game controller", "laptop computer",
    "desktop computer", "computer monitor", "cutting board", "kitchen counter", "picnic table",
]
MWE_SORTED = sorted(set(MWE), key=lambda s: -len(s))
_MWE_RE = re.compile(r"\b(" + "|".join(re.escape(m) for m in MWE_SORTED) + r")\b")
_TOK_RE = re.compile(r"[a-z]+(?:_[a-z]+)*|\d+")


def tokenize(text):
    """lower-case, 't-shirt'->'tshirt', merge MWEs (spaces/hyphens -> '_'), split on non-letters; digits kept."""
    t = text.lower().replace("t-shirt", "tshirt").replace("t shirt", "tshirt").replace("’", "'")
    t = re.sub(r"'s\b", "", t)
    t = t.replace("-", " ")
    t = _MWE_RE.sub(lambda m: m.group(1).replace(" ", "_").replace("-", "_").replace("'", ""), t)
    return _TOK_RE.findall(t)


# ---------------------------------------------------------------- function words (excluded from 'content words')
FUNCTION = set("""
a an the this that these those there here it its it's they them their theirs he him his she her hers we us our
you your i me my mine who whom whose which what where when while why how than then so as if because though
and or but nor not no yes also just only very too quite rather really almost about around
is are was were be been being am has have had having do does did done doing will would can could may might must
shall should of to for from by with without within at on in into onto upon over under off out up down
some any each every all both either neither other another such same own one ones
something someone somebody anything anyone nothing everything everyone thing things
of_ next_to in_front_of on_top_of in_the_middle_of close_to out_of on_the_side_of
lot lots kind kinds sort type types way part parts side top bottom front back middle end
piece pieces items item number half together different ready like well away alone still nearby after before time
single whole upside partially visible appears see various during others many very much more most another
""".split())

# ---------------------------------------------------------------- objects (countable things), canonical class -> forms
# super-category: person | animal | vehicle | outdoor | sports | kitchen | food | furniture | appliance | electronic
#                 | indoor | plant | structure
OBJ = {
    # person (age / gender handled separately below)
    ("person", "person"): "person people man men woman women boy boys girl girls child children kid kids guy guys "
                          "lady ladies gentleman gentlemen player players skier skiers snowboarder snowboarders "
                          "surfer surfers skateboarder skateboarders skater skaters rider riders baby babies toddler "
                          "toddlers infant adult adults teenager teenagers teen teens youngster family families "
                          "batter batters pitcher catcher umpire chef chefs cook cooks officer officers policeman "
                          "policemen cop cops soldier soldiers worker workers student students tourist tourists "
                          "pedestrian pedestrians spectator spectators fan fans athlete athletes biker bikers cyclist "
                          "cyclists bicyclist motorcyclist motorcyclists driver drivers passenger passengers friend "
                          "friends individual individuals mother father dad mom daughter son bride groom team teams "
                          "cowboy owner vendor vendors customer customers fisherman crowd crowds audience brother "
                          "sister husband wife grandmother grandfather grandma grandpa jockey skiers male female males "
                          "females player's tennis_player baseball_player",
    # animals
    ("animal", "dog"): "dog dogs puppy puppies pup",
    ("animal", "cat"): "cat cats kitten kittens kitty",
    ("animal", "horse"): "horse horses pony ponies",
    ("animal", "sheep"): "sheep lamb lambs ram goat goats",
    ("animal", "cow"): "cow cows cattle bull bulls calf calves ox oxen steer",
    ("animal", "elephant"): "elephant elephants",
    ("animal", "bear"): "bear bears polar_bear brown_bear",
    ("animal", "zebra"): "zebra zebras",
    ("animal", "giraffe"): "giraffe giraffes",
    ("animal", "bird"): "bird birds pigeon pigeons seagull seagulls gull gulls duck ducks goose geese swan swans parrot "
                        "parrots owl owls hen rooster eagle hawk crow crows sparrow flamingo pelican",
    ("animal", "animal"): "animal animals herd flock",
    # vehicles
    ("vehicle", "bicycle"): "bicycle bicycles bike bikes",
    ("vehicle", "car"): "car cars taxi taxis cab cabs suv sedan vehicle vehicles",
    ("vehicle", "motorcycle"): "motorcycle motorcycles motorbike motorbikes scooter scooters moped mopeds motor_cycle",
    ("vehicle", "airplane"): "airplane airplanes plane planes jet jets aircraft airliner airliners jetliner jetliners "
                             "jet_liner air_plane",
    ("vehicle", "bus"): "bus buses busses double_decker",
    ("vehicle", "train"): "train trains locomotive locomotives tram trams trolley subway engine train_car",
    ("vehicle", "truck"): "truck trucks pickup van vans fire_truck",
    ("vehicle", "boat"): "boat boats ship ships sailboat sailboats canoe canoes kayak kayaks yacht yachts ferry "
                         "sail_boat",
    # outdoor objects
    ("outdoor", "traffic_light"): "traffic_light traffic_lights stoplight stop_light",
    ("outdoor", "fire_hydrant"): "fire_hydrant hydrant hydrants",
    ("outdoor", "stop_sign"): "stop_sign",
    ("outdoor", "parking_meter"): "parking_meter parking_meters meter meters",
    ("outdoor", "bench"): "bench benches",
    ("outdoor", "sign"): "sign signs street_sign billboard billboards",
    ("outdoor", "pole"): "pole poles post posts light_pole lamppost street_light street_lights",
    ("outdoor", "umbrella"): "umbrella umbrellas parasol",
    # sports
    ("sports", "frisbee"): "frisbee frisbees",
    ("sports", "skis"): "ski skis",
    ("sports", "snowboard"): "snowboard snowboards",
    ("sports", "ball"): "ball balls soccer_ball tennis_ball sports_ball baseball football basketball volleyball",
    ("sports", "kite"): "kite kites",
    ("sports", "bat"): "bat bats baseball_bat",
    ("sports", "glove"): "baseball_glove baseball_mitt mitt",
    ("sports", "skateboard"): "skateboard skateboards",
    ("sports", "surfboard"): "surfboard surfboards board boards",
    ("sports", "racket"): "racket rackets racquet racquets tennis_racket tennis_racquet",
    ("sports", "net"): "net",
    # kitchen
    ("kitchen", "bottle"): "bottle bottles",
    ("kitchen", "glass"): "wine_glass wine_glasses",
    ("kitchen", "cup"): "cup cups mug mugs",
    ("kitchen", "utensil"): "fork forks knife knives spoon spoons utensil utensils chopsticks",
    ("kitchen", "bowl"): "bowl bowls",
    ("kitchen", "plate"): "plate plates dish dishes platter",
    ("kitchen", "tray"): "tray trays pan pans pot pots container containers jar jars cutting_board",
    ("kitchen", "napkin"): "napkin napkins",
    # food
    ("food", "banana"): "banana bananas",
    ("food", "apple"): "apple apples",
    ("food", "sandwich"): "sandwich sandwiches burger burgers hamburger hamburgers sub",
    ("food", "orange"): "oranges",  # singular 'orange' resolved by rule (colour vs fruit)
    ("food", "broccoli"): "broccoli",
    ("food", "carrot"): "carrot carrots",
    ("food", "hot_dog"): "hot_dog hot_dogs hotdog hotdogs",
    ("food", "pizza"): "pizza pizzas",
    ("food", "donut"): "donut donuts doughnut doughnuts",
    ("food", "cake"): "cake cakes cupcake cupcakes",
    ("food", "food"): "food meal meals vegetable vegetables veggies fruit fruits meat bread cheese salad rice egg eggs "
                      "fries soup pasta coffee drink drinks wine beer tomato tomatoes onion onions potato potatoes "
                      "dessert desserts pastry pastries cookie cookies pie pies chocolate sauce dish lunch dinner "
                      "breakfast snack snacks ice_cream juice tea water_bottle lemon lemons chicken bun buns milk pepperoni peppers greens",
    # furniture / fixtures
    ("furniture", "chair"): "chair chairs stool stools seat seats",
    ("furniture", "couch"): "couch couches sofa sofas",
    ("furniture", "bed"): "bed beds",
    ("furniture", "table"): "table tables dining_table desk desks coffee_table picnic_table night_stand nightstand",
    ("furniture", "toilet"): "toilet toilets urinal",
    ("furniture", "shelf"): "shelf shelves cabinet cabinets drawer drawers dresser bookshelf",
    ("furniture", "counter"): "counter counters countertop kitchen_counter",
    ("furniture", "sink"): "sink sinks",
    ("furniture", "mirror"): "mirror mirrors",
    ("furniture", "lamp"): "lamp lamps",
    ("furniture", "window"): "window windows",
    ("furniture", "door"): "door doors",
    ("furniture", "curtain"): "curtain curtains shower_curtain",
    ("furniture", "pillow"): "pillow pillows blanket blankets",
    ("furniture", "bathtub"): "bathtub bathtubs tub bath_tub shower",
    # appliances
    ("appliance", "refrigerator"): "refrigerator refrigerators fridge fridges",
    ("appliance", "oven"): "oven ovens stove stoves",
    ("appliance", "microwave"): "microwave microwaves",
    ("appliance", "toaster"): "toaster",
    # electronics
    ("electronic", "tv"): "tv tvs television televisions",
    ("electronic", "laptop"): "laptop laptops laptop_computer notebook",
    ("electronic", "computer"): "computer computers desktop_computer monitor monitors computer_monitor screen screens",
    ("electronic", "mouse"): "mouse computer_mouse",
    ("electronic", "remote"): "remote remotes remote_control controller controllers wii_remote game_controller wii",
    ("electronic", "keyboard"): "keyboard keyboards",
    ("electronic", "phone"): "phone phones cellphone cellphones cell_phone cell_phones smartphone",
    ("electronic", "camera"): "camera cameras",
    # indoor objects
    ("indoor", "book"): "book books magazine newspaper paper papers",
    ("indoor", "clock"): "clock clocks",
    ("indoor", "vase"): "vase vases",
    ("indoor", "scissors"): "scissors",
    ("indoor", "teddy_bear"): "teddy_bear teddy_bears teddy stuffed_animal stuffed_animals",
    ("indoor", "hair_drier"): "hair_dryer hair_drier blow_dryer",
    ("indoor", "toothbrush"): "toothbrush toothbrushes",
    ("indoor", "toy"): "toy toys",
    ("indoor", "picture"): "painting paintings poster posters",
    ("indoor", "box"): "box boxes basket baskets bag bags",
    ("indoor", "candle"): "candle candles",
    ("indoor", "luggage"): "suitcase suitcases luggage",
    ("indoor", "backpack"): "backpack backpacks",
    ("indoor", "handbag"): "handbag handbags purse purses",
    ("indoor", "kite_string"): "leash",
    # plants as countable things
    ("plant", "flower"): "flower flowers bouquet",
    ("plant", "plant"): "plant plants potted_plant",
    # structures (countable built things; COCO-Stuff would call 'building' stuff -> kept separate, see notes)
    ("structure", "building"): "building buildings house houses tower towers church skyscraper skyscrapers barn",
    ("structure", "bridge"): "bridge bridges",
    ("structure", "tent"): "tent tents",
    ("structure", "statue"): "statue statues monument sculpture",
    ("structure", "gate"): "gate gates cage cages ramp ramps",
    ("vehicle", "cart"): "cart carts carriage carriages wagon trailer trailers",
    ("animal", "fish"): "fish",
    ("furniture", "fireplace"): "fireplace rack racks towel towels",
    ("appliance", "appliance"): "appliance appliances blender machine machines",
    ("furniture", "furniture"): "furniture",
    ("electronic", "device"): "device devices electronics",
    ("outdoor", "flag"): "flag flags rope ropes wire wires",
    ("indoor", "trash"): "trash trashcan garbage",
    ("sports", "equipment"): "equipment",
}
CLOTHING = set("""shirt shirts tshirt tshirts jacket jackets coat coats dress dresses shorts pants jeans uniform uniforms
suit suits shoe shoes boot boots glove gloves scarf vest sweater hoodie skirt outfit outfits clothes clothing wetsuit
goggles apron costume costumes mask hat hats cap caps helmet helmets glasses sunglasses tie ties necktie jersey
gear bikini swimsuit sneakers sandals socks""".split())
BODY_PART = set("""head heads face faces hand hands arm arms leg legs foot feet mouth eye eyes ear ears nose tail tails
trunk trunks neck hair wing wings paw paws hoof hooves teeth tooth tongue mane horn horns beak finger fingers lap
wheel wheels""".split())

# ---------------------------------------------------------------- place (scene type) and background stuff
# 'street' is PLACE, 'road' is STUFF (spread-out ground); 'field' and 'beach' are PLACE; water bodies are STUFF.
PLACE = set("""kitchen kitchens bathroom bathrooms bedroom bedrooms living_room dining_room room rooms office offices
restaurant restaurants cafe bar shop shops store stores market markets street streets city_street city cities town
intersection highway park parks beach beaches field fields farm farms pasture pastures yard backyard garden gardens
zoo enclosure airport airports runway runways tarmac station stations train_station platform court tennis_court
stadium arena slope slopes ski_slope hillside parking_lot harbor harbour dock docks pier marina shore shoreline
desert countryside area home hotel school classroom library museum bus_stop subway skate_park park rink pool trail
path alley plaza square downtown neighborhood village campus lobby hallway stall baseball_field baseball_diamond
showroom terminal stage pen corral stable lake_shore coast cafeteria
bakery kitchenette counter_top sidewalk_cafe restroom garage apartment""".split())
STUFF = set("""sky skies cloud clouds grass grassy lawn water ocean sea lake lakes river rivers pond wave waves snow
snowy sand sandy dirt mud ground floor floors wall walls road roads pavement sidewalk sidewalks concrete asphalt tree
trees bush bushes shrub shrubs forest woods foliage leaves hill hills mountain mountains rock rocks fence fences
ceiling tile tiles carpet rug tracks track train_tracks railroad_tracks gravel hay weeds brush fog ice smoke greenery
vegetation surf sun curb stairs staircase branch branches land lush rocky wooded""".split())
INOUT = set("indoors indoor inside outside outdoors outdoor".split())

# ---------------------------------------------------------------- attributes
COLOUR = set("""red white black blue green yellow brown orange pink purple gray grey silver gold golden tan beige maroon
teal turquoise colorful colourful multicolored multi_colored blond blonde brunette navy""".split())
MATERIAL = set("""wooden wood metal metallic steel iron stone brick glass plastic ceramic porcelain leather concrete
marble paper cardboard tiled tile cement wicker straw rubber cloth fabric cotton wool denim granite stainless chrome bamboo
rattan""".split())
SIZE = set("""large big small little tiny huge giant tall short long wide narrow enormous massive oversized miniature
mini thick thin""".split())
AGE_ADJ = set("young old elderly older aged teenage little".split())
GENDER_AGE_NOUN = set("""man men woman women boy boys girl girls guy guys lady ladies gentleman gentlemen male female males
females mother father dad mom daughter son bride groom husband wife grandmother grandfather grandma grandpa policeman
policemen fisherman cowboy brother sister child children kid kids baby babies toddler toddlers infant teenager
teenagers teen teens youngster adult adults""".split())
PERSON_FORMS = set(OBJ[("person", "person")].split())
STATE_ADJ = set("""empty full open closed clean dirty wet dry old new broken decorated fresh cooked sliced cut lit
crowded busy parked covered filled stacked""".split())

SPORT = set("tennis soccer baseball football basketball volleyball golf hockey polo rugby softball frisbee".split())
EVENT = set("""game games match trick tricks race parade party event birthday wedding tour show competition practice
ceremony celebration""".split())
LAYOUT = set("background foreground distance air corner edge center centre left right middle rear".split())
PATTERN = set("striped checkered plaid spotted polka floral patterned colored".split())
SUBJECTIVE = set("""cute nice beautiful pretty happy fancy modern vintage antique fashioned lovely delicious tasty
adorable messy cluttered professional""".split())

# ---------------------------------------------------------------- counts
EXACT_COUNT = set("two three four five six seven eight nine ten eleven twelve dozen pair".split())
VAGUE_COUNT = set("""several many few multiple numerous bunch group groups herd herds flock crowd pile piles stack
stacks row rows assortment variety collection lots couple plenty various""".split())

# ---------------------------------------------------------------- relations / prepositions
SPECIFIC_SPATIAL = set("""next_to beside behind in_front_of under underneath beneath below above over on_top_of between
near close_to among atop against inside outside across around along through alongside toward towards into onto
past down up off out_of in_the_middle_of on_the_side_of beyond""".split())
GENERIC_LOC = set("on in at by".split())
WITH = {"with"}

# ---------------------------------------------------------------- verbs (actions)
ING_NOUNS = set("""building buildings ceiling ceilings clothing thing things something anything nothing everything
ring rings king wing wings string strings spring morning evening icing frosting topping toppings stuffing dressing
railing railings siding bedding wedding pudding seating filling lighting awning awnings sibling ceiling offering
opening setting surroundings markings crossing outing gathering living dining parking landing sling swing kingdom
during being including painting paintings drawing drawings ending duckling pudding bring thing sing""".split())
DETERMINERS = set("a an the this that these those his her their its our my your some".split())
# base form -> class (posture | state | activity)
VERB_CLASS = {}
for v in "sit stand lie lay pose rest wait perch lean hang".split():
    VERB_CLASS[v] = "posture"
for v in ("park cover fill top stack line display place decorate pile load seat surround make show picture attach "
          "mount paint slice dress arrange contain set dock fence stuff curl turn tie post pack enclose draw").split():
    VERB_CLASS[v] = "state"
for v in ("ride hold eat play walk run fly jump look watch carry throw catch hit swing wear drive cross graze drink "
          "cut cook prepare talk smile skate surf ski snowboard sleep take read type work travel pull push sail float "
          "swim climb chase kick serve feed pet hug kiss brush wash open close land head go come move roll slide stop "
          "approach try get use enjoy share laugh point reach face overlook check stare sniff lick bite chew pass "
          "fix hit kneel crouch bend board leave enter wave grab pick pull tow wade paddle dive skateboard bat pitch "
          "race shop sell buy wander roam fight lead follow cuddle hug sleep nap bathe splash smell pour bake grill "
          "frost blow celebrate gather prepare drink peer cross teach learn talk text photograph film sing dance "
          "skip hop trot gallop").split():
    VERB_CLASS.setdefault(v, "activity")
IRREG_VERB = {"sat": "sit", "stood": "stand", "lying": "lie", "laying": "lay", "lays": "lay", "lies": "lie",
              "rode": "ride", "held": "hold", "ate": "eat", "flew": "fly", "flies": "fly", "flying": "fly",
              "ran": "run", "threw": "throw", "caught": "catch", "swung": "swing", "wore": "wear", "drove": "drive",
              "took": "take", "made": "make", "shown": "show", "set": "set", "eaten": "eat", "drawn": "draw", "cut": "cut", "hung": "hang",
              "led": "lead", "fed": "feed", "sold": "sell", "bought": "buy", "taken": "take", "seen": "see",
              "seated": "seat", "dressed": "dress", "piled": "pile", "lined": "line", "topped": "top",
              "stacked": "stack", "parked": "park", "skiing": "ski"}
AMBIG_S_FORMS = set("skis waves drinks cuts tops lines shows parks stacks tracks boards bats pets brushes rolls "
                    "stops bites sets grills displays places pitches races shops lights signs".split())

# ---------------------------------------------------------------- photo / camera / lighting / condition cues
PHOTO_WORDS = set("""photo photograph picture pictures image view shot closeup close_up black_and_white blurry blurred
camera snapshot selfie""".split())
CONDITION_WORDS = set("""sunny cloudy rainy snowy foggy overcast night nighttime day daytime sunset sunrise dusk dawn
evening morning dark bright sunlight sunshine shade shadow shadows lit storm stormy weather rain raining hazy misty
mist twilight daylight""".split())
LIGHT_CAMERA_DRIFT = set("""light lighting lit glow glowing illuminated silhouette silhouetted blurred blurry bokeh
dramatic warm soft dim bright shadow shadows shade backlit backlight studio sunlight daylight lamp""".split())

# ---------------------------------------------------------------- lookup tables
FORM2OBJ = {}
for (sup, canon), forms in OBJ.items():
    for f in forms.split():
        FORM2OBJ.setdefault(f, (sup, canon))
IRREG_PLURAL = {"men": "man", "women": "woman", "people": "person", "children": "child", "feet": "foot",
                "teeth": "tooth", "mice": "mouse", "geese": "goose", "knives": "knife", "leaves": "leaves",
                "shelves": "shelf", "calves": "calf", "skies": "sky"}
KNOWN = set(FORM2OBJ) | PLACE | STUFF | CLOTHING | BODY_PART
# plural surface forms of object nouns (a bare verb after one is read as a verb: 'people sit', 'zebras graze')
FORM2OBJ_PLURAL = {f for f in FORM2OBJ if f.endswith("s") and f[:-1] in FORM2OBJ} | {"people", "men", "women",
                                                                                     "children", "sheep", "cattle"}


def lemma(w):
    """Lexicon-driven singular: strip -ies / -es / -s only if the base is a listed word, else keep the word."""
    if w in IRREG_PLURAL:
        return IRREG_PLURAL[w]
    for suf, rep in (("ies", "y"), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) > len(suf) + 1 and (w[: -len(suf)] + rep) in KNOWN:
            return w[: -len(suf)] + rep
    return w


def stem(w):
    """Crude stem for word-overlap support (VLM vs human): plural/verb suffix strip, trailing-e strip, de-double.
    Limits: over-merges (e.g. 'glasses'~'glass'), under-merges synonyms (man vs guy). Stated in the notes."""
    w = IRREG_PLURAL.get(w, IRREG_VERB.get(w, w))
    for suf in ("ing", "ed", "ies", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf) and not w.endswith("ss"):
            w = w[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiouls":
        w = w[:-1]
    return w


def verb_base(tok, prev):
    """Return (base, cls) if the token is read as a verb, else None. (0) bare base form after to/and/or/can/will
    or after a plural object noun.
    Rules: (1) irregular table; (2) '-ing' word of length >= 5, not in ING_NOUNS, not directly after a determiner;
    (3) '-s'/'-ed' form whose base is in VERB_CLASS and which is not an ambiguous plural noun (AMBIG_S_FORMS)."""
    if prev in DETERMINERS:
        return None
    if tok in IRREG_VERB:
        b = IRREG_VERB[tok]
        return b, VERB_CLASS.get(b, "activity")
    if tok.endswith("ing") and len(tok) >= 5 and tok not in ING_NOUNS:
        s = tok[:-3]
        cands = [s, s + "e", s[:-1] if len(s) > 2 and s[-1] == s[-2] else s]
        for c in cands:
            if c in VERB_CLASS:
                return c, VERB_CLASS[c]
        return s, "activity"  # unknown -ing verb: counted as activity (limit: some are nouns/adjectives)
    if tok in VERB_CLASS and (prev in ("to", "and", "or", "can", "will") or
                              (prev in FORM2OBJ_PLURAL)):
        return tok, VERB_CLASS[tok]
    if tok in AMBIG_S_FORMS:
        return None
    for suf, reps in (("ies", ["y"]), ("es", ["", "e"]), ("s", [""]), ("ed", ["", "e"]), ("d", [""])):
        if tok.endswith(suf):
            for r in reps:
                c = tok[: -len(suf)] + r
                if c in VERB_CLASS:
                    return c, VERB_CLASS[c]
            # de-doubled past: 'stopped' -> 'stop'
            if suf == "ed" and len(tok) > 4 and tok[-3] == tok[-4]:
                c = tok[:-3]
                if c in VERB_CLASS:
                    return c, VERB_CLASS[c]
    return None


STUFF_GROUP = {}
for g, ws in {"sky": "sky skies cloud clouds sun",
              "vegetation": "grass grassy lawn tree trees bush bushes shrub shrubs forest woods foliage leaves weeds "
                            "hay brush greenery vegetation",
              "water": "water ocean sea lake lakes river rivers pond wave waves surf",
              "snow_ice": "snow snowy ice fog smoke",
              "ground": "sand sandy dirt mud ground road roads pavement sidewalk sidewalks concrete asphalt gravel "
                        "tracks train_tracks railroad_tracks floor floors tile tiles carpet rug",
              "wall_fence": "wall walls ceiling fence fences",
              "terrain": "hill hills mountain mountains rock rocks"}.items():
    for w in ws.split():
        STUFF_GROUP[lemma(w)] = g
PREPS = SPECIFIC_SPATIAL | GENERIC_LOC | WITH
STOP_SCAN = PREPS | {"and", "while", "as", "that", "who", "which"}


def is_content(t):
    return t.replace("_", "").isalpha() and t not in FUNCTION and t not in PREPS


def tag(text):
    """Tag one caption / field. Returns dict with token list and per-type mention lists (order preserved)."""
    toks = tokenize(text)
    keys = ["objects", "obj_super", "clothing", "body", "place", "stuff", "stuff_group", "inout", "colour",
            "material", "size", "agegender", "count_exact", "count_vague", "rel_specific", "rel_generic", "with",
            "verbs", "photo", "condition", "drift", "state_adj", "obj_obj_rel", "content", "sport", "event",
            "layout", "pattern", "subjective"]
    out = {k: [] for k in keys}
    out["tokens"] = toks
    n = len(toks)
    lem = [lemma(t) for t in toks]
    for i, t in enumerate(toks):
        prev = toks[i - 1] if i else ""
        nxt = toks[i + 1] if i + 1 < n else ""
        lm = lem[i]
        ln = lem[i + 1] if i + 1 < n else ""
        noun_next = ln in FORM2OBJ or ln in CLOTHING or ln in STUFF or ln in PLACE or ln in BODY_PART or nxt == "orange"
        if is_content(t):
            out["content"].append(t)
        if t.isdigit() and 2 <= int(t) < 100:
            out["count_exact"].append(t)
        if t in EXACT_COUNT:
            out["count_exact"].append(t)
        elif t in VAGUE_COUNT:
            out["count_vague"].append(t)
        if t in SPECIFIC_SPATIAL:
            out["rel_specific"].append(t)
        elif t in GENERIC_LOC:
            out["rel_generic"].append(t)
        elif t in WITH:
            out["with"].append(t)
        if t in PHOTO_WORDS:
            out["photo"].append(t)
        if t in CONDITION_WORDS:
            out["condition"].append(t)
        if t in LIGHT_CAMERA_DRIFT:
            out["drift"].append(t)
        orange_colour = t == "orange" and noun_next and ln != "orange"
        if t in COLOUR and (t != "orange" or orange_colour):
            out["colour"].append(t)
        material_use = t in MATERIAL and noun_next  # material word directly before a noun
        if material_use:
            out["material"].append(t)
        if t in SIZE and not (t == "little" and ln in PERSON_FORMS):
            out["size"].append(t)
        if t in GENDER_AGE_NOUN or (t in AGE_ADJ and ln in PERSON_FORMS):
            out["agegender"].append(t)
        if t in STATE_ADJ:
            out["state_adj"].append(t)
        for k, S in (("event", EVENT), ("layout", LAYOUT), ("pattern", PATTERN), ("subjective", SUBJECTIVE)):
            if lm in S or t in S:
                out[k].append(t)
        # sport word read as the sport (not the ball / frisbee object) before a noun or after 'play*'
        sport_use = t in SPORT and (noun_next or ln in EVENT or prev.startswith("play"))
        if sport_use:
            out["sport"].append(t)
        # nouns (one reading per token)
        if sport_use:
            pass
        elif t == "orange" and not orange_colour:
            out["objects"].append("orange"); out["obj_super"].append("food")
        elif t == "glass" and not noun_next:
            out["objects"].append("glass"); out["obj_super"].append("kitchen")
        elif lm in FORM2OBJ and not material_use:
            sup, canon = FORM2OBJ[lm]
            out["objects"].append(canon); out["obj_super"].append(sup)
        elif lm in CLOTHING:
            out["clothing"].append(lm)
        elif lm in BODY_PART:
            out["body"].append(lm)
        if lm in PLACE:
            out["place"].append(lm)
        if lm in INOUT:
            out["inout"].append(lm)
        if lm in STUFF and not material_use:
            out["stuff"].append(lm)
            out["stuff_group"].append(STUFF_GROUP.get(lm, "other"))
        if lm not in KNOWN:
            vb = verb_base(t, prev)
            if vb:
                out["verbs"].append(vb)
    # object-object relation: a spatial preposition whose next noun (scanning <= 4 tokens, stopping at another
    # preposition / conjunction / verb / place / stuff / clothing / body noun) is an OBJECT noun
    for i, t in enumerate(toks):
        if t in SPECIFIC_SPATIAL or t in GENERIC_LOC:
            for j in range(i + 1, min(n, i + 5)):
                u, lu = toks[j], lem[j]
                if u in SPORT and j + 1 < n and (lem[j + 1] in KNOWN or lem[j + 1] in EVENT):
                    continue  # sport modifier ('a baseball game'), not the ball object
                if u == "glass" or u == "orange" or (lu in FORM2OBJ and not (u in MATERIAL and j + 1 < n
                                                                            and lem[j + 1] in KNOWN)):
                    out["obj_obj_rel"].append((t, FORM2OBJ.get(lu, ("x", u))[1]))
                    break
                if (lu in PLACE or lu in STUFF or lu in CLOTHING or lu in BODY_PART or u in STOP_SCAN
                        or (lu not in KNOWN and verb_base(u, toks[j - 1]))):
                    break
    return out
