# Flickr slot-2 axis: keep or change? (2026-12-01, user question 1; after the official annotation download)

**Official column identity.** MIRFLICKR-25K annotations v0.80 (press.liacs.nl, zip sha256 ed566ea9...; provenance in
/home/yschoi/gdna_downloads/mirflickr25k_annotations_20261201/PROVENANCE.md). Every one of the 24 setting1 label columns equals one
official potential-label file on all 23,000 database rows (0 mismatches), and the order equals sr_data.FLICKR_COLUMNS
(OFFICIAL_COLS_CHECK_20261201.json 153a5fc1, PASS). The Flickr axes are no longer "provisional" for measurements made from now on.

**Which slot carries each official label now** (LABEL_CARRIAGE_20261201.json; CURRENT, validation x opt_train, slot-codon lift =
P(same slot codon | both carry the label) / P(same slot codon), mean of 3 seeds; descriptive):

| label | gallery freq | slot 2 (condition) | best other slot |
|---|---|---|---|
| clouds | .152 | 6.89 | 2.50 (slot 4) |
| sunset | .089 | 4.69 | 2.79 (slot 4) |
| sky | .321 | 3.41 | 1.93 (slot 4) |
| night | .100 | 1.14 | 2.17 (slot 4) |
| portrait | .151 | 1.21 | 5.15 (slot 3), 4.96 (slot 1) |
| plant_life | .355 | 1.48 | 1.50 (slot 4); text-OFF up to 1.79 |
| indoor | .333 | 1.71 | 1.87 (slot 4) |

Training-split structure (5,000 rows): object families per image 0 / 1 / >=2 = .131 / .497 / .372; any person .413; any condition
label .388; indoor .331.

**Candidate replacement categories** (if the axis is changed), by the user's three criteria:

| candidate | (1) unused labels | (2) supports other axes | (3) visual detail | main risks |
|---|---|---|---|---|
| other things (list of the other countable things; = COCO slot 2) | - | 13 object labels; 37 % of images have >= 2 object families | yes | 63 % of images have <= 1 family (fallback needed); overlaps slot-1 vocabulary; the single-secondary-object version was replaced on 10-20 |
| person attributes (age group, number of people, clothing) | - | people / female / male / baby (41 % of images) | yes | 59 % images without people; overlaps slot 1 ("child in black clothes"); perceived gender is a sensitive attribute |
| framing / shot scale (close-up, portrait, wide view) | portrait | portrait | partly | one label; few states; current prompt bans camera words |
| vegetation (plants, foliage, flowers) | plant_life | tree / flower | yes | overlaps scene ground (grass) and slot-1 trees / flowers |

Cost of any change: new slot-2 field for 6,500 Flickr rows, cache + whitening, CURRENT 3 seeds (+ e059) retrain, refit, a second
official-test read for Flickr, and every Flickr table re-scored; the four condition labels (39 % of images) would lose their
dedicated slot unless the scene field is also changed.
