# Stage V7 U2 v4 — checked report (PREREGISTRATION_U2_V4.md + amendment 1: fail-closed input validation)

v4: the usage entry gate was removed by the user (2026-11-16) after its v3 result was known (U2ST Flickr smoke end 7 / 12 / 6 / 14 of 64 used; a post-hoc change of the entry rule). U2ST (U2T) was run directly; U2STP (U2TP) was NOT RUN (the caption-cluster target is on hold by the same user decision).

VALIDATED: every required reading is present, finite, in range and correctly shaped (CURRENT seeds 42-44 and U2T seed 42 on three datasets; final usage with exactly local slots 1-4). The chain summary stands unchanged and may be read:
- SUMMARY_U2.md sha256 283e8161e41a884ec50ce3d7ba77a37e326f2c399065f51bd23ed0131a9d45b2
- summary_u2.json sha256 aa31c3f398e97412b5f33c9a9b04c661562f1cdb562abb52b5abf88185abf929

- U2T (U2ST): pre-registered screen FAIL; candidate: None (the arm that was run has no verified PASS)
- reported only: screen without the final-usage floor: FAIL (not the pre-registered verdict)
- U2TP (U2STP): NOT RUN

| dataset | harm state | floors (e) | final usage (slots 1-4) |
|---|---|---|---|
| coco_T10W15 | FAIL | FAIL | 12 / 11 / 9 / 20 |
| nus_base | FAIL | FAIL | 17 / 22 / 14 / 22 |
| flickr25k_base | FAIL | FAIL | 12 / 14 / 9 / 17 |

One seed, validation rows, a screen: not an adoption and not an official reading.
