# T2CT verdict CURT2 vs CURB (pre-registered screen)

- P: 조건 미충족  (나 False, 가 False)
- L (e059): 조건 미충족  (나 False, 가 False)
- P / L 조합 (나): 두 길이 모두 지지되지 않음
- P / L 조합 (가): 두 길이 모두 지지되지 않음
- P (나′): 근접 공유 조건 미충족 / L (나′): 근접 공유 조건 미충족 / P·L 조합 (나′): 두 길이 모두 지지되지 않음

| endpoint | dataset | B1 | B2 | A1 | C1 | C2 | C3 | C4 | B1′ | B2′ | C1′ | 나 | 가 | 나′ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P e044 | coco | False | False | False | True | False | False | True | False | False | True | False | False | False |
| P e009 | nus | False | False | True | True | True | True | True | False | True | True | False | True | False |
| P e009 | flickr (report only) | False | False | False | True | True | True | True | False | True | True | False | False | False |
| L e059 | coco | False | False | False | True | True | False | True | False | True | False | False | False | False |
| L e059 | nus | False | False | False | True | True | True | True | False | False | True | False | False | False |
| L e059 | flickr (report only) | False | False | False | True | True | True | True | False | True | True | False | False | False |

Per-axis per-seed values and supports: see the JSON (per_axis). Descriptive; not an adoption decision.
