# TCX verdict (pre-registered screen)

- P: 조건 미충족  (나 False, 가 False)
- L (e059): 조건 미충족  (나 False, 가 False)
- P / L 조합 (나): 두 길이 모두 지지되지 않음
- P / L 조합 (가): 두 길이 모두 지지되지 않음

| endpoint | dataset | B1 | B2 | A1 | C1 | C2 | C3 | C4 | 나 | 가 |
|---|---|---|---|---|---|---|---|---|---|---|
| P e044 | coco | False | True | False | False | True | False | True | False | False |
| P e009 | nus | False | True | False | False | True | False | True | False | False |
| P e009 | flickr (report only) | False | True | False | False | True | True | True | False | False |
| L e059 | coco | False | True | False | True | True | True | True | False | False |
| L e059 | nus | False | False | False | True | True | False | True | False | False |
| L e059 | flickr (report only) | True | True | False | False | True | True | False | False | False |

Per-axis per-seed values and supports: see the JSON (per_axis). Descriptive; not an adoption decision.
