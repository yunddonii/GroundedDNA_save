# T2CT 채점 결과 (2026-11-30, 허가 T2CT_scoring_once_20261130, 1회 실행, 소진)

이 문서는 채점 run의 출력(`out/`)을 읽어 옮긴 것이다. 판정은 `out/T2_VERDICT_{CUR,CPD}.json`이 정한다. 값은 바꾸지 않았다.

## 1. 실행

- 실행: launcher 호출 06:08:48 KST, runner preflight 통과 06:09:23, 종료 07:48:53. canonical status는 rc=0, 6005 s다.
  - 기록: `stageV8/r7_checks/tmux/t2score_20261130.{cmd,log,status}`
- stream 6개(데이터셋 × 계열)가 모두 rc 0이다. D-a가 끝난 시각:
  - Flickr: CUR 06:44:25, CPD 06:44:33
  - NUS: CUR 07:13:45, CPD 07:14:20
  - COCO: CUR 07:47:20, CPD 07:48:24
  - stream log에 error나 Traceback 줄은 없다.
- PIN: runner의 사후 검증 rc 0이다. 종료 뒤 내가 따로 한 검증도 rc 0이다(`sha256sum -c`, 666줄). 고정 파일 hash는 실행 전과 같다: PINS_T2SCORE.txt 26da4a29, JSON f89d11c0, manifest d6fd0d88, runner d3710799.
- 출력 용량 상한(cap):
  - SR 추출: 990 파일, 491,076,626 B (상한 2 GiB) → ok
  - D-a: 288 파일, 994,846 B (상한 200 MiB) → ok
  - 출력 전체: 492,547,474 B (상한 3 GiB) → ok
  - 빠진 파일은 0개다.
- verify: 126/126 통과. 실행 기록에 남은 import 가운데 pin에 없는 것은 0개다.
  - CTRL(attempt2_code_gate) 6개: CURRENT·CPD s42 P 재추출이 SR attempt-2 code와 모든 배열에서 같다. legacy mAP@R도 1e-9 안에서 같다.
  - CPDB bridge(stored_code_gate, G-reuse) 30개: TCX 채점에 저장된 code와 모든 배열에서 같다.
  - 새 run 90개(CURB·CURT2·CPDT2): 출처 검사와 compat(≤ 1e-9)를 통과했다.
  - report_compare(보고만, gate 아님) 9개: CURB P code가 같은 seed의 attempt-2 CURRENT code와 모든 배열에서 같다.
  - `codon_input_mix` 값: entry·static 검사에서 manifest의 mix_expected와 같다. CURB는 top1, CURT2·CPDT2는 top2_weighted다.
- NOT ESTABLISHED 항목: 없음. 판정에 필요한 값이 모두 계산됐다.

## 2. 사전 등록 판정 (계열별로 따로; COCO·NUS 판정, Flickr 보고만)

| 계열 | endpoint | (나) 정확 공유 개선 | (가) 선택성 | (나′) 근접 공유 | 사전 등록 문구 |
|---|---|---|---|---|---|
| CUR (CURT2 − CURB) | P | 미충족 | 미충족 (NUS만 통과) | 미충족 | 조건 미충족 |
| CUR | L (e059) | 미충족 | 미충족 | 미충족 | 조건 미충족 |
| CPD (CPDT2 − CPDB) | P | 미충족 | 미충족 (NUS만 통과) | 미충족 | 조건 미충족 |
| CPD | L (e059) | 미충족 | 미충족 (NUS만 통과) | 미충족 | 조건 미충족 |

- P/L 조합: 두 계열 모두, 세 판정 모두 "두 길이 모두 지지되지 않음"이다.
- 사전 등록의 해석 문구: "시험한 recipe·혼합 규칙에서 미리 정한 조건을 충족하지 못했다." 이 결과로 top-2 계열 전체나 concat을 판정하지 않는다. 자동 채택은 없다.

### 판정 항목별 통과 여부 (True = 통과)

| 계열 / endpoint / 데이터셋 | B1 | B2 | A1 | C1 | C2 | C3 | C4 | B1′ | B2′ | C1′ |
|---|---|---|---|---|---|---|---|---|---|---|
| CUR P COCO e044 | F | F | F | T | F | F | T | F | F | T |
| CUR P NUS e009 | F | F | T | T | T | T | T | F | T | T |
| CUR L COCO e059 | F | F | F | T | T | F | T | F | T | F |
| CUR L NUS e059 | F | F | F | T | T | T | T | F | F | T |
| CPD P COCO e044 | F | F | T | T | F | F | T | F | F | T |
| CPD P NUS e009 | F | F | T | T | T | T | T | F | T | F |
| CPD L COCO e059 | F | F | T | T | F | F | T | F | F | T |
| CPD L NUS e059 | F | F | T | T | T | T | T | F | T | T |
| (보고만) CUR P Flickr | F | F | F | T | T | T | T | F | T | T |
| (보고만) CUR L Flickr | F | F | F | T | T | T | T | F | T | T |
| (보고만) CPD P Flickr | F | F | T | T | T | T | T | T | T | T |
| (보고만) CPD L Flickr | F | F | F | T | T | T | T | T | T | T |

항목 뜻(사전 등록 §5):
- B1: 정확 공유 E1이 3 seed 모두 오른 축이 절반 이상
- B2: 3 seed 모두 E1이 내린 축이 없음
- A1: 3 seed 모두 정밀도가 오른 축이 절반 이상
- C1: 3 seed 모두 U1(무관 쌍 공유)이 오른 축이 없음
- C2: 3 seed 모두 own AP가 ▼인 축이 없음
- C3: BIOG legacy mAP@R의 3-seed 평균 하락이 .008 이내
- C4: 무관 쌍 전체 code 충돌 합의 비가 1.00 이하
- 프라임(′)이 붙은 항목은 같은 조건을 근접 공유(3 nt 중 Hamming ≤ 1)로 잰 것이다.

## 3. 숫자 (계열별, seed 42 / 43 / 44의 Δ = T2 − 자기 base)

검색과 code 다양성 (3-seed 평균):

| 계열 | endpoint | 데이터셋 | mAP@R T2 / base (Δ) | 무관 쌍 충돌 합 T2 / base (비) | 고유 code 비율 U/N T2 / base |
|---|---|---|---|---|---|
| CUR | P | COCO e044 | .5977 / .6145 (−.0168) | 3164 / 8591 (.368) | .613 / .459 |
| CUR | P | NUS e009 | .6940 / .6930 (+.0010) | 3325 / 13197 (.252) | .722 / .546 |
| CUR | P | Flickr e009 (보고만) | .7420 / .7382 (+.0038) | 809 / 2245 (.360) | .720 / .560 |
| CUR | L | COCO e059 | .5936 / .6030 (−.0094) | 3665 / 8164 (.449) | .617 / .473 |
| CUR | L | NUS e059 | .6709 / .6774 (−.0065) | 1332 / 6227 (.214) | .797 / .597 |
| CUR | L | Flickr e059 (보고만) | .7096 / .7074 (+.0022) | 241 / 798 (.302) | .855 / .691 |
| CPD | P | COCO e044 | .6074 / .6194 (−.0120) | 3360 / 12607 (.267) | .602 / .416 |
| CPD | P | NUS e009 | .6954 / .6992 (−.0038) | 4997 / 18640 (.268) | .693 / .509 |
| CPD | P | Flickr e009 (보고만) | .7412 / .7388 (+.0024) | 664 / 2152 (.309) | .689 / .547 |
| CPD | L | COCO e059 | .6089 / .6179 (−.0090) | 3542 / 9907 (.358) | .606 / .418 |
| CPD | L | NUS e059 | .6837 / .6789 (+.0048) | 1919 / 10395 (.185) | .763 / .538 |
| CPD | L | Flickr e059 (보고만) | .7141 / .7206 (−.0065) | 122 / 868 (.141) | .838 / .651 |

- U/N은 D-a(collision_decomp) BIOG 단계의 값이다. 판정 항목이 아니라 서술용이다.

축별 own-slot 값. 부호 3개는 seed 42/43/44 순서다. E1, U1, 정밀도는 정수 count에서 계산한 점값이다. AP는 seed별 paired 구간(보정 전)으로 표시한다.

| 계열 | ep | 축 | 정확 E1 Δ | U1 | 정밀도 Δ | own AP | 근접 E1 Δ |
|---|---|---|---|---|---|---|---|
| CUR | P | COCO slot1/O | −.019 / −.038 / −.031 | − − − | +.029 / −.057 / +.015 | ▼▼▼ | − − − |
| CUR | P | COCO slot3/A | +.000 / +.035 / −.001 | − + − | +.039 / −.006 / +.022 | ▲○○ | + − + |
| CUR | P | COCO slot4/L | −.058 / −.070 / −.126 | − − − | +.107 / +.026 / +.036 | ▲▼▼ | + − − |
| CUR | P | NUS slot1/object | −.007 / −.016 / −.022 | − − − | +.101 / +.064 / +.061 | ▲▲▼ | + + − |
| CUR | P | NUS slot4/scene | −.012 / −.008 / −.003 | − − − | +.061 / +.060 / +.011 | ○○▲ | − − + |
| CUR | L | COCO slot1/O | −.013 / −.029 / −.023 | − − − | +.039 / +.060 / +.047 | ○▼▼ | + − − |
| CUR | L | COCO slot3/A | −.028 / +.006 / −.024 | − + − | +.046 / −.022 / +.077 | ○▼○ | + − + |
| CUR | L | COCO slot4/L | −.016 / −.069 / −.086 | − − − | +.044 / +.023 / −.022 | ○▼▼ | + − − |
| CUR | L | NUS slot1/object | −.019 / −.013 / −.013 | − − − | −.010 / +.002 / +.090 | ▼○○ | − − − |
| CUR | L | NUS slot4/scene | −.011 / −.011 / −.014 | − − − | +.019 / +.007 / −.014 | ○▼▼ | + − − |
| CPD | P | COCO slot1/O | −.025 / −.020 / −.032 | − − − | +.033 / +.082 / +.053 | ▼▼▼ | − − − |
| CPD | P | COCO slot3/A | −.051 / +.002 / −.014 | − + − | +.041 / +.004 / +.091 | ○○▲ | − + + |
| CPD | P | COCO slot4/L | −.047 / −.090 / −.104 | − − − | +.016 / +.053 / +.073 | ▼▼○ | + − − |
| CPD | P | NUS slot1/object | −.004 / −.018 / −.015 | − − − | +.007 / +.050 / +.051 | ○○▼ | + + − |
| CPD | P | NUS slot4/scene | −.019 / −.006 / −.008 | − − − | +.014 / −.000 / +.081 | ▼▲▲ | − + − |
| CPD | L | COCO slot1/O | −.025 / −.040 / −.037 | − − − | +.036 / +.094 / +.033 | ▼▼▼ | − − − |
| CPD | L | COCO slot3/A | −.064 / −.027 / −.044 | − − − | +.028 / −.015 / +.068 | ▼○○ | − + + |
| CPD | L | COCO slot4/L | −.039 / −.090 / −.091 | − − − | +.040 / +.046 / +.069 | ○▼▼ | − − − |
| CPD | L | NUS slot1/object | −.019 / −.015 / −.018 | − − − | +.096 / +.086 / +.144 | ▼○○ | − + + |
| CPD | L | NUS slot4/scene | −.017 / −.009 / −.016 | − − − | +.028 / +.032 / +.039 | ○▲○ | − + − |

- Flickr 값은 판정에 쓰지 않는다. 판정 JSON의 `reported_flickr`에 있다. 그 가운데 CPD의 근접 E1 slot1/object는 P·L 모두 3 seed가 +다. 그래서 CPD Flickr (나′)가 통과했다.
- own − other 우위, A층 축별 AP@R, 초기 endpoint(COCO e004 / e019, NUS·Flickr e004) 표는 `out/T2_TABLE_*.md`에 있다. 모두 서술용이고 판정에 쓰지 않는다.

## 4. 읽기 (서술; 원인 주장 아님)

- 두 계열의 방향이 같다. top-2 가중합 codon 입력으로 학습하면 base보다 다음과 같았다.
  - **같은 요소를 가진 이미지끼리 own-slot codon을 정확히 공유하는 비율(E1)이 줄었다.** COCO·NUS의 판정 축 20칸(계열 2 × endpoint 2 × 축 5) 가운데 17칸에서 3 seed가 모두 내렸다. 3 seed가 모두 오른 칸은 없다.
  - 무관한 이미지끼리의 공유(U1)도 거의 모든 칸에서 함께 내렸다.
  - 그래서 정밀도는 많은 칸에서 올랐다.
  - 고유 code 비율이 .14–.23 올랐고, 무관 쌍의 전체 code 충돌은 base의 .14–.45배가 됐다.
- 즉 code가 더 잘게 나뉘었다. 묻던 것("같은 요소 → 같은 codon 공유가 늘어나는가")과 반대 방향이다.
- 근접 공유(Hamming ≤ 1)는 축과 seed에 따라 부호가 섞였다. 일관된 증가는 Flickr CPD slot1뿐이다(보고만).
- COCO는 검색 guard(C3)와 object 축 own AP(C2)에서도 실패했다. mAP@R은 −.009 ~ −.017이고, slot1/O own AP는 CUR P와 CPD P·L에서 3 seed 모두 ▼다. NUS 검색은 −.007 ~ +.005다.
- 범위: seed 42/43/44, 이 recipe와 혼합 규칙, validation 모집단(COCO 1,000/9,000, NUS 1,050/9,450, Flickr provisional)에 한정한다. 구간은 보정 전 탐색 구간이다. scientific_goal_met=false.
