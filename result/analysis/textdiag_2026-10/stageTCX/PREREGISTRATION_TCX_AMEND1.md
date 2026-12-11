# TCX 사전 등록 amendment 1 (2026-11-28 20:1x KST; 결과 전, 학습 전)

**근거.** 감독 `TCX_smoke_prereg_review_20261128.json`(20:09)의 정정 TCX-P1–P4와 tau 문구 지적을 반영한다.

**적용 방식.**
- 원본 `PREREGISTRATION_TCX.md`(3087b76d, PINS_TCX 98c4fa57에 pin)는 바꾸지 않는다. 이 문서가 그 위에 덧붙는다.
- smoke에는 영향이 없다.
- 이 문서는 cells 요청 전에 새 PIN 버전에 넣는다. 결과는 아직 하나도 없다.

## A1. D-a 규모 정정 (TCX-P1)
- 원문 "36 run × {P, L} = epoch checkpoint 72개"는 틀렸다.
- 맞는 규모: run 18개 × endpoint 2개(P, L) = **endpoint checkpoint 36개**.
- 채점 job은 72개다: `collision_decomp.py`와 `u2_usage.py`를 endpoint마다 한 번씩 돌린다.
- SR 추출 60개(endpoint)와 CTRL 3개는 이것과 따로 센다.
- 패키지 §5의 같은 문장도 이 정정으로 읽는다.

## A2. 충돌 guard의 출처 표시 (TCX-P2)
- 검색 guard(BIOG mAP@R, base − .008)에는 기존 출처가 있다.
- 충돌 guard "3-seed 합의 비 ≤ 1.00"은 기존 screen 규칙을 그대로 옮긴 것이 아니다.
  - 이전 U2 / V8 screen의 harm 규칙은 1.10배, count ≥ 50, support가 부족하면 NOT ESTABLISHED였다.
  - 원본의 "기존 규칙 그대로"라는 표현은 철회한다.
- ≤ 1.00, 3-seed 합으로 집계, support 정책(A4)은 이 연구를 위해 **새로 정한 사전 선택**이다. 기존 판정보다 엄격하다.
- 과거 판정은 그대로 둔다. 옛 count ≥ 50 문턱은 들여오지 않는다.

## A3. 판정 해석의 한계 (TCX-P3)
- (가) 통과 + (나) 실패만으로 "공유가 줄었다"고 결론 내리지 않는다.
  - (나)는 E1이 3/3 오른 축이 ⌈축/2⌉개에 못 미칠 때도 실패한다. E1이 그대로이거나 2/3 seed에서 오른 경우가 그렇다.
- C1과 B2는 3/3 seed에서 나쁜 방향일 때만 막는 선별용 조건이다. C1(U1)과 B2(E1)는 2/3 seed의 악화를 허용한다.
  - 그래서 이 두 조건의 통과를 "무관 공유가 늘지 않았다"거나 "E1이 보호됐다"는 보편적 보장으로 쓰지 않는다.
- 보고에는 판정과 함께 판정 축마다 E1, U1, precision의 seed별 부호와 값, 그리고 support를 그대로 싣는다.
- 판정 문구는 다음으로 고정한다.
  - (가) 통과 + (나) 실패: "선택성 조건 충족, 공유 개선 조건 미충족". 원본 §5.1의 "공유를 덜 하는 대신 더 정밀해진 절충"이라는 표현은 쓰지 않는다.
  - (나) 통과: "공유 개선 조건 충족(사전 등록 screen 기준)". 연구 목표의 달성이나 유의성으로 쓰지 않는다.

## A4. NA와 support 처리 (TCX-P4)

**양의 증거 조건(B1, A1).** NA인 seed가 하나라도 있는 축은 그 축의 "3/3 상승"으로 세지 않는다. 원본과 같다.

**보호 조건(B2, C1, C2, C3, C4).** 필요한 값을 평가할 수 없으면 그 조건은 **NOT ESTABLISHED**이고, 판정은 불통과로 본다. 해당 축·seed가 NA인 경우만 그렇다. 판정 축의 값이 평가되지 않는 것을 "나쁜 방향 3/3 아님"으로 통과시키지 않는다.
- E1 / U1 / precision: 분모(share & judged, ¬share & judged, hit)가 0이면 NA다. 분모가 있고 분자가 0이면 정의된 0이다.
- own-slot AP(C2): `tie_ap_at_r`는 judged 정답이 없는 query를 None으로 돌려주고, macro는 None을 뺀다. 한 축·seed·arm에서 유효 query가 0이면 NA다. paired bootstrap에서 두 arm 모두 유효한 query가 0이면 구간이 없으므로 NA다.
- 검색(C3): 각 seed·arm의 BIOG legacy mAP@R이 compat 검증(≤ 1e-9)을 통과해야 한다. 하나라도 없으면 NOT ESTABLISHED다.
- 충돌(C4): `collision_decomp.py`의 BIOG stage에서 `unrelated_colliding_pairs`(count)와 `unrelated_pairs`(support)를 읽는다.
  - 비율 `unrelated_pair_collision`은 support가 0일 때 분모를 1로 바꿔 계산하므로 읽지 않는다.
  - 어느 run이든 `unrelated_pairs` = 0이면 NOT ESTABLISHED다.
  - support가 있으면 TC 합 ÷ BASE 합을 계산한다. 같은 데이터셋에서는 두 arm의 DB와 label이 같아 support도 같다.
    - BASE 합이 0이고 TC 합도 0이면 정의된 0과 0이므로 통과다.
    - BASE 합이 0이고 TC 합이 0보다 크면 불통과다.
- 새 수치 문턱이나 최소 support는 추가하지 않는다.

## A5. tau smoke 문구 (감독 tau_smoke 의견)
- `check_tcx.py`의 항목 이름 "centered dynamic temperature live in the real first training step"은 이렇게 읽는다: **"source에 근거한 CPU replay 증거(e004 checkpoint에서 실제 trainer의 첫 학습 step을 재생하고, optimizer step 전에 멈춤)"**.
- 원래 GPU 첫 batch의 기록이 아니다. 0이 아닌 gradient나 τ 사용을 직접 확인한 것도, 성능의 원인을 시험한 것도 아니다. τ 분위수는 서술용이다.
- checker 파일은 smoke 전에는 pin되어 있어 고치지 않는다. 다음 버전을 만들 때 문구를 바꾼다.
