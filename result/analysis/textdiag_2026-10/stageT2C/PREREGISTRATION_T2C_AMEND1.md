# T2C 사전 등록 AMEND1 — 해석 한계와 실행 분리의 명확화 (2026-11-29, 결과 전; 규칙 변경 없음)

**근거.**
- `PREREGISTRATION_T2C.md` 159a8c9d(읽기 전용)를 보완한다.
- 감독 groundeddna-27의 해석 한계 지시와 최종 패키지 요구(coordinator 전달, 2026-11-29)를 반영한다.
- 새 지표, 규칙, arm은 없다. §2의 규칙, §4의 끝점, §5의 판정 항목과 기준값은 그대로다.

## 1. 해석 한계 (§5 판정과 결과 문구에 그대로 붙인다)
1. **무작위 대조 R:** R은 후보를 무작위로 고르고, 그 후보의 거리로 가중치를 **다시 계산한다**. 그래서 W − R은 후보 선택과 섞는 세기를 함께 바꾼 차이다. 순수한 "이웃 선택" 효과가 아니다.
2. **M1·M2와 G1의 지표 차이:** M1과 M2는 near-E1(Hamming ≤ 1)을 보고, G1은 정확 공유의 precision을 본다. 그래서 통과하더라도 다음 두 가지는 말할 수 없다.
   - near-U1이나 near-precision이 나빠지지 않았다는 것
   - near 일치의 선택성이 좋아졌다는 것
   - near 지표 세 개는 모두 보고만 한다.
3. **G3의 범위:** G3는 own-slot B층 AP만 본다. 자기 slot 우위(own − 다른 local slot 평균)는 보고용 값이다. G3를 통과해도 slot 특이성이 유지됐다는 증명이 아니다.
4. **선형성 gate의 범위:** 선형성 gate(≤ 1e-5)는 head의 **float64 사본**에 float64 입력을 넣어 잰다.
   - 실제 float32 경로의 차이는 따로 기록만 한다(`linearity_float32_max_abs_observed`).
   - codon은 언제나 실제 float32 head가 만든다.
   - K1 재현 gate(offline K1 raw = hook raw)와 code 일치 gate(BIOG(K1) = SR q_dna / g_dna = wrapper final)는 선형성 gate와 별개다.
5. **R의 pooled 지표:**
   - R의 E1 / U1 / precision은 세 draw의 query별 count를 평균한 pooled count의 비율이다. 세 precision의 평균이 아니다.
   - R의 AP는 query별로 세 draw를 평균한다.
   - 구간은 query 행 bootstrap이므로, 고정된 gallery와 고정된 세 draw에 조건부다.
6. **"중간 codon"의 정의:** d_H(mix, c(k1)) + d_H(mix, c(k2)) = d_H(c(k1), c(k2))이다. 두 codon 사이의 최단 Hamming 경로 위에 있다는 뜻이고, 끝점 c(k1)과 c(k2)를 포함한다. 엄밀한 내부점이라고 부르지 않는다.
7. **NA 처리(§5 "NA는 통과가 아니다"의 구현):**
   - M1과 M2는 개수 항목이라, 값이 없는 축은 통과 축으로 세지 않는다.
   - G1과 G3는 판정 축 중 하나라도 값이 없으면 NOT ESTABLISHED이다. G2는 legacy 값이 없으면 NOT ESTABLISHED이다.
   - NOT ESTABLISHED는 통과가 아니다.
8. **O-p:** COCO O-p는 O의 민감도 분석이고 같은 slot 1을 읽는다. 판정에는 넣지 않고 모든 값을 보고만 한다.

## 2. smoke와 본 실행의 분리 (두 번의 별도 확인)
- **smoke** (`run_t2c.sh smoke` → `out/smoke1`):
  - CURRENT_coco만 돈다: preflight → 추출 → 채점 → 출력 상한 → 실행 후 PIN 확인 → `SMOKE_OK.json`.
  - SMOKE_OK.json에는 다음을 기록한다: 채점 pass, 추출 gate 전체, PINS_T2C / manifest / runner의 sha, 추출 npz sha, 선형성 두 값.
  - verdict는 내지 않는다. smoke 결과의 수치는 판정에 쓰지 않는다. 보고에는 gate와 실행 시간만 적는다.
- **본 실행** (`run_t2c.sh main` → `out/run1`):
  - `out/smoke1/SMOKE_OK.json`이 pass이고, 지금과 **같은** PINS_T2C / manifest / runner sha를 가질 때만 시작한다. 아니면 rc 6이다.
  - 6 entry를 manifest 순서로 모두 다시 돈다. smoke 출력은 재사용하지 않는다.
  - CURRENT_coco 추출 npz sha가 smoke와 같은지 기록한다. 이것은 관측이고 gate가 아니다.
  - 그다음 verdict를 내고, 마지막으로 PIN을 확인한다.
- 각 모드는 한 번만 실행한다. 출력 폴더가 이미 있으면 거부한다(rc 4).
- 첫 실패에서 멈추고, 출력은 지우지 않는다. 재시도하지 않는다. 원인을 먼저 보고한다.

## 3. 실행 identity, 중단, 자원 한계
- **identity:**
  - 실행 전 PIN 전체 verify(`sha256sum -c`), manifest sha = runner의 MAN_SHA, manifest 순서를 확인한다.
  - entry마다 checkpoint bytes, SR codes, config.pt binding, 5-slot build, runtime assert를 본다.
  - 추출 process와 채점 process의 import trace가 PIN에 같은 sha로 있어야 한다.
  - 실행 뒤 PIN을 다시 확인한다.
- **중단 조건:** gate 실패, timeout, 출력 상한 초과, PIN 변경. 각각 rc가 다르다. 실패가 나면 그 뒤 단계는 시작하지 않는다.
- **자원 한계:**
  - CPU만 쓰고(`CUDA_VISIBLE_DEVICES=`), thread는 8(OMP / MKL)이다.
  - timeout: preflight 900 s, 추출 3600 s, 채점 3600 s(8 workers), verdict 600 s. 모두 kill-after를 둔다.
  - 출력 상한은 entry당 2 GiB다(삭제는 하지 않는다).
  - 학습과 GPU는 쓰지 않는다. 공식 test는 쓰지 않는다.

## 4. 결과 문구 (미리 고정)
- **base마다** 둘 중 하나만 쓴다: "기제 확인(학습 arm 후보)" 또는 "기제 미확인". CURRENT와 CPD는 합치지 않는다.
- "기제 확인"일 때는 이렇게 쓴다: "top-1로 학습된 checkpoint에서 추론 때만 top-2 가중합을 적용한 what-if에서, 사전 등록한 M1, M2, G1, G2, G3가 COCO와 NUS에서 모두 성립했다."
  - 그리고 §1의 한계 1–3을 덧붙인다.
  - "개선", "채택", "공유 문제 해결"이라고 쓰지 않는다. 학습 arm은 사용자가 결정한다.
- "기제 미확인"일 때는 실패한 항목과 축을 적는다. 이것이 학습 arm의 기각은 아니라는 점(사전 등록 §7)을 덧붙인다.
- 모든 결과에 붙인다: seed 42 하나, validation, 보정 전 구간, 탐색적 점추정, scientific_goal_met=false.
