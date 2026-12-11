# T2C 사전 등록 — top-2 codeword 가중합 codon 입력, 학습 없는 what-if (2026-11-29 05:0x KST, 결과 전에 고정)

**사용자 지시.**
- 11-29 제안 원문: "codeword → (continuous) codon으로 linear layer를 통과하여 생성될 때, 기존에는 top-1 codeword로 결정됐다면, 내 제안에서는 top-2 codeword를 합/가중합/concat 해서 layer를 통과하는 것"
- 결정: "1. 진행"(top-2 codeword 안을 학습 없는 what-if부터), "2. NO"(student router 5a는 열지 않음)
- base: CURRENT와 CPD 둘 다(11-29 결정). 두 base의 결과는 합치지 않는다.

**성격.** 학습 없는 진단이다.
- top-1로 학습된 checkpoint에서 codon head 입력만 바꾼다. 그래서 학습 arm의 결과를 예측하지 않는다.
- 결과가 음성이어도 학습 arm을 기각하지 않는다. 양성이어도 학습 arm의 효과를 입증하지 않는다.
- 묻는 것은 하나다. "이 head·codebook 기하에서 top-2 섞기가 같은 요소 쌍의 codon을 같거나 가깝게 만드는가."

## 1. 고정 사실 (source와 args에서 확인)
- 현재 recipe의 codon 경로(CURRENT와 CPD 공통):
  - slot token z_m의 top-1 codeword를 고른다(제곱 L2, 유클리드 VQ).
  - STE 값 C_mk1이 그대로 `CodonHead`에 들어간다. `codon_input_source quantized`, `disable_global_gate True`이므로 global codeword를 더하지 않는다. MAQ R1 gate로 확인했다.
- `CodonHead`의 구조:
  - D를 3 chunk로 나누고, 공유 Linear(chunk, 4)를 적용한 뒤 argmax한다.
  - LayerNorm, hidden layer, residual, text anchor는 없다(`codon_chunk_layernorm False`, `codon_head_hidden_dim 0`, `codon_residual_gamma 0`, `codon_text_anchor False`).
  - Gumbel은 off다.
  - 따라서 w1 + w2 = 1이면 logits(w1·C1 + w2·C2) = w1·logits(C1) + w2·logits(C2)이다.

## 2. 규칙 (local slot 1–4에만 적용; global slot 0은 top-1 그대로)
- 거리: quantizer가 낸 제곱 L2 거리에 √를 취한 유클리드 거리 d. 활성 codeword만 쓴다.
- k1, k2: 가장 가까운 두 활성 codeword. 동점은 stable 정렬이고, k1은 기존 배정과 같아야 한다(gate).
- **주 규칙 W (가중합):** w1 = d2 / (d1 + d2), w2 = d1 / (d1 + d2). 조절할 값이 없다. d1 = d2 = 0이면 w1 = 1이다.
  - head 입력: x = z_m + ((w1·C_mk1 + w2·C_mk2) − z_m). MAQ와 같은 STE 산술이다.
- **보조 규칙 E (같은 비율, 사용자 안의 '합'):** w1 = w2 = .5.
  - 정규화하지 않은 합 C1 + C2는 head의 bias 때문에 정의가 달라지므로 쓰지 않는다.
- **concat**은 head의 입력 차원이 바뀌므로 학습 없이는 시험할 수 없다. 범위 밖이다.
- **무작위 대조 R:** k2 대신 k1이 아닌 활성 codeword를 균등하게 하나 뽑고, 그 거리로 W와 같은 가중치를 계산한다.
  - draw 3개를 쓴다.
  - RNG: `np.random.default_rng([DSID, BASEID, SIDE, draw, row, m])`. DSID는 coco 1 / nus 2 / flickr 3, BASEID는 CURRENT 1 / CPD 2, SIDE는 query 0 / gallery 1이다. label은 보지 않는다.
- **적용 범위:** query(validation)와 gallery(opt_train) **양쪽 모두** 같은 규칙으로 code를 만든다(사용자 지시). 이미지당 code는 하나이고 길이는 15 nt 그대로다.
- **최종 code:** 섞은 raw 15 nt(global raw + local 4)를 기존과 같은 BIOG global-first 투영(`slot_aware_projection.batch_global_first`)에 통과시킨다.

## 3. 대상
- base 2개 × 데이터셋 3개 = checkpoint 6개.
  - CURRENT s42: SR attempt-2 code와 같은 checkpoint.
  - CPD s42: 11-24 CPD = TCX BASE s42.
  - endpoint: COCO e044, NUS e009, Flickr e009.
- 모집단: SR attempt-2와 같다.
  - COCO 1000 / 9000
  - NUS 1050 / 9450
  - Flickr 500 / 4500(provisional, 보고만)
- CPU만 쓰고 학습은 없다. 공식 test는 쓰지 않는다.

## 4. 끝점 (base별, 데이터셋별)
- **slot 단위 (own slot):** COCO O·O-p→1, A→3, L→4. NUS object→1, scene→4.
  - E1 = P(같은 codon | 같은 요소), U1 = P(같은 codon | 무관), precision = P(같은 요소 | 같은 codon). 이것이 정확 공유다.
  - near-E1 / near-U1 / near-precision: 같은 정의에서 "같은 codon" 대신 "own slot 3 nt의 Hamming ≤ 1"을 쓴다.
  - own-slot B층 AP와 자기 slot 우위(own − 다른 local slot 평균)를 함께 본다.
- **전체 code:** A층 축별 AP@R과 label mAP@R(legacy 기준과 tie-aware 기준, 두 정의를 그대로 적는다).
- **기제:**
  - local codon 중 top-1 codon과 달라진 비율(slot별, w1 구간별)
  - 달라진 codon 중 "중간 codon" 비율: d_H(mix, c(k1)) + d_H(mix, c(k2)) = d_H(c(k1), c(k2))
  - BIOG 투영이 바꾼 비율
  - gallery unique 비율
- **비교:** (i) W − K1(원래 code), (ii) W − R(draw 3개 pooled), (iii) E − K1(보조).
  - 구간: query 행 paired bootstrap 1,000회(seed 0)이고 보정 전이다.
  - pair 지표는 query별 count를 합한 값을 bootstrap한다.

## 5. 판정 (기제 확인 여부; 학습 arm은 사용자 결정)
판정 대상은 COCO와 NUS이고, base마다 따로 판정한다. 축 집합 A_d는 COCO {O, A, L}(O-p는 O의 민감도라 판정에서 뺀다), NUS {object, scene}이다. h = ⌈|A_d| / 2⌉.
- **M1 이웃 특이성:** W − R의 Δnear-E1 구간 하한이 0보다 큰 축이 h개 이상.
- **M2 원래 대비 공유:** W − K1의 Δnear-E1 구간 하한이 0보다 큰 축이 h개 이상.
- **G1 선택성:** W − K1의 Δprecision(정확) 구간 상한이 0보다 작은 축이 없다. 구간이 0을 포함하면 통과다.
- **G2 검색:** legacy mAP@R(W) ≥ legacy mAP@R(K1) − .008.
- **G3 자기 slot:** W − K1의 own-slot B층 AP 구간 상한이 0보다 작은 축이 없다.
- 결과 표기:
  - COCO와 NUS 모두 M1·M2·G1·G2·G3 통과 → "기제 확인(학습 arm 후보)"
  - 그렇지 않으면 → "기제 미확인"
  - NA는 통과가 아니다.
- 보조 규칙 E와 Flickr는 보고만 한다.
- 자동 채택은 없다. 학습 arm은 결과를 보여 드린 뒤 사용자가 정한다. scientific_goal_met=false.

## 6. 대조와 중단 조건 (실패하면 출력 없음, 재시도 없음)
- **K1 재현:** w = (1, 0)이면 offline head 출력이 hook에 기록된 raw codon과 같아야 한다. BIOG final code는 SR attempt-2 q_dna / g_dna와 비트 단위로 같아야 한다(양쪽 모두).
- **k1 = 기존 배정 index**(MAQ R5와 같음). 상태 digest는 전후가 같아야 한다.
- 우리 legacy mAP@R(K1)은 V4 stored 값과 같아야 한다(≤ 1e-9).
- 선형성 검사: 섞은 logits = w1·logits(C1) + w2·logits(C2) (max |차| ≤ 1e-5).
- GDNA_NUM_SEMANTIC_PARTS=5, CUDA 없음, offline. PIN은 실행 전후에 확인하고, import trace를 남긴다.
- population/order 검사, query·gallery label 검사.

## 7. 해석 범위
- seed 42 하나, validation, 탐색적 점추정과 보정 전 구간이다.
- top-1로 학습된 head에서의 what-if이므로, 학습 arm(학습과 추론 모두 top-2)의 효과로 옮기지 않는다.
- near 공유(Hamming ≤ 1)는 정확 공유와 다른 지표다. 둘 중 유리한 것만 골라 쓰지 않는다.
- 이 진단은 이미지 사이의 공유 신호를 학습에 더하지 않는다. 경계 이미지의 표현 방식만 바꾼다.
