# MAQ 사전 등록 — query 쪽 다중 codeword 검색 진단 (2026-11-28, 초안 v1; 감독 검토 전)

**근거.**
- 사용자 지시(11-28 19:2x): 제안서 v2.1 기반 착수.
- 제안서 v2.1 §2(2순위 MAQ).
- 감독 MAQ 검토 `next_proposal_MAQ_review_20261128.json`(4a0c8cc3).

**성격.**
- 학습 없는 CPU 진단이다. 고정된 표현에서 query 후보를 넓혔을 때 의미 공유를 더 잘 되찾는지 본다.
- 다중 객체 분해의 해법이 아니고, baseline과의 우열 비교도 아니다.
- 원래 정의의 E1 / U1은 바뀌지 않는다. 저장 code가 그대로이기 때문이다.

**결과 전에 고정한다.** 결과를 본 뒤 규칙·예산·지표를 바꾸지 않는다.

## 1. 대상과 모집단 (제안서 §5 MAQ [미정] 고정)

**checkpoint.**
- CPD s42 세 데이터셋의 주 endpoint epoch checkpoint를 쓴다. SR attempt-2 CPD code를 만든 바로 그 파일이다.
  - COCO: `261124+…CPD_N44_s42…/epoch_ckpt/e044`. attempt-2 sidecar의 sha는 00b59de1…다.
  - NUS / Flickr: `…CPD_N9_s42…/epoch_ckpt/e009`.
- 실행 전에 확인한다: checkpoint 바이트 sha = attempt-2 sidecar `checkpoint_sha256` = 이 등록의 manifest.

**모집단.**
- attempt-2 CPD npz의 q_rows / g_rows를 그 순서 그대로 쓴다: COCO 1,000 / 9,000, NUS 1,050 / 9,450, Flickr 500 / 4,500.
- gallery는 attempt-2의 최종 BIOG code(`g_dna`, `g_slot`)를 바꾸지 않고 쓴다.
- annotation과 judged mask는 SR 계약 v2.1 scorer 경로를 쓴다. `sr_axes.build_axes`, `share_judged`.
- slot ↔ 축 대응: COCO는 slot 1 = O, 3 = A, 4 = L. NUS는 1 = object, 4 = scene. Flickr는 1 = object, 4 = scene이며 provisional이라 보고만 한다.

**TCX arm.** 이 manifest에 넣지 않는다.

## 2. 추출 (`stageMAQ/maq_extract.py`, BIOG wrapper 아래)

**실행 환경.**
- 명시적으로 강제한다: CPU(`CUDA_VISIBLE_DEVICES=` + 도구가 device "cpu"를 강제), eval, `HF_HUB_OFFLINE=1`, caption 없는 배포 forward(`encode_split`), OMP 8 thread.
- 데이터셋당 timeout은 3,600 s다.
- EMA는 eval에서 갱신되지 않는다. 도구는 실행 전과 후의 codebook buffer digest가 같은지도 확인한다.

**런타임 assert.** 기본값에 기대지 않고 실제 model 객체에서 확인한다.
- `disable_global_gate` True
- `codon_residual_gamma` 0
- `codon_text_anchor` False
- `codon_input_source` ≠ "routed"
- `quantizer.distance_mode` = "euclidean"
- `quantizer.sphere_local` False
- `quantizer.bypass` False
- `model.training` False

**hook.** 계산을 바꾸지 않는 관측 전용 hook이다.
- quantizer forward hook: 입력 z [B, 5, D]와 출력(STE token, 원 codeword, index, squared-L2 거리 [B, 5, 64], inactive는 +inf)을 기록한다.
- codon head 5개의 pre-hook(kwargs 포함): 입력 x와 residual / gamma / text_chunks를 기록한다.
- codon head forward hook: raw `base_indices` [B, 3]을 기록한다.

**codeword별 raw codon 표.**
- 모든 query, local slot m(1–4), codeword k(0–63)에 대해 head_m의 입력을 x = z_m + (C_{m,k} − z_m)로 만든다. 이것은 model의 STE 식과 같은 연산 순서다.
- 이 입력을 head_m(x, residual=None, gamma=0.0, text_chunks=None)에 넣어 raw codon T[q, m, k] (3 nt)를 얻는다. inactive codeword는 −1이다.

**추출 gate (모두 통과해야 저장한다).**
- R1 head 입력 = quantizer STE 출력: 5 slot 모두, 비트 단위로 같아야 한다. 이것이 개입 도달 지점의 관측 증거다.
- R2 모든 head 호출이 residual None, gamma 0, text_chunks None이었다.
- R3 원래 index로 다시 계산한 T[q, m, argmin]이 hook의 raw codon과 같다(모든 q, m). 강제 index 재현이다. 같은 계산에서 STE 입력도 hook 값과 비트 단위로 같아야 한다.
- R4 BIOG(원래 raw 15 nt) = wrapper의 최종 code = attempt-2 `q_dna`(모든 query, 비트 단위). 행 순서와 경로도 attempt-2와 같아야 한다.
- R5 top-1(거리 정렬의 첫 원소) = hook의 index.

**양성 대조.** 합성 head에서 index를 바꾸면 codon이 바뀌는 fixture를 테스트로 둔다. 실제 model에서는 다른 codeword가 같은 codon으로 합쳐지는 경우(many-to-one)가 정상이다. 그래서 gate로 두지 않고, 합쳐지는 수를 센다.

**저장.** npz와 sidecar.
- npz: 거리 [N, 4, 64] float32, 원래 index [N, 4], 표 T [N, 4, 64, 3] int8, 원래 raw [N, 15], 최종 [N, 15], global raw codon [N, 3], q_rows, q_paths.
- sidecar: checkpoint sha, wrapper 검증(`sr_codes.verify_biog_wrapper`), imported sources sha, buffer digest 전후, gate 결과.

## 3. 후보 규칙 (`rule_id`)

**거리와 정렬.**
- 저장 거리는 squared L2(d²)다(`config.py` 1258–1260, model 1265–1277).
- d²가 작은 순서로 정렬하고, 같으면 index가 작은 쪽을 앞에 둔다. inactive(+inf)는 고르지 않는다.

**최근접 규칙.**
- `k2`, `k3`: slot마다 앞의 2개 / 3개를 고른다. 원래 argmin이 항상 들어간다.
- `a105`, `a110`, `a120`: 유클리드 거리 d에 α를 적용한다. d_k ≤ α·d_0, 즉 d²_k ≤ α²·d²_0을 만족하는 codeword를 고른다.
  - slot당 최대 3개이며, 가까운 순서로 자른다.
  - d_0 = 0이면 d² = 0인 codeword만 고른다.
  - 후보 수가 query·slot마다 달라지므로 실제 개수를 기록한다.
  - 거리 비율은 후보를 고르는 휴리스틱이다. 보정된 confidence가 아니다.

**무작위 대조 `rand(rule)`.**
- query·slot마다 개수를 최근접 규칙과 같게 맞춘다. n개 = 원래 argmin + (n − 1)개다.
- 나머지 n − 1개는 원래 index를 뺀 active codeword에서 비복원으로 뽑는다.
- RNG: `np.random.default_rng([DSID, RULEID, draw, q_row, m])`. DSID는 coco 1 / nus 2 / flickr 3, RULEID는 k2 1 / k3 2 / a105 3 / a110 4 / a120 5다. label을 보지 않으며, 지금 고정한다.
- draw는 3회(0, 1, 2)다. 무작위 기준값은 세 draw의 pooled count 평균으로 계산한다.

**조합.**
- 네 local slot의 후보 집합을 데카르트 곱으로 조합한다. 최대 81개다. global codon은 원래 값으로 고정한다.
- 각 조합에 대해 raw 15 nt = [global raw codon, T[q, 1, k1], …, T[q, 4, k4]]를 만들고 `batch_global_first`(BIOG)를 적용한다.
- 실행하지 않은 서열은 만들지 않는다. 투영 뒤의 slot 결과를 다시 조합하는 일은 하지 않는다.

**단계별 중복 제거 수 (query 평균, 규칙별 기록).** codeword 조합 → local raw codon 조합 → raw 서열 → 최종 서열. 같은 명목 k라도 유효 후보 수는 다를 수 있다.

**자원.**
- BIOG는 서열 하나에 약 1.5 ms다(11-28 측정, 무작위 서열). 같은 raw 서열은 cache한다.
- 8 process 병렬로 돌린다. 데이터셋당 score timeout은 3,600 s다.
- 출력 상한은 데이터셋당 2 GiB이며, 완료 후 확인한다.

## 4. 추정량 (같은 judged 모집단)

**B층 (slot m, 대응 축 a).**
- hit(q, g) = g의 최종 slot-m codon ∈ C_m(q). C_m(q)는 q의 실행된 최종 후보 서열들의 slot-m codon 집합이다.
- 지표는 다음과 같다.
  - E = P(hit | share, judged)
  - U = P(hit | ¬share, judged)
  - precision = P(share | hit, judged)
  - lift = precision / base rate
- 분모가 0이면 NA이고, support를 함께 둔다.
- 이름에 `rule_id`를 붙여 원래 E1 / U1과 섞지 않는다.

**구간.** query 행 짝 bootstrap(1,000회, seed 0, 보정 전)을 쓴다.
- 각 replicate에서 TP / FP / share / judged count를 nearest와 각 random draw에 대해 합친다.
- 그다음 pooled 비율과 Δ = nearest − mean_draw(random)을 다시 계산한다.
- gallery는 고정 조건이다.

**K = 1 회귀 gate (score 단계).** 원래 code만으로 계산한 E / U / precision의 count가 SR attempt-2 CPD s42 score의 `pairs` count와 정확히 같아야 한다. A층 AP도 같아야 한다.

**A층.**
- dist(q, g) = q의 최종 후보 서열들 가운데 최소 Hamming.
- 축별 tie-aware AP@R(`sr_metrics.tie_ap_at_r`, 같은 R)을 query-macro로 계산한다. Δ는 기존 `paired_bootstrap`으로 구한다.

## 5. 읽는 규칙

**주 비교.**
- 대상: COCO, slot 1 / O, 규칙 `k2`, 명목 예산을 맞춘 pipeline 비교.
- 통계: ΔE와 Δprecision, nearest − random.
- 양성 결론은 두 구간의 하한이 모두 0보다 클 때만 낸다.

**그 밖.**
- 나머지 데이터셋·축·규칙과 A층은 모두 탐색적 보고이며, 다중 비교를 보정하지 않는다.
- 아무 구간 하나가 양수인 것을 성공으로 삼지 않는다.
- 유효 예산(최종 서로 다른 후보 수)은 nearest와 random을 나란히 보고한다. 이것만 맞춘 기하 비교는 이번에 하지 않는다.

**결론 문장.**
- 양성: "미리 정한 규칙과 예산에서, 이 고정 표현은 무작위 확장보다 의미 coverage·정밀도가 높았다."
  - 이 결론은 이 downstream pipeline만 지지한다.
  - VQ 경계 모호성이 원인이라고 말하려면 codeword와 raw codon 단계의 근거가 함께 맞아야 한다. 그렇지 않으면 원인의 위치는 특정할 수 없다고 쓴다.
- 음성: "시험한 조건에서 우세의 증거가 없다."
  - 원인 후보로 검정력, codon 합침, 투영, 예산, mask, checkpoint 품질을 함께 적는다.
  - 비국소적 흩어짐이나 이 계열 전체의 무효를 입증한다고 쓰지 않는다.

**P1과의 관계.** 이 결과로 P1의 성공 가능성을 확정하거나 기각하지 않는다.
