# T2CT 사전 등록 — top-2 codeword 가중합 codon 입력, 학습과 추론 모두 (2026-11-29, 결과 전·학습 전에 고정)

**권한 근거와 상태**
- 사용자 결정: T2C 보고 직후 AskUserQuestion에서 "학습 arm 열기"를 골랐다. 이 결정은 회신 12:52 / 12:57에 기록했다.
- 감독 groundeddna-c8이 접수와 설계 결정을 했다.
  - 접수: `T2CT_owner_reported_authorization_intake_20261129.json` f3383d04
  - 설계 기술 검토: `T2CT_design_technical_review_20261129.json` b67220d8
  - 설계 과학 검토: `T2CT_design_science_review_20261129.json` dbb3fa93
- 이 문서는 초안 `DESIGN_T2CT_DRAFT_20261129.md`(a4058ffc, 보존)를 그 결정(D1–D4, T1–T5, S1–S5)으로 고정한 것이다. 초안과의 차이는 `PREREGISTRATION_T2CT_vs_DRAFT.diff`에 있다.
- 이 문서는 실행 허가가 아니다. shared-tree 적용, G-off, smoke, 27 cell, 채점은 각각 별도 패키지와 감독의 소진형 허가가 필요하다.
- 범위 밖: concat, student router 5a, 공식·봉인 test, 자동 채택. scientific_goal_met=false.

**묻는 것.** 학습과 추론 모두에서 local codon head가 두 최근접 codeword의 거리 가중 혼합을 받으면, 같은 요소를 가진 다른 이미지의 **정확한** own-slot codon 공유가 자기 base보다 늘어나는가.
- T2C(학습 없음)의 양성은 주로 근접(Hamming ≤ 1) 공유의 증가였다. 그것은 이 학습 arm의 결과를 예측하지 않는다.

## 1. 변경 계약 (flag 하나: `--codon_input_mix {top1, top2_weighted}`, 기본값 top1)

**규칙 W** — local slot 1–4에만 적용한다. slot 0은 top-1 그대로다.
- 순서
  - quantizer가 계산한 제곱 L2 거리를 stable 오름차순으로 정렬한다. 비활성 codeword는 +inf다.
  - 첫째 k1은 기존 argmin 배정과 같아야 한다. 다르면 forward가 RuntimeError를 낸다.
  - 둘째 k2는 활성 codeword만 될 수 있다.
- 거부(T1): 어떤 local 행이든 유한한 활성 후보가 2개 미만이면 RuntimeError를 낸다. 조용히 top-1로 바꾸지 않는다.
- 가중치
  - 유클리드 거리 d = √(제곱 L2)로 w1 = d2 / (d1 + d2), w2 = 1 − w1이다.
  - d1 = d2 = 0이면 w1 = 1이다.
  - 가중치와 거리로는 gradient가 흐르지 않는다.
- head 입력: x = z + sg(w1·C[k1] + w2·C[k2] − z). z는 quantizer 입력 token이다.
  - 보장하는 것은 dx/dz = I뿐이다(T2). x의 값이 top-1과 다르므로 손실 gradient의 크기와 방향은 달라질 수 있다.
  - 선택된 codeword, 가중치, 거리 쪽으로는 gradient가 없다.
- 계산 위치(T5)
  - `SemanticCodebookQuantizer.forward` 안에서 계산한다.
  - 두 codeword와 혼합 tensor를 이 호출의 EMA write와 revival 전에 실제 tensor로 만든다(gather 결과의 사본). mutable bank 참조를 들고 있는 방식이 아니다.
  - 반환은 별도 key `quantized_tokens_codon`이다.
  - 그대로 두는 것: slot 0, 기존 top-1 `quantized_tokens`, 배정 index, EMA 입력, commitment 경로.

**적용 경로(D1)**
- 이미지 codon 경로와 활성 text-DNA 경로에 같은 local 규칙을 쓴다(규칙의 대칭). 둘 다 같은 quantizer helper를 지난다.
- 다른 codeword 손실(xmodal_commit, text_code_kl 등)에는 기존 top-1 `quantized_tokens`를 그대로 준다.
- 바꾸지 않는 것
  - text 호출이 읽는 bank의 시점: 이미지 EMA 갱신 뒤
  - writer 순서: text 호출은 EMA를 쓰지 않는다. `--mm_ema`는 거부한다.
- 이 실험을 이미지 경로만의 효과로 설명하지 않는다.
- 적용 forward: 학습 view, validation, 추출·배포.

**validator(T3)** — flag on일 때 다음 조합을 거부한다. trainer의 seed 전 단계와 model 생성자, 두 곳에서 같은 함수로 막는다.
- global gate 켜짐
- `codon_input_source routed`
- `codon_residual_gamma > 0`
- text anchor
- hidden head, chunk LayerNorm
- Gumbel on
- BiHalf, tree / per_position head, position-specific head(·slots), full linear, position residual adapter, residual split·gate, chunk interleave
- cosine 거리
- gradient codebook, VQ bypass
- quant_center_local, pq_slot_subspace, U2 sphere / rigid bank, local_residual_quant
- concept label EMA / npz
- `--mm_ema`
- codeword-level codon 손실
- 고정 recipe: 공유 codon head(Linear(chunk, 4) 하나), `codon_bihalf off`.

**진단(D4)** — flag on에만 있다. 기본값에는 새 열, head 호출, RNG, 누적 buffer가 없다.
- log 열: `codon_mix_{img|txt}_{w1|changed}_s{1..4}`
  - w1 = 그 호출 행들의 평균 w1
  - changed = 혼합 입력의 raw 3-base codon(공유 선형 head의 argmax, BIOG 전)이 top-1 입력의 codon과 다른 행의 비율
  - 공유 head와 같은 logits를 내는 `decode_codeword`로 계산한다. forward hook과 RNG를 쓰지 않는다.
- 관측하는 forward
  - 학습: view 1 forward(첫 증강 view)의 이미지 호출과 text 호출
  - validation: 이미지 호출만. text 경로는 학습 forward에서만 돈다.
- 분모: 실제로 처리하고 관측한 행 수다(기존 R7 진단과 같은 count 방식). drop_last가 있으므로 dataset 길이를 쓰지 않는다. 관측이 없으면 NaN이다.
- 이미지와 text는 따로 기록하고, 섞어 평균내지 않는다.

**메타데이터.** 새 run의 args.txt에는 `codon_input_mix` key가 생긴다. 기본값 run이면 값은 top1이다. 이것은 허용된 새 metadata 항목이며, log.csv나 tensor 동일성과 혼동하지 않는다. flag가 없는 과거 args는 top1로 읽혀야 한다.

## 2. Arm, cell, endpoint (D2)

| 이름 | 명령 | 새 학습 |
|---|---|---|
| CUR-B | CURRENT(ds, s), `--stop_after_epoch 59` | 9 |
| CUR-T2 | CUR-B + `--codon_input_mix top2_weighted` | 9 |
| CPD-T2 | CPD(ds, s) + `--codon_input_mix top2_weighted`, stop 59 | 9 |
| CPD-B | TCX BASE N59 9개 재사용(§3 G-reuse) | 0 |

- 데이터셋은 COCO / NUS / Flickr, seed는 42 / 43 / 44다. 새 학습은 모두 27 cell이다.
- seed 42 결과를 보고 확장 여부를 정하는 단계는 없다. 기술 smoke와 identity gate는 성능 선별이 아니다.
- 길이: stop만 59로 늘린다. `-e 60`, lr horizon 60, Sinkhorn horizon(COCO 45, NUS·Flickr 10) 등 나머지 token은 짧은 recipe와 같다.
- endpoint
  - P(주): COCO e044, NUS·Flickr e009
  - L(긴): e059
  - 서술만: e004, COCO e019
  - best epoch는 고르지 않는다. P는 `epoch_ckpt/e{P}`에서 읽는다.
- 명령: TCX 생성기 방식(기존 seed 명령 + token)으로 만들고, 바뀐 token을 검사한다. CURRENT 명령 = TCX BASE 명령에서 `--routing_plan_detach_pool`을 뺀 것이다. 이 생성은 실행 패키지에서 고정한다.
- **launcher 순서(S4)**
  1. CUR-B 9개를 먼저 학습하고 G-nest를 확인한다.
  2. 그 뒤에 CUR-T2를 시작한다.
- CPD-T2는 자기 gate(G-off, G-mech)를 통과하면 별도 단계로 진행할 수 있다.
- 비용 추정: 학습만 약 3.8시간, 약 20.5 GiB다. TCX 기록에서 환산한 값이며 측정값이 아니다. gate와 채점 비용은 들어 있지 않다.

## 3. Gate (결과 전 고정; 실패하면 출력을 보존하고, 재시도·기준 변경을 하지 않음)

**G-src(합성, 이 패키지)**
- 집중 테스트와 mutant
- 기본값 off 동일성(state_dict와 forward 출력 tree)
- text / image 경로 계약
- 전체 suite: 원본 사본과 차례로 돌려 실패 집합을 비교한다.

**G-off(실데이터, 별도 허가)**
- 적용된 shared tree에서 flag 없이 Flickr CPD s42 epoch 0–4를 학습한다.
- 11-24 CPD Flickr s42와 비교한다: log.csv 0–4행이 문자열로 같고, e004 tensor가 `check_equal`로 같아야 한다.
- 이 gate 하나로 모든 데이터셋·seed의 동일성을 입증했다고 쓰지 않는다(S5). 나머지는 G-nest와 G-reuse가 맡는다.

**G-mech(smoke, 별도 허가)** — CPD-T2 Flickr s42, epoch 0–4. 비교 층위를 고정한다(T4).
- args.txt의 flag, 저장·복원한 args의 flag, 실제 model과 quantizer flag가 서로 같다.
  - flag가 없는 과거 args.txt를 실제 loader로 읽으면 top1이다.
- 학습 log의 진단 열이 유한하다. changed가 0보다 큰 slot이 있다. w1은 [.5, 1)이다.
- 같은 epoch(e004), 같은 순서·입력·eval 조건에서 두 층위를 따로 비교한다.
  - raw ↔ raw: 학습 tree의 validation forward raw codon과 SR 추출 도구의 raw codon
  - BIOG(raw) ↔ BIOG 추출
  - raw와 투영된 DNA가 같다고 요구하지는 않는다.
- 저장된 checkpoint에서 offline head에 w = (1, 0)을 넣으면 top-1 head 출력이 재현된다.
- non-finite 값이 없다.

**G-nest(S4; TCX nest gate N1–N5 상속)**
- CUR-B(ds, s)를 과거 CURRENT(ds, s)와 P까지 비교한다. 9개 조합 모두다.
- 기준 run(존재 확인함, 11-29)
  - COCO: `result/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s4{2,3,4}+...` (e004–e044 checkpoint, log 45행)
  - NUS: `result/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s4{2,3,4}+...` (e004, e009)
  - Flickr: `result/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s4{2,3,4}+...` (e004, e009)
  - 이 9개가 SR attempt-2 manifest의 CURRENT entry다.
- 비교 범위(manifest에 실행 전 고정): log.csv header와 0..P 행의 문자열, epoch checkpoint ≤ P의 `check_equal`, 새 run의 runtime sidecar.
  - args.txt 차이는 checker가 본다. 허용하는 차이는 path / date / tag / stop / seed와 새 metadata key `codon_input_mix=top1`뿐이다.
- 기준 누락이나 불일치는 기술 실패다. 보존하고 보고한다. 그 데이터셋·seed의 CURRENT 비교는 P와 L 모두 NOT ESTABLISHED다.
  - CUR-T2를 자동으로 진행하지 않는다. 과거 CURRENT로 CUR-B를 대체하지 않는다. 추가 학습 cell을 만들지 않는다.

**G-reuse(S5; CPD-B 재사용)**
- 대상: TCX BASE N59 9개(`result/261128+*CPDXB_N59_s4{2,3,4}+...`, P / L / 이른 endpoint checkpoint 모두)
- 출처를 실행 패키지에 고정한다
  - 원래 argv: `stageTCX/cmds/*CPDXB_N59*.cmd`
  - config.pt, runtime sidecar, 입력 cache identity
  - 학습 source: PINS_TCX의 핵심 5개(config, dataloaders, loss, model, train)는 이번 snapshot의 base와 바이트 단위로 같다(11-29 확인). CPD-T2와의 source 차이는 이 패키지의 diff뿐이다.
- 채점 패키지 계약
  - 재사용 기준군을 새 top1 추출기와 같은 모집단으로 다시 채점한다.
  - 이미 있는 TCX BASE 고정 출력(TCX 채점의 SR code)과 DNA가 동일함을 확인한다.
  - 근거가 없거나 이 bridge가 실패하면 그 비교를 멈추고 보고한다. 새 baseline 학습을 임의로 추가하지 않는다.

## 4. 채점 (학습 뒤 별도 패키지; 범위만 지금 고정)
- SR 채점 도구, attempt-2 모집단(COCO 1000/9000, NUS 1050/9450, Flickr 500/4500, Flickr provisional)을 쓴다.
- CTRL: 기존 CURRENT s42와 CPD s42의 P 재추출이 SR attempt-2 code와 비트 단위로 같아야 한다.
- 짝 비교: CUR-T2 − CUR-B, CPD-T2 − CPD-B. 같은 seed와 endpoint끼리 비교하고 base를 섞지 않는다.
- 지표
  - own-slot E1 / U1 / precision: exact와 near(최종 BIOG own-slot 3 nt Hamming ≤ 1)
  - own-slot AP와 own − other 우위(paired bootstrap 1,000, seed 0, 보정 전)
  - A층 축별 AP@R, label mAP@R(legacy와 tie-aware를 따로)
  - gallery unique, 무관 쌍 충돌(collision_decomp BIOG stage)
- T2 run의 추출은 args.txt의 flag를 읽어 혼합 forward로 code를 만든다. 이것은 G-mech에서 확인한다.

## 5. 판정 (base마다, COCO·NUS 판정, Flickr 보고만; TCX §5와 AMEND1 A2–A4를 그대로 상속하고 TC → T2, BASE → 자기 base로 이름만 바꾼다)

**지표와 집계(TCX §5.2 + AMEND1)**
- own-slot AP: seed별 paired 구간 ▲ / ▼ / ○
- E1 / U1 / precision: 정수 count의 점값
- "3/3"은 세 seed가 모두 같은 부호라는 뜻이다. "절반 이상"은 ⌈|A_d|/2⌉개 축이다.
- 판정 축: COCO {O, A, L}(O-p는 서술), NUS {object, scene}
- **C3:** seed별 compat 검증(≤ 1e-9)을 통과한 endpoint BIOG legacy mAP@R의 3-seed 평균(T2) ≥ 3-seed 평균(base) − .008이다. log.csv의 eval_mAP나 tie-aware와 섞지 않는다.
- **C4:** BIOG stage의 `unrelated_colliding_pairs` count와 `unrelated_pairs` support를 쓴다.
  - 각 run의 support가 0보다 커야 한다. 아니면 NOT ESTABLISHED다.
  - 3-seed count 합의 비 T2 / base ≤ 1.00이어야 한다.
  - base 합이 0이고 T2 합도 0이면 통과, base 합이 0이고 T2 합이 0보다 크면 실패다.
  - 비율 열은 읽지 않는다. 새 최소 support는 두지 않는다. A2에 따라 ≤ 1.00은 이 연구에서 새로 정한 사전 선택이다.
- **NA(A4)**
  - 양의 증거(B1, A1, B1′)에서 NA seed가 있는 축은 3/3으로 세지 않는다.
  - 보호 조건(B2, C1, C2, C3, C4와 near의 C1′)에서 필요한 값이 NA이면 NOT ESTABLISHED이고, 불통과로 본다.

**(나) 주 판정 — exact 공유 개선.** d에서 다음을 모두 만족해야 한다(TCX §5.3).
- B1: 절반 이상의 축에서 exact E1 Δ > 0이 3/3
- B2: 어느 축에서도 exact E1 Δ < 0이 3/3이 아님
- C1: 어느 축에서도 exact U1 Δ > 0이 3/3이 아님
- C2: 어느 축에서도 own AP가 3 seed 모두 ▼가 아님
- C3, C4

**(가) 보조 — 선택성.** A1(절반 이상의 축에서 exact precision Δ > 0이 3/3) + C1–C4.

**(나′) 보조 — 근접 공유(S2).**
- B1′ / B2′: B1 / B2를 near-E1(최종 BIOG own-slot 3 nt Hamming ≤ 1)로 바꾼 것
- C1′: C1을 near-U1로 바꾼 것
- C2, C3, C4는 공통이다(own AP, BIOG legacy, whole-code exact 무관 충돌).
- 축과 NA 정책은 같다. near precision과 own − other는 따로 보인다.

**데이터셋 집계.** COCO와 NUS가 모두 통과해야 그 판정이 통과다. Flickr는 같은 표로 보고만 한다.

**endpoint.** P와 L은 따로 판정한다. TCX §5.4 표로 해석한다. e059의 양성이 P 실패를 대체하지 않는다.

**문구(A3, S3)**
- (나) 통과: "공유 개선 조건 충족(사전 등록 screen 기준)"
- (가) 통과 + (나) 실패: "선택성 조건 충족, 공유 개선 조건 미충족"
- (나′) 통과 + (나) 실패: "근접 공유 조건 충족, 정확 공유 개선 조건 미충족". 실패한 조건을 함께 쓴다. "근접 공유만 늘었다"고 단정하지 않는다. exact가 일부 올라도 축 수, 3/3 일관성, guard 때문에 실패할 수 있다.
- B2, C1, B2′, C1′의 통과는 3/3 악화만 막는다. 2/3 악화까지 막는 보장이 아니다. 판정과 함께 축·seed별 값, 부호, support를 싣는다.
- 결과를 본 뒤 유리한 판정을 고르지 않는다. 자동 채택은 없고, 기본값 변경은 사용자가 정한다.
- 실패할 때의 해석: "시험한 recipe·혼합 규칙에서 미리 정한 조건을 충족하지 못했다." 이것으로 top-2 계열 전체나 concat을 판정하지 않는다.

## 6. 범위 밖
- concat(입력 차원 변경), 정규화하지 않은 합, 혼합 규칙·온도 탐색, top-k > 2
- student router 5a
- 4 seed 이상, 다른 arm과의 결합, horizon 변경, 추가 endpoint
- 공식·봉인 test
- 기존 T2C smoke/main 허가는 소진됐고, 재사용하지 않는다.
