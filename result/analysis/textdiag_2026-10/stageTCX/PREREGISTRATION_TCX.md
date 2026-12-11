# TCX 사전 등록 — CPD 위의 centered dynamic τ, 세 데이터셋 × 3 seed, 주 endpoint와 긴 endpoint (2026-11-28)

**근거.**
- 사용자 지시(11-28 19:2x)
  - 제안서 v2.1(`docs/research_supervision_20261031/next_experiments_proposal_20261128.md`, ef708f9d) 기반 착수
  - "긴 길이의 epoch을 추가해서 확인해보는 실험도 앞으로는 적용"
- 감독 v13 검토(`result/research_supervision_20261113/v13_TCX_length_plan_review_20261128.json`, aab2be64)
- 이 문서는 첫 학습 cell 전에 고정하고, PINS_TCX.txt에 pin한다.
- 결과를 본 뒤 규칙·지표·endpoint·기준군을 바꾸지 않는다. 바꿀 일이 생기면 새 날짜의 amendment로 따로 쓰고, 이미 나온 결과에는 적용하지 않는다.

**유지하는 것.**
- 10-28 TC 판정과 TCRTSR 결과(COCO v6 base)는 닫힌 기록이며, 다시 분류하지 않는다.
- CPD 기준선을 유지한다.
- 봉인·공식 test는 쓰지 않는다. 사람 label은 평가와 진단 보고에만 쓴다.
- scientific_goal_met=false.

## 1. Arm, cell, endpoint

**두 arm** (생성기 `gen_tcx.py`, `--check` 62/62)
- BASE(ds, s) = CURRENT(ds, s) + `--routing_plan_detach_pool`
  - seed 42를 이 방식으로 만들면 11-24 CPD 명령과 바이트 단위로 같다.
- TC(ds, s) = BASE + `--cibhash_dynamic_tau_space centered`

**cell 18개**
- 데이터셋 COCO / NUS / Flickr × seed 42 / 43 / 44 × 두 arm.
- 데이터 분할은 P0 split seed 42로, model seed와 따로 고정한다.

**길이 — stop만 바꾼다**
- 모든 cell이 `--stop_after_epoch 59`이다.
- `-e 60`, `--lr_schedule_horizon 60`, Sinkhorn horizon(COCO 45, NUS·Flickr 10), 그 밖의 모든 token은 짧은 recipe와 같다.
- 모든 epoch schedule은 clamp된다(model 4078–4082, warmup류).
- 그래서 주 endpoint까지의 경로는 짧은 recipe와 같다고 기대한다. 이것은 §3의 nest gate로 확인하며, 가정하지 않는다.

**endpoint**

| 이름 | COCO | NUS | Flickr | 역할 |
|---|---|---|---|---|
| 주 endpoint (P) | e044 | e009 | e009 | 주 판정. 짧은 recipe의 stop |
| 긴 endpoint (L) | e059 | e059 | e059 | 별도 사전 등록 판정(§5.4) |
| 이른 endpoint | e004, e019 | e004 | e004 | 서술만 함. 판정 없음 |

- 예정 update 수(batch 64, drop_last; 설정상 계산값이며 실측 아님)
  - P: COCO 6,300 / NUS 1,470 / Flickr 700
  - L: COCO 8,400 / NUS 8,820 / Flickr 4,200
- epoch 수는 같아도 step 예산은 같지 않다.
- best epoch는 고르지 않는다.
- final checkpoint(root)는 이제 e059이다. P 결과는 반드시 `epoch_ckpt/e{P}`에서 읽고, root로 대신하지 않는다.

## 2. smoke (cell 전에 1회, `run_tcx.sh smoke "G1 G2"`)

**tau smoke**
- TC(coco, 42)를 epoch 0–4까지 돈다.
- 그다음 `stageWD/fidelity_harness.py`(CPU, e004 checkpoint에서 실제 trainer의 첫 학습 step을 재생)를 돌린다.
- 이어서 `stageSR/tcrt/tau_evidence.py`로 T1–T4를 확인한다.
  - T1: parse된 args
  - T2: 유한한 `text_part_centered` [B, 5, D]
  - T3: slot마다 공통인, 0이 아닌 offset
  - T4: 유한한 NT-Xent
- τ 분위수는 보고만 하며 gate가 아니다.

**nest smoke**
- BASE(flickr, 42)를 stop 14(epoch 0–14)로 돈다.
- nest gate(§3)로 11-24 CPD Flickr s42 run의 epoch 0–9와 비교한다.
- 이 smoke가 검증하는 범위는 Flickr s42 경로 하나뿐이다.

**smoke 통과 조건**
- 두 cell 모두 rc 0.
- `check_tcx.py smoke`의 run 검사 전부 통과.
- tau_evidence pass, nest_smoke pass.
- 실행 전후 PIN 일치.

smoke가 통과한 뒤 결과를 보고하고, 감독 확인을 받아 cells를 1회 돌린다(`smoke_gate_tcx.py` G1–G5).

## 3. 재현 gate (nest gate, `nest_gate.py`) — 실행 전에 고정

**대상**
- cells: 세 데이터셋 BASE s42 run(stop 59)과 11-24 CPD s42 run을 주 endpoint까지 비교한다.
- smoke: Flickr BASE s42 stop 14 run과 같은 기준을 epoch 0–9까지 비교한다.

**기준 run (출처 고정, PINS_TCX에 바이트 hash)**
- COCO: `result/261124+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42+bs+64+e+60+proj_lr+0.001`
- NUS: `result/261124+nuswide_setting1_td1_nus_V6fK64apG0PSCPD_N9_s42+...`
- Flickr: `result/261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42+...`
- 위 run들의 args.txt, log.csv, epoch_ckpt e004…e{P}(+ runtime sidecar)가 pin 대상이다.

**비교 항목 (모두 만족해야 통과)**
- N1: log.csv header가 같다(열과 순서).
- N2: 기준은 epoch 0..P 행만 가진다. 새 run은 0..P 행을 순서대로 가진다(그 뒤 행이 더 있어도 된다).
- N3: 0..P의 모든 행이 모든 열에서 문자열로 같다. float 해석이나 허용 오차는 두지 않는다. log.csv에는 시간 열이 없어서 제외하는 열도 없다.
- N4: e004, e009, … ≤ P의 epoch checkpoint가 `compact_save.check_equal`로 같다. 같은 key와 비트 동일한 tensor를 뜻하며, serialization hash가 같을 필요는 없다.
- N5: 새 run의 각 epoch checkpoint 바이트가 자기 runtime sidecar sha와 같다.

**명시적 예외**
- args.txt는 nest gate가 아니라 `check_tcx.py`에서 본다.
- 기준과 달라도 되는 key는 path, date, tag, stop_after_epoch, random_seed, cibhash_dynamic_tau_space뿐이다.
- 기준에 있는 key가 새 run에 없으면 실패다. 새 key는 목록으로 보고하고, 두 arm에서 같은 값이어야 한다.

**입력 closure**
- 학습 source 80개(stageBB VTB2 추적 집합 76개와 harness, tau, gen_step, gen_seeds)
- CURRENT seed 명령 9개, 11-24 CPD 명령 3개
- 세 cache(visual_tokens 배열 제외), CLIP snapshot
- 위 파일은 모두 PINS_TCX.txt에 있다.

**양성·음성 대조 (11-28, 실제 기록을 읽기만 함)**
- 양성 1: TCRT B26 s42와 10-22 base s42를 e044까지 비교 → PASS.
- 양성 2: TCRT TC26 s42(stop 44)와 TC26SMK(stop 4)를 e004까지 비교 → PASS. stop만 다를 때의 nest를 실제 기록으로 확인했다.
- 음성 1: TC26 vs B26 → FAIL(N3, N4).
- 음성 2: B26 s42 vs 10-22 s43 → FAIL.
- 음성 3: 기록 한 칸만 바꾼 사본 → FAIL, 다른 epoch 2를 지목.

**실패하면**
- runner가 rc 15로 끝난다.
- TC arm을 읽지 않고, 멈춰서 원인을 보고한다.
- 기준군을 새로 정의하지 않는다. NUS나 COCO에서 실패하면 그 데이터셋의 짝 비교도 읽지 않는다.

## 4. 채점 (학습 뒤 별도 패키지·별도 감독 확인; 범위는 지금 고정)

**SR 추출 63개**
- 짝 대상 60개
  - COCO: 6 run × {e004, e019, e044, e059} = 24
  - NUS: 6 × {e004, e009, e059} = 18
  - Flickr: 6 × {e004, e009, e059} = 18
- CTRL 3개: 데이터셋마다 11-24 CPD s42 주 endpoint checkpoint를 다시 추출한다. SR attempt-2 code와 모든 배열이 비트 단위로 같아야 하고, legacy 값도 같아야 한다.
- 각 entry는 실행 전에 정적으로 확인한다: 파일 = runtime = manifest = PIN(11-26 TCSR rc 5의 교훈), source / args / input closure.

**짝 비교 30개**
- (TC_s − BASE_s), seed별, endpoint별로 비교한다.
- COCO 12개(4 endpoint × 3 seed), NUS 9개, Flickr 9개.

**모집단**
- validation query × opt_train gallery
  - COCO 1,000 / 9,000
  - NUS 1,050 / 9,450
  - Flickr 500 / 4,500
- Flickr의 추가 cache 1,500행은 제외한다.

**축**
- COCO: O / O-p / A / L. 판정에 쓰는 것은 O(slot 1), A(slot 3), L(slot 4)이다.
- NUS: object(slot 1), scene(slot 4).
- Flickr: provisional, 보고만 한다.
- 기존 schema를 아는 scorer 경로를 쓴다.

**검색 값 (endpoint별)**
- SR 추출이 그 endpoint의 epoch checkpoint에서 계산한 BIOG legacy mAP@R을 쓴다. `sr_score --compat`과 ≤ 1e-9로 같아야 한다.
- log.csv `eval_mAP_at_R`은 다른 값이라 판정에 쓰지 않는다(예: B26 s42 e044 .6029 대 BIOG .5896). 보고만 한다.
- root(e059) 값으로 대신하지 않는다.

**D-a (endpoint별)**
- 대상: 36 run × {P, L} = epoch checkpoint 72개.
- 채점기: `stageRA/collision_decomp.py`, BIOG `unrelated_pair_collision`(label을 공유하지 않는 쌍의 전체 code 충돌). `stageV7/u2_usage.py`(codeword 사용)는 보고만 한다.

**자원 (미측정 추정)**
- 추출 63 × 약 2.2분, 그리고 짝 점수와 D-a를 따로 센다.
- 출력 상한은 추출 2 GiB, D-a 200 MiB이다. 완료 후 확인한다.

## 5. 판정

### 5.1 목적과 두 판정의 관계 (결과 전 고정)
- **주 목적 = (나) "같은 의미 공유의 개선"**: 같은 요소를 가진 다른 이미지가 자기 slot codon을 더 공유하면서, 무관한 쌍의 공유는 늘지 않는 것. 연구 목표와 같은 방향이다.
- **(가) "선택성–공유율 절충"**: 따로 계산하는 이름 붙은 보조 판정이다.
  - (가)가 통과하고 (나)가 실패하면 결론은 "공유를 덜 하는 대신 더 정밀해진 절충"이다. 연구 목표의 근거로 쓰지 않는다.
- 두 판정은 항상 둘 다 보고한다.
- 어느 판정이 통과해도 자동으로 채택하지 않는다.
  - (나)가 통과하면 TC를 기본값으로 올릴지 사용자가 결정할 후보가 된다.
  - (가)만 통과하면 기본값 후보가 아니다.
- 결과를 본 뒤 유리한 쪽을 고르지 않는다.

### 5.2 지표와 집계 (endpoint X, 데이터셋 d, 판정 축 집합 A_d: COCO 3축, NUS 2축)

**own-slot AP**
- Δ = TC − BASE의 seed별 paired query bootstrap 구간이다(1,000회, seed 0, 보정 전). 표시는 다음과 같다.
  - ▲: lo > 0
  - ▼: hi < 0
  - ○: 그 밖
- 구간은 탐색용이며 검정이 아니다.

**own-slot E1, U1, precision**
- 정수 count에서 나온 점값이며, 구간은 없다.
  - E1 = P(같은 codon | 그 축 요소를 공유하는 쌍)
  - U1 = P(같은 codon | 공유하지 않는 쌍)
  - precision = P(공유 | 같은 codon)
- 분모가 0이면 NA이다. NA인 seed가 있는 축은 그 항목에서 "3/3 상승"과 "3/3 하락"에 모두 해당하지 않는다.
- support(S/E/J)는 그대로 보고한다. 새 최소 support 문턱은 두지 않는다.
- coverage는 보고만 하며 판정에 쓰지 않는다.

**"3/3"**
- 세 seed의 Δ가 모두 같은 부호라는 뜻이다. 기술 요약이며 seed 수준의 유의성이 아니다.

**"절반 이상"**
- ⌈|A_d| / 2⌉개 축 이상을 말한다. COCO는 3축 중 2축 이상, NUS는 2축 중 1축 이상이다.

**검색 guard**
- 3-seed 평균 BIOG mAP@R(TC) ≥ 3-seed 평균(BASE) − .008. 기존 guard를 그대로 쓴다.

**충돌 guard**
- 3 seed 합으로 TC의 unrelated_pair_collision ÷ BASE ≤ 1.00.
- 기존 screen의 "no-label 충돌 ≤ 기준" 규칙이다. 제안서 초안의 1.1배는 근거 없는 새 문턱이라 쓰지 않는다.
- 분모가 0이면 NA이고, 판정은 불통과로 본다.

### 5.3 항목

**(나) 주 판정: d에서 모두 만족**
- B1: ⌈|A_d|/2⌉개 이상의 판정 축에서 own-slot E1 Δ > 0이 3/3이다.
- B2: 어느 판정 축에서도 own-slot E1 Δ < 0이 3/3이 아니다.
- C1: 어느 판정 축에서도 own-slot U1 Δ > 0이 3/3이 아니다.
- C2: 어느 판정 축에서도 own-slot AP가 3 seed 모두 ▼가 아니다.
- C3: 검색 guard.
- C4: 충돌 guard.

**(가) 보조 판정: d에서 모두 만족**
- A1: ⌈|A_d|/2⌉개 이상의 판정 축에서 own-slot precision Δ > 0이 3/3이다.
- C1–C4는 (나)와 같다.
- E1은 내려가도 통과할 수 있다. 이것이 (가)가 허용하는 절충이다.

**데이터셋 집계**
- 판정 통과는 COCO와 NUS가 모두 통과한 경우다.
- Flickr는 같은 표로 보고만 한다.

### 5.4 endpoint와 상충 조합 (결과 전 해석)
- 주 판정은 P(COCO e044, NUS e009)에서만 내린다. 긴 판정은 같은 규칙을 L(e059)에 적용해 따로 내린다.

| P | L | 해석 |
|---|---|---|
| 통과 | 통과 | 두 길이 모두에서 성립한다. |
| 통과 | 실패 | recipe 길이에서는 성립하고, 더 길게 학습하면 유지되지 않는다. 후보 지위는 P 판정으로 정한다. L 실패를 함께 적고, recipe 길이는 바꾸지 않는다. |
| 실패 | 통과 | 긴 길이에서만 나타난 후보다. P 실패를 대체하지 않는다. 채택하려면 recipe 길이 변경(새 recipe)이 필요하고, 그것은 별도 확인(사용자 결정)의 대상이다. |
| 실패 | 실패 | 시험한 두 길이 모두에서 지지되지 않는다. |

- 길이 효과(BASE L − BASE P, TC L − TC P)는 보고만 한다.
- e004와 e019는 서술만 한다.
- 실패 시 해석: "시험한 CPD recipe에서 미리 정한 조건을 충족하지 못했다." 이것은 CPD 탓, 데이터셋 탓, TC 계열 일반을 가르지 못한다.

## 6. 범위 밖
- α 탐색, `transformed` 공간, 4 seed 이상, VB2D0와의 결합.
- horizon 변경(annealing 길이 변경)은 다른 개입이며, 이 등록에 없다.
- 추가 endpoint나 arm.
