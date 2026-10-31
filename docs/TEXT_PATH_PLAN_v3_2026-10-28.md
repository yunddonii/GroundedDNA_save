# 텍스트 경로 계획 v3 (2026-10-28) — 가설·실험 지도와 실행 순서

> 원본: `~/.claude/plans/hidden-tinkering-pine.md` §00 (사용자 승인 2026-10-28). 이전 계획 v2 / v2.1: `docs/TEXT_PATH_PLAN_v2_2026-10-09.md` 및 같은 plan 파일의 §0 이하.

## 00. v3 — 가설과 실험 지도, 다음 순서 (2026-10-28)

### 00.1 Context
사용자 요청(2026-10-28):
1. plan detach 실험(1-1)을 SN/TC 다음에 실행한다.
2. sparse OT를 조사해 우리 연구에 맞게 다듬는 과정을 1-3과 B1 뒤에 진행한다.
3. 지금까지 어떤 가설을 세웠고, 어떤 실험으로 고치고 검증하는지를 진행 중인 실험까지 포함해 이 문서에 정리한다.

작업 규칙은 그대로다.
- 위치: worktree `/home/yschoi/gdna_textdiag`, branch `text-diag-2026-09`.
- 결과 기록: `docs/MODI_PROJECT_LOG.md`. 재개 파일: `result/analysis/textdiag_2026-10/STATE.md`.
- run 디렉터리는 메인 트리 `result/`에 둔다.

### 00.2 최상위 가설과 현재 위치
**H0.** 축별 caption(주 사물 / 슬롯 2 / 행동 / 장면)으로 지도하면 다음 세 가지가 성립한다.
- (a) slot m의 codeword·codon이 축 m의 요소를 담는다.
- (b) 이것이 caption 없는 배포 코드까지 전달된다.
- (c) 그 효과는 텍스트 덕분이다 (matched text-OFF 대비, P-TXT).

논문 주장 범위는 사물·장면 축, 주 데이터셋은 COCO·NUS다 (10-09 결정).

**현재 base:** v6 recipe `V6c1fK64apG0PS`(COCO N44) / `V6fK64apG0PS`(NUS, Flickr N9).
- 구성: axes_v6 caption, K64, anchor·plan student, G0, per-slot fixed-statistic centering(U).
- 수치는 val split, 3 seed 평균이다.

| | NUS | Flickr | COCO |
|---|---|---|---|
| val mAP@R (text-OFF) | .702 (.660) | .748 (.707) | .607 (.52) |
| Mean Slot Specificity | .72 | .50 | .55 |
| Slot Similarity (text-OFF) | .69 (.96) | .86 (.95) | .74 (.94) |
| Train-Deploy Agreement | .63–.66 | .65–.69 | .57 |

현재 위치:
- (a)와 (c)는 성립한다. P1–P5가 NUS와 COCO에서 통과했다.
- (b)는 부분적이다.
  - 배포 student가 흐리다 (patch 하나가 약 3개 slot에 들어감).
  - 약한 축이 있다: COCO 행동 .12, Flickr 조건 .31.

### 00.3 하위 가설 → 실험 → 결과
표기: ✓ 채택, ✗ 기각·철회, ◐ 근접·부분, ▶ 진행 중, ○ 예정.

| # | 가설 (문제 번호) | 실험 | 결과 | 상태 |
|---|---|---|---|---|
| H1 | 데이터셋마다 이미지에서 보이는 서로 다른 축의 caption이 있어야 slot이 갈린다 | S2 pilot, PD addenda O–Q, axes_v6 재구축, addenda V/W/X | v6 caption으로 P1–P5 통과 (NUS·COCO; Flickr는 P4 sunset만 실패) | ✓ |
| H2 | 각 slot anchor는 자기 caption만으로 정해져야 한다 | U (per-slot fixed-statistic centering) | 검색 그대로, 나빠진 축 없음 | ✓ |
| H3 | 배포 전달의 병목은 caption 없는 student가 흐린 것이다 (문제 1) | PD (student 도입), Y (scheduled sampling), Z·Z-C (D3), 추론 what-if (λ_b, top-p), 1-3 what-if (MX·AM) | 아래 목록 | ◐ |
| H4 | routing key가 caption이 말한 사물을 가리켜야 grounding이 생긴다 (문제 2) | AA, AB, AA2, DV | 아래 목록 | ◐ |
| H5a | slot이 비슷한 원인은 residual value 안의 이미지 요약이다 (문제 3) | AA2-DV | Slot Similarity 그대로 (.756→.754) | ✗ (원인 아님) |
| H5b | 원인은 cibhash다: 각 slot이 이미지 전체 정보로 자기 이미지를 식별해야 한다 (R2) | Stage R2 진단 (checkpoint 18개, 학습 없음) | slot 고유 성분만으로 .96–.99 식별. 9/9 seed에서 불지지 | ✗ (철회) |
| H5c | cibhash의 오답 후보에 같은 이미지의 다른 slot이 없어서, slot을 서로 떼어 놓는 압력이 없다 | **NEG (B1)**: 같은 이미지의 다른 local slot 6개(두 view)를 오답으로 추가 | slot은 거의 직교(배포 cos .74→.13)가 됐지만 mAP −.038, S4 −.13, 보조 사물 축 −.54. slot이 다르다고 slot별 의미가 생기지 않음 | ✗ (10-28) |
| H5d | pooling 경로의 gradient(하류 손실)가 plan을 흐린다. grounding 쪽을 가리키는 신호는 Wasserstein뿐이다 | **PDT (1-1)**: pooling에서만 plan detach | 근거: Wasserstein의 plan gradient는 r +.12, cibhash·t↔v는 ≈ 0. TV에서 pooling 경로가 student를 흐림 (patch당 slot +.22) | ◐ (10-29: 검색 +.023, Train-Deploy Agreement +.14, 장면 축 −.23으로 규칙상 ✗) |
| H6 | caption이 비슷한 이미지는 덜 밀어내야 코드가 caption 요소를 공유한다 (R1 계열) | t↔v (TV, DV-TV), **TC** (dynamic τ를 slot별 중심화 caption 기준으로) | 아래 목록 | ◐ (TC: 규칙상 ✗, 방향은 유망) |
| H7 | top-p mask 대신 sparse OT가 같은 희소화를 더 원리적으로 한다 | sparse OT 조사·적합화 (00.6); 학습 arm SOT (addendum SOT) | 학습 없는 배포 적용 (10-29): γ 10에서 S4 +.063 / +.014 / +.054, 검색 그대로, COCO 행동 축 −.23. 학습 arm SOT (10-29): S4 +.094, 검색 +.0135, slot cos −.086이지만 배포 plan은 희소해지지 않음 (patch당 slot −.005), 위치 근거는 나빠짐 (top-1 −.06, Slot CLIPScore 장면 −.52) | ◐ (10-29: 행동 축 −.22로 규칙상 ✗; 예측한 기제로는 작동하지 않음) |
| H8 | 검색과 slot 특이성은 반대로 움직인다 (문제 4) | LR1, LR2 | 검색이 오르면 S4가 떨어짐 | 사용자 판단 10-28: 감수할 trade-off. 검색 guard −.008은 유지 |
| H9 | COCO 행동 축에는 자기 영역이 없다 (문제 5) | 미시도. 후보 N2: 학습 없이 행동 slot에 주 사물 plan을 씌워 재채점 | — | ○ (보류) |
| — | 판정 방식 보완 (문제 6) | Slot CLIPScore 도구 (ρ .91 / .87) ✓. N3 제안: 배타 S를 공동 끝점으로, guard를 3 seed 중 2개 기준으로, paired bootstrap 사전 등록 | — | ○ |

H3 실험 결과:
- PD: K64ap student 채택.
- Y: Agreement는 올랐지만 학습 slot이 같아짐 → ✗.
- D3 (Z·Z-C): patch당 slot −.3 ~ −.46, S4는 오름. 그러나 미리 정한 기제 지표와 행동 축 guard 때문에 ✗ 또는 미확정 → ◐.
- 추론 knob (λ_b, top-p): 각 patch의 1순위 slot이 바뀌지 않음 → ✗.
- 1-3 what-if:
  - MX의 agreement는 student보다 .02–.04 낮다.
  - AM은 Slot Similarity를 teacher 수준으로 낮춘다.
  - 후속 채점 (10-28): MX와 AM 모두 검색은 비슷하지만 S4가 세 데이터셋 모두 크게 떨어진다 (MX −.15/−.25/−.15) → 채택 안 함 ✗. student가 codebook에 없는 축 정보를 routing에 넣고 있다.

H4 실험 결과:
- AA2가 가장 근접했다.
  - Object Entry .62 / .48, mAP +.024 ~ +.029.
  - 대신 장면 축 −.15 ~ −.22, unique −.05.
  - 규칙상 ✗.
- AA, AB, DV는 ✗.
  - DV에서는 student가 teacher를 따라오지 못했다.

H6 실험 결과:
- TV: 축 사이 이동이 생기고 student가 흐려짐 → ✗.
- DV-TV: 검색 guard에서 ✗.
- raw caption 기준 dynamic τ는 폭이 1.08–1.12배로 거의 효과가 없다.
- slot별 중심화 기준(TC)으로 바꾸면 폭이 1.28–1.49배다.
- TC 결과 (10-28): S4 +.044 (보조 사물 축 +.28), mAP +.007, slot 유사도 그대로. 그러나 기제 지표 Code-to-Word AP −.003, 장면 축 −.20 (seed 2개)으로 규칙상 ✗.

### 00.4 실행 순서 (사용자 결정 2026-10-28)
1. **✓ SN/TC (완료 10-28: 둘 다 규칙상 채택 안 함, MODI 참조)** (사전 등록: `stageV6/PREREGISTRATION.md` addenda SN, TC)
   - 진행 상황:
     - cell 6개가 21:30에 시작했다.
     - chain `vsntc_chain`은 rc 0으로 끝났다: suite18 새 실패 0, G1 재현 동일, smoke 통과.
     - post `vsntc_post`가 이어서 돈다: 채점, router, R2 probe, Slot CLIPScore, `summarize_sntc.py` → `SUMMARY_NEG_COCO.md` / `SUMMARY_TC_COCO.md`.
   - 판정: addendum TV 규칙. 기제 지표는 다음과 같다.
     - NEG: caption-routed slot-token cos의 Δ < 0.
     - TC: Code-to-Word AP의 Δ > 0.
   - 끝나면 MODI에 기록하고 보고한다.
2. **✓ 1-3 후속 측정 (완료 10-28: MX·AM 채택 안 함, MODI 참조)**
   - 대상: base finals (COCO N44 × 3; NUS·Flickr N9 × 3)에서 D / MX / AM 세 가지.
   - 지표: val mAP@R, unique, Mean Slot Specificity, Code-to-Word AP, Slot CLIPScore.
   - 방법: wrapper `stageRA/cwm_score.py`. 소스 변경 없음.
     - wrapper가 채점기보다 먼저 같은 `model_siglip2` 모듈을 import한다.
     - `SigLIP2SemanticOTModel.__init__` 직후 router를 patch한다 (`codeword_memory_whatif.py`의 `patch_router` 재사용).
     - patch는 caption 입력이 없는 forward(배포)에서만 작동한다.
     - 그 상태로 채점기를 `runpy`로 실행한다: `precheck/global_stratified.py`, `stageS2/d4d6_v6o.py`, `stagePD/offline_mideval.py`, `stagePD/codon_word_decoding.py`, `stageRA/slot_clipscore.py`.
     - wrapper와 채점기가 같은 모듈 객체를 쓰는지 assert한다.
   - 양성 대조: patch 없이 돌린 `offline_mideval`이 log.csv의 e044 eval mAP@R을 재현해야 한다.
   - GPU 사용: SN/TC cell이 끝난 뒤.
3. **✓ PDT (1-1) (완료 10-29: 장면 축 guard 하나만 실패, MODI 참조)**: 설계는 00.5.
4. **✓ sparse OT 조사·적합화** (10-29 완료: 조사·풀이·학습 없는 what-if·배포 적용 채점, 학습 arm SOT = addendum SOT COCO N44 × 3은 행동 축 guard 하나로 규칙상 채택 안 함, MODI 참조): 1-3 후속과 B1(NEG) 판정 뒤에 시작한다.
   - 조사와 학습 없는 what-if는 PDT cell이 도는 동안 snapshot 위에서 병행할 수 있다.
   - 학습 arm은 PDT 판정 뒤에 돌린다. 설계는 00.6.

### 00.5 PDT 설계 (H5d, 1-1)
- **변경:** flag `--routing_plan_detach_pool`을 추가한다.
  - 기본값 off. 이름은 구현 전에 grep으로 충돌을 확인한다.
  - local slot pooling에 쓰는 plan만 `.detach()`한다.
    - `model_siglip2.py`의 `torch.bmm(local_routing_matrix.transpose(1, 2), visual_tokens)` (현재 ~L5640).
    - 같은 plan을 읽는 sequential cross-slot residual pooling 분기도 포함한다.
    - 구현 때 `local_routing_matrix`를 쓰는 곳 전체를 grep한다.
  - 그대로 두는 것: Wasserstein (`models/semantic_router.py`의 `ot_cost = (P * cost).sum`), plan distill (teacher는 이미 detach), router 출력, top-p.
  - 결과: plan은 Wasserstein으로만 학습된다.
- **예측과 위험**
  - 예측: caption-routed plan의 grounding이 오른다.
  - 위험 1: base는 key = value다. 그래서 V를 통한 간접적인 plan 이동은 남는다.
  - 위험 2: text adapter가 pooling 경로의 gradient를 잃는다.
  - 위험 3: mAP가 떨어질 수 있다.
- **arm**
  - COCO N44 × 3 seed, base와 seed별로 짝지어 비교. 판정 규칙은 TV와 같다.
  - 기제 지표: caption-routed top-1 (GT 기준, top1_T)의 Δ > 0.
  - 보고만 하는 값: 배포 top-1, Object Entry Rate, patch당 slot, Slot Similarity, Train-Deploy Agreement, Wasserstein loss.
- **절차**
  1. 사전 등록.
  2. 코드와 tests.
     - 기본값이면 비트 동일.
     - flag를 켜면 pooling 경로 gradient가 plan·anchor·key에서 0이고, Wasserstein gradient는 남는다.
  3. sandbox mutant.
  4. full suite (pytest rc 확인).
  5. G1 재현 + 5-epoch smoke.
  6. cell 3개.
  7. post: `post_vsntc.sh`, `router_sntc.sh`, `summarize_sntc.py`를 arm 이름만 바꿔 복사한다. 원본과 diff를 확인한다.

### 00.6 sparse OT 조사·적합화 (H7)
1. **조사 (코드 없음)**
   - 대상 문헌:
     - Blondel, Seguy & Rolet (AISTATS 2018): quadratic 정규화, dual / semi-dual.
     - Liu, Puigcerver & Blondel (ICLR 2023): sparsity-constrained OT. MoE에서 patch를 expert에 배정하는 문제가 동기.
     - unbalanced 버전 후보 (예: quadratic penalty UOT; 원문 확인 필요).
     - sparsemax / entmax (Peters et al. 2019)와의 관계.
     - 미분 방법: unrolled vs implicit.
     - MoE 선례: Huang ACL 2024 (top-p routing), Clark ICML 2022 (S-BASE).
   - 산출물: 원문으로 확인한 비교표 (`stageSOT/LITERATURE.md`).
2. **우리 설정에 맞는 조건**
   - (a) patch마다 희소해야 한다 (patch당 slot ≈ 2 이하).
   - (b) slot 쪽 UOT 완화(λ_b 1)와 같은 성질을 가져야 한다.
   - (c) 4 slot × 196 patch × batch 64를 GPU에서 빠르게 풀 수 있어야 한다.
     - semi-dual 변수가 이미지당 4개뿐이다.
     - 그래서 행마다 sparsemax 형태의 투영과 몇 번의 반복으로 풀릴 가능성이 있다. 검증이 필요하다.
   - (d) Wasserstein 손실과 pooling에 대해 미분할 수 있어야 한다.
   - (e) plan의 정확한 0 때문에 student plan distill(KL)이 깨지면 안 된다 (smoothing 또는 L2 목표).
   - (f) 정규화 세기 γ를 cost 폭에 맞추는 규칙이 있어야 한다 (AA의 ε 교훈).
3. **학습 없는 what-if**
   - base checkpoint에서 "entropic + top-p" plan을 sparse OT plan으로 바꾼다. caption routing과 배포 모두에서 잰다.
   - 1-3 harness(`codeword_memory_whatif.py`의 router patch 방식)를 재사용한다.
   - 지표: patch당 slot, teacher와의 일치, Object Entry Rate, Slot Similarity.
   - γ는 현재 teacher의 patch당 slot(≈ 2)에 맞추는 값으로 고정한다.
4. **학습 arm**
   - "entropic + confidence-adaptive top-p → sparse OT"를 하나의 개념적 변경으로 사전 등록한다. top-p가 하던 희소화를 정규화가 대신하기 때문이다.
   - COCO N44 × 3 seed, 판정 규칙은 TV와 같다.
5. **논문 서술:** top-p mask를 선례 있는 sparse OT로 대체한다.

### 00.7 1-3 해석 기록 (MX / AM)
- **MX**
  - OT는 유지하고, cost만 1 − max_k cos(patch, slot m의 active codeword k)로 바꾼다.
  - 학습된 student 없이 codebook을 memory로 쓴다.
- **AM**
  - 같은 점수의 argmax로 patch를 slot 하나에만 배정한다. OT, 균형, top-p를 쓰지 않는다.
  - slot token은 그 slot에 배정된 patch들의 단순 평균이다. 이것을 **hard pooling**이라 부른다.
  - 원래는 OT plan의 가중치에 따라 patch 하나가 2–3개 slot에 나뉘어 들어간다. 이것이 soft pooling이다.
- **판단 (10-28 후속 채점 후 확정): MX는 채택하지 않는다.** 검색은 student와 비슷하지만 Slot Specificity가 세 데이터셋 모두 크게 떨어졌다 (S4 −.15 / −.25 / −.15). 아래는 채점 전의 판단 기록이다.
- **(채점 전) 판단: MX는 아직 채택 근거가 없다.**
  - 품질: student보다 낫지 않다. agreement는 −.02 ~ −.04이고, slot 유사도는 같거나 더 높다.
  - 채택 가치가 있다면 단순화다.
    - D3 기록에서 student 손실이 바꾼 것은 `free_router` 텐서 5개뿐이었다.
    - 그렇다면 MX로 바꿀 때 student 모듈과 손실 2개(plan distill, anchor distill)를 빼도 나머지 학습은 사실상 같다.
    - 다만 RNG 소비 차이가 있는지는 확인이 필요하다.
  - 결론: 00.4-2 측정에서 검색과 S4가 student 대비 guard 안이면 "학습 없는 codebook-memory 배포"를 채택 후보로 둔다.
- **AM의 의미**
  - slot 분리는 teacher 수준까지 나온다. 그러나 codeword는 soft pooling된 token으로 학습되었다.
  - 그래서 그대로 쓰면 코드 일치가 낮다.
  - hard pooling을 쓰려면 학습에서도 hard pooling을 써야 할 가능성이 크다. 이것은 별도 arm이며 아직 계획하지 않았다.

### 00.8 검증 (공통)
- 사전 등록이 먼저다.
- flag 기본값으로 base를 비트 동일하게 재현하는지 G1로 확인한다.
- tests는 `tests/`에 두고, 실제 parser·loss·model로 돈다.
- sandbox mutant battery를 돌린다. 실제 트리는 그대로인지 확인한다.
- full suite는 known 목록 대비로 보고, pytest 종료 코드도 확인한다.
- batch 전에 실제 cell 하나로 smoke를 돌리고 `args.txt`를 확인한다.
- 실행은 tmux와 셀별 `timeout` 아래에서 한다.
- run이나 채점기가 트리를 import하는 동안에는 소스를 수정하지 않는다.
- 디스크는 20 GB 이상 남긴다.
- fan-out 뒤에는 "N of N" 개수를 확인하고, 출력 label에 dataset을 넣는다.
- 결과는 완료 후 MODI에 기록한다 (평균·SD·차이, "검정 아님" 명시).
