# P1 사전 진단 설계 초안 v2 (2026-11-28, 텍스트 경로 owner) — 설계만, 구현·실행 없음

(v2: 감독 `P1_prediag_design_review_20261128.json` 피드백 반영. v1은 `_v1_` 파일로 보존했다. 새 수치 gate, 구현, 실행은 없다.)

**근거.**
- 제안서 v2.1 §3.2, 감독 P1 검토 `next_proposal_P1_review_20261128.json`(1cf1f166).
- plan v13: P1은 새 사전 진단 설계까지 한다. 학습 arm은 TCX 결과와 사용자 결정 뒤에 정한다.

**목적.** 학습 전에 확인한다: text 쪽 관계 분포 r(같은 slot의 다른 이미지에 대한 softmax(cos(a^t_i, a^t_j)/τ_t))이 학습 신호로 쓸 만큼 이웃 구조를 갖는가. 같은 의미를 가리키는지는 사람 label로 **보고만** 한다.

## 1. 정할 것 (결과 전에 고정)

| 항목 | 제안 값 | 이유 |
|---|---|---|
| source | 현재 트리(TCX와 같은 VTB2 추적 집합), 새 versioned 도구 `stageP1/p1_prediag.py`. 기존 B0 도구는 바꾸지 않는다 | B0는 CURRENT COCO s42 e044 보고에 고정돼 있다 |
| base | CPD s42 (세 데이터셋). TCX 결과로 base가 바뀌면 그 base로 다시 등록한다 | 현재 기본 모델 |
| endpoint | e004와 주 endpoint(COCO e044, NUS·Flickr e009) | teacher가 학습 중 움직이므로 두 시점 |
| split | opt_train 행만 쓴다. validation은 쓰지 않는다 | 학습 신호를 진단하는 것이므로 학습 행에서 본다 |
| teacher 경로 | 학습 forward와 같은 text 경로를 명시적으로 계산한다: whitening → slot별 text adapter → text VQ(`text_quantized_tokens`). 평범한 eval은 text 경로를 건너뛴다(model 4931) | 실제 teacher 경로를 재기 위해서다 |
| 상태 불변 | `torch.no_grad`, eval. teacher 계산에는 고정 checkpoint의 codebook과 whitening 값을 **사용하되 갱신하지 않는다**(EMA write와 통계 재추정을 하지 않는다). 전후 state digest가 같은지 확인한다 | 진단이 모델을 바꾸면 안 된다. v1의 "쓰지 않는다"는 "갱신하지 않는다"의 잘못된 표현이었다 |
| sampler | 학습과 같은 batch 크기 64로 무작위 batch(고정 seed)를 만든다. 실제 sampler로 센 분포도 함께 본다 | 관계는 batch 안에서 정의된다 |
| τ_t | .05 (제안서 출발 가설 값). 다른 값은 탐색하지 않는다 | 결과를 보고 τ를 고르지 않는다 |

## 1b. 정의 (v2)

**유효 이미지.** 해당 slot의 caption이 있고, slot vector(text 경로 teacher 입력)가 유한하며 0이 아닌 이미지다.
- anchor와 후보는 모두 유효 이미지여야 한다.
- anchor 이미지 자신의 두 view는 후보에서 **둘 다** 뺀다.

**두 "없음"을 구분해 센다.**
- 같은 code 이웃 없음: 유효 후보는 있지만 그중 같은 text codeword가 없다.
- 유효 후보 없음: batch 안에 자격을 갖춘 후보 자체가 없다.

**기대 이웃 수의 모집단과 분모.**
- N: opt_train 유효 이미지 수(slot마다).
- n_k: 그중 codeword k를 받은 이미지 수.
- p_k = n_k / N.
- B: batch 크기 64.
- iid 근사는 (B − 1)·Σ p_k²이고, 무복원 근사는 (B − 1)·Σ n_k(n_k − 1)/(N(N − 1))이다. 둘 다 batch 안의 유효 이미지가 B개라고 가정한다.
- 실제 sampler(셔플, `drop_last=True`)에서는 유효 이미지 수가 batch마다 B보다 작을 수 있다. 그래서 실제로 센 분포를 함께 보고하고, 두 식은 근사로만 둔다.

**관계 정밀도 (진단용, 보고만).** 다음 세 정의를 따로 보고한다.
- (i) r 질량 정밀도: anchor마다 사람 label을 공유하는 후보에 r이 실은 질량의 합을, judged 후보에 실린 질량으로 나눈다.
- (ii) top-k 정밀도(k = 1, 5): r 순위 상위 k개 가운데 label을 공유하는 비율.
- (iii) 같은 code 사건 정밀도: 같은 text codeword를 가진 후보 가운데 label을 공유하는 비율.

각각 judged support와, 그 모집단의 공유 prevalence(무작위 후보의 공유 비율), coverage를 함께 적는다.
- caption 기반 축(COCO A / L)은 caption에서 만든 대리 판정이다. 그래서 text 관계와 독립적인 관계 증거로 표현하지 않는다.
- label로 teacher, base, τ를 고르는 규칙은 두지 않는다.

## 2. 보고 (local slot마다, 이미지 단위)
1. 같은 text codeword를 가진 batch 이웃이 있는 이미지 비율(coverage).
2. r의 entropy와 유효 이미지 이웃 수 exp(H). 두 view를 복제해 세지 않고, 이미지 단위로 센다.
3. 같은 code에 실린 질량, 가장 큰 affinity와 그 질량.
4. caption 결측 비율, 유효 후보가 없는 행의 비율.
5. 기대 이웃 수 두 가지: iid 근사 (B − 1)·Σ p_k², 무복원 (B − 1)·Σ n_k(n_k − 1)/(N(N − 1)). 실제 batch에서 센 분포도 함께 둔다.
6. 진단용 관계 정밀도: 사람 label 기준이며 보고만 한다. teacher·λ·τ 선택에는 쓰지 않는다.

## 3. 해석 주의
- coverage가 낮다고 r이 균등한 것은 아니다. codeword가 달라도 cosine 분포는 날카로울 수 있다.
- coverage가 높다고 의미 품질이 보장되지도 않는다. 붕괴나 무관한 공유에서도 높아질 수 있다.
- arm을 열 조건은 정하지 않는다. v1의 "coverage .5" 규칙은 근거가 없다. 결과를 보기 전에 사용자와 감독이 따로 정한다.
- endpoint snapshot은 P1 학습 중의 teacher 품질을 보장하지 않는다.

## 4. 다음 (v2 정정)
- 현재 선택된 범위는 **설계까지**다. 이 문서의 검토는 도구 구현이나 실행의 허가가 아니다. 구현과 실행은 각각 사용자 / 감독의 별도 결정이 필요하다.
- base를 나중에 바꾸게 되면(예: TCX 결과), P1 값을 보기 **전에** 새 base를 고정해 다시 등록한다.
- 새 label, sweep, 실행, 학습 arm은 이 설계에 없다.
