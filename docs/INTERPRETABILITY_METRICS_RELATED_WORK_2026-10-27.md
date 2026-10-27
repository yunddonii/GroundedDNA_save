# 해석성 지표: 관련 연구, 우리 연구에서의 해석, 차이점

작성 2026-10-27 · text-path line (branch `text-diag-2026-09`) · 지표 이름은 `result/analysis/textdiag_2026-10/METRIC_NAMES.md`(2026-10-27 사용자 결정)를 따른다.

**이 문서가 다루는 것.** 텍스트 경로 실험에서 쓰는 해석성 지표마다 네 가지를 정리한다.
1. 그 방법을 처음 제안했거나 처음 쓴 문헌
2. 가까운 방법을 제안한 문헌과 비판 문헌
3. 우리 연구에서 그 숫자를 어떻게 읽을 수 있는지
4. 선행 방법과 무엇이 다른지

§11은 CLIPScore로 해석성을 나타낼 수 있는지를 다룬다.

**인용 검증.** 2026-10-27 웹 검색으로 각 논문의 원 페이지(arXiv abs, ACL Anthology, CVF, PMLR, ICLR·NeurIPS proceedings, DOI)를 찾아 제목, 저자, 학회, 연도를 확인했다. 원 페이지에서 확인하지 못한 부분은 §13에 따로 적었다. 표의 "origin"은 "이번 검색 범위에서 찾은 가장 이른 제안"이라는 뜻이며, 그것이 최초임을 증명하지는 않는다.

**우리 모델의 공통 설정.** 이미지 하나를 5개 slot(전역 1개, 로컬 4개)으로 나누고, 로컬 slot 4개를 캡션의 네 필드("축")로 지도한다.
- **object**: 주 사물
- **slot-2 axis**: NUS·Flickr에서는 condition, COCO에서는 other object
- **action**
- **scene**

각 slot은 64개 codon 중 하나를 낸다. 해석성 지표는 모두 학습에 쓰지 않은 행에서, 캡션 없이 만든 **배포 코드**로 잰다. 예외는 학습 모드 경로를 함께 읽는 Train-Deploy Agreement와 grounding 지표다.

---

## 0. 한눈에 보기

| 지표 | 우리가 재는 것 | 가장 가까운 선행 지표 | 핵심 차이 |
|---|---|---|---|
| **Slot Specificity [축]**, Mean, Object | 축 m 단어를 공유하는 쌍이 자기 slot에서 다른 slot보다 같은 codon을 몇 배 더 받는가 (log 비) | lift (Brin et al. 1997), PMI (Church & Hanks 1990), modularity (Ridgeway & Mozer 2018), DCI (Eastwood & Williams 2018), posdis (Chaabouni et al. 2020) | 정답 factor 값 대신 캡션 단어를 공유하는 쌍을 쓰고, 연속 latent 대신 이산 codon의 "같다/다르다"를 세며, argmax로 찾는 대신 미리 정한 slot과 나머지 slot 평균을 비교 |
| **Exclusive Slot Specificity** | 위와 같되, 다른 축 단어를 하나도 공유하지 않는 쌍만 사용 | β-VAE metric의 "한 factor만 같은 쌍" (Higgins et al. 2017), IRS (Suter et al. 2019), OIS (Espinosa Zarlenga et al. 2023) | 쌍을 고르는 단계에서 교란을 제거; 정답 factor가 필요 없음 |
| Slot-Axis Matrix | 모든 slot × 모든 축의 lift 표 | DCI importance matrix; SysBinder의 block × factor DCI (Singh et al. 2023) | 회귀 중요도 대신 lift |
| **Code-to-Word AP** | codon만 보고 그 축의 캡션 단어를 맞히는 AP (held-out) | linear probe (Alain & Bengio 2016), control task (Hewitt & Liang 2019), 이산 음성 unit의 단어 검출 (Harwath et al. 2020), Codebook Features (Tamkin et al. 2024) | 64값 lookup-table 디코더; 셔플 바닥값과 다른 slot을 대조군으로 사용 |
| Tag NMI | slot codon과 데이터셋 태그의 I(태그; codon) / H(태그), 셔플로 보정 | HuBERT의 PNMI (Hsu et al. 2021), homogeneity (Rosenberg & Hirschberg 2007), NMI (Strehl & Ghosh 2002), AMI (Vinh et al. 2010) | 대칭 NMI가 아니라 태그 쪽으로만 정규화; 해석적 보정 대신 셔플 평균을 뺌 |
| **Train-Deploy Agreement** | 캡션 라우팅과 캡션 없는 라우팅에서 같은 codeword가 나오는 비율 | Average Top-1 Agreement (Stanton et al. 2021); LUPI (Vapnik & Vashist 2009); generalized distillation (Lopez-Paz et al. 2016) | 출력 label이 아니라 slot별 codeword 선택의 일치 |
| **Unique Code Rate** / Dead Code Rate | 서로 다른 전체 코드의 비율 / 쓰이지 않은 codeword의 비율 (val DB) | codebook collapse (Dhariwal et al. 2020; Łańcucki et al. 2020; Zeghidour et al. 2022), bit balance (Weiss et al. 2008), bucket 점유 (Norouzi et al. 2012) | 학습 중 고치는 규칙이 아니라, 학습 뒤 한 split에서 센 결과 |
| **Slot Similarity** | 한 이미지 안 로컬 slot token끼리의 평균 cosine | head 출력 disagreement (Li et al. 2018), head 중복 (Michel et al. 2019; Voita et al. 2019), CKA (Kornblith et al. 2019) | 학습 손실이 아니라 평가 지표로 사용; 공통 방향을 빼지 않은 cosine |
| **Mask Hit Ratio** (COCO) | slot 라우팅 질량 중 정답 mask 위의 몫 ÷ mask 면적 (우연 = 1) | energy-based pointing game (Wang et al. 2020), relevance mass accuracy (Arras et al. 2022) | 면적으로 나눠 큰 물체 편향을 제거 |
| **Object Entry Rate** (COCO) | 정답 물체 patch의 질량 중 지정 slot으로 가는 몫 | pointing game (Zhang et al. 2018), CTRL-O의 Binding Hits (Didolkar et al. 2025) | argmax 대신 soft 질량; mask 위 patch 쪽에서 셈 |
| Text-OFF control / Permutation check | 텍스트 없이 학습한 같은 레시피 / 축 배정을 돌려 학습하면 신호가 따라가는가 | data randomization (Adebayo et al. 2018), control task (Hewitt & Liang 2019), 지도 방식별 비교 (Bau et al. 2017) | 신호가 **특정 slot으로 옮겨 가는지**를 미리 예측. 이번 검색 범위에서 같은 설계는 찾지 못함 |
| Slot CLIPScore (계획) | slot이 읽는 영역과 축 캡션의 일치 | CLIPScore (Hessel et al. 2021), CLIP-Dissect (Oikarinen & Weng 2023) | §11 참조: 코드의 해석성이 아니라 영역–캡션 일치(입력 쪽 grounding)를 잼 |

---

## 1. Slot Specificity (Word-Match Pairs, Own/Other-Slot Lift, Mean, Object)

**우리 정의** (`result/analysis/textdiag_2026-10/a3_v2.py`의 `Reader.reading`; 실제 채점은 `precheck/global_stratified.py`):
- **Word-Match Pairs**: held-out 행에서 축 m 캡션이 핵심 단어(요소어)를 공유하는 이미지 쌍. 너무 흔한 단어는 문서 빈도 상한(`max_df`)으로 뺀다.
- **Own-Slot Lift** = P(slot m의 codon이 같음 | 축 m 단어 공유 쌍) / P(slot m의 codon이 같음 | 임의 쌍).
- **Other-Slot Lift**: 같은 쌍에 대해 나머지 로컬 slot 세 개의 lift를 평균한 값.
- **Slot Specificity[m]** = log(Own-Slot Lift / Other-Slot Lift).
- **Mean Slot Specificity**: 네 축의 평균. 신뢰구간은 이미지 단위 bootstrap으로 구한다.
- **Object Slot Specificity**: object 축의 값. COCO에서는 object와 other object의 평균이다.
- codon 수준(64)과 codeword 수준(K = 64)을 둘 다 계산하고, 보고는 codon 수준으로 한다.

**처음 제안·사용한 문헌**
- **lift**: Brin, Motwani & Silverstein (1997)이 "interest" I = P(AB) / (P(A)P(B))를 χ² 검정과 함께 정의했다. 지금 lift라고 부르는 양이다. Own-Slot Lift는 A = "축 m 단어 공유", B = "slot m codon 같음"으로 놓은 바로 이 형태다.
- **PMI**: Church & Hanks (1990)의 association ratio log P(x,y) / (P(x)P(y))이다. log(Own-Slot Lift)가 곧 이 PMI다.
- **"한 단위가 한 factor만 담는가"**: Ridgeway & Mozer (2018)의 modularity(각 code 차원이 한 factor와만 MI를 가져야 함), 그리고 Eastwood & Williams (2018)의 DCI(importance matrix로 계산하는 disentanglement / completeness / informativeness)가 원형이다.

**가까운 문헌**
- disentanglement 지표 계열:
  - Chen et al. (2018) MIG: 가장 정보가 많은 latent 두 개의 차이
  - Kumar et al. (2018) SAP
  - Higgins et al. (2017)의 β-VAE metric, Kim & Mnih (2018)의 FactorVAE metric
  - Do & Tran (2020)
  - Carbonneau et al. (2024): 지표 전반의 review
- **이산 메시지 쪽에서 가장 가까운 구조**: Chaabouni et al. (2020)의 positional disentanglement(posdis)는 메시지의 각 위치가 한 속성을 담는지를 (I(s_j; a_1) − I(s_j; a_2)) / H(s_j)로 잰다. 우리에 대응시키면 slot = 위치, codon = 기호, 축 = 속성이다. 비슷한 계열로 Resnick et al. (2020)의 residual entropy, Andreas (2019)의 TRE가 있다.
- **이산 latent의 modularity**: Hsu et al. (2023)의 InfoMEC는 scalar codebook에서 이산–이산 MI를 정확히 계산할 수 있다고 지적한다.
- **이산 코드 ↔ 개념**:
  - Tamkin et al. (2024): code precision at recall
  - Hsu et al. (2021): HuBERT의 purity와 PNMI
- **"비슷한 쌍이 같은 코드를 받는가"라는 전제**:
  - Salakhutdinov & Hinton (2009): semantic hashing
  - Rand (1971), Hubert & Arabie (1985): 쌍 단위 일치와 우연 보정(ARI)
  - Zhao et al. (2015), Chun et al. (2021): label을 공유하는 정도로 관련 쌍을 정의
- **hash의 하위 코드 ↔ 속성**:
  - Wei et al. (2021) A²-Net
  - Ng et al. (2024) ConceptHash: 개념 token마다 하위 코드를 두지만, 해석성은 attention map으로만 보여 줌
  - Chen, Bei & Rudin (2020) concept whitening: 축마다 개념 purity를 AUC로 잼
  - Rajput et al. (2023): codeword 위치별 범주 분포
- **slot 계열**: Singh et al. (2023) SysBinder가 slot을 객체에 맞춘 뒤 block × factor DCI를 계산한다. 이번 검색에서 "slot/block × factor 행렬과 대각선"을 쓴 평가 중 가장 가깝다.

**비판·주의 문헌**
- Locatello et al. (2019): disentanglement 지표들은 서로 일치하지 않고 정답 label에 의존한다. 그래서 지표 하나로 결론 내리지 말고 Mean, Exclusive, Matrix를 함께 보고해야 한다.
- Dunning (1993), Monroe et al. (2008): lift와 PMI는 드문 사건에서 불안정하다. 대안은 G² 검정이나 Dirichlet prior를 둔 log-odds다. 우리 action 축처럼 쌍이 적은 축에 해당한다.
- Ramaswamy et al. (2023): 개념 설명은 탐침(probe) 데이터셋에 따라 크게 달라진다. 그러므로 데이터셋별로 보고해야 한다.

**우리 연구에서의 해석**
- **값의 부호**:
  - > 0: 축 m 단어를 공유하는 쌍이 자기 slot에서 더 자주 같은 codon을 받는다. 축 m의 정보가 slot m에 모여 있다는 뜻이다.
  - ≈ 0: 모든 slot이 똑같이 반응한다. 모든 slot이 이미지 전체 정보를 담는 상태로, 2026-09-29 A3 진단에서 본 상태다.
  - < 0: 그 정보가 다른 slot에 더 모여 있다.
- **크기 읽기**: log 비이므로 e^R이 배율이다. 예를 들어 R = .69이면 자기 slot이 다른 slot보다 약 2배 더 자주 같은 codon을 준다.
- **텍스트의 몫**: Text-OFF control과의 차이가 텍스트 덕분에 생긴 부분이다(Text-gain check, Slot-2 check).
- **축별 값을 함께 볼 것**: Mean만 보면 한 축의 큰 변화가 묻힌다. 2026-10-27 LR2의 NUS action −.29가 그 예다.

**차이점**
- 정답 factor 값(합성 데이터의 위치, 색 등) 대신 "캡션 단어를 공유한다"는 약한 관계로 쌍을 정의한다. 그래서 캡션의 품질과 어휘에 의존한다.
- 연속 latent의 MI나 회귀 대신, 이산 codon이 "같은가"라는 사건을 센다. 계산은 단순하고 정확하지만, 비슷하지만 다른 codon은 놓친다.
- MIG, SAP, posdis는 각 factor를 가장 많이 담는 단위를 argmax로 찾는다. 우리는 역할이 고정된 slot을 미리 지정하고 나머지 slot의 평균과 비교한다. 즉 "어느 slot이 담는지 찾기"가 아니라 "지정한 slot이 담는지 확인하기"다.
- 이번 검색 범위에서 "쌍 단위 same-code lift"와 "지정 slot 대 나머지 slot의 log 비"를 함께 쓴 논문은 찾지 못했다. 이것이 새로움의 증명은 아니다.
- 유의성 검정 없이 bootstrap 신뢰구간만 쓴다. Brin et al.은 χ² 검정을, TCAV(Kim et al. 2018)는 무작위 개념에 대한 t-test를 쓴다.

---

## 2. Exclusive Slot Specificity (axis-exclusive)

**우리 정의** (`a3_v2.py`): 축 m 단어는 공유하고, 다른 세 로컬 축의 단어는 하나도 공유하지 않는 쌍(`excl = share[m] & ~share[k]`, k ≠ m)만으로 §1을 다시 계산한다.

**처음 제안·사용한 문헌**
- Higgins et al. (2017)의 β-VAE metric은 "한 생성 factor만 같고 나머지는 모두 다른 이미지 쌍"을 만든다. 이번 검색에서 쌍 설계로는 가장 가까운 선례다.
- Kim & Mnih (2018)의 FactorVAE metric도 같은 고정 factor 표본법을 쓴다.

**가까운 문헌**
- Suter et al. (2019)의 Interventional Robustness Score: 목표 factor를 고정하고 방해 factor를 바꿀 때 latent가 변하지 않는지 잰다. Exclusive의 인과적 대응물이다.
- Träuble et al. (2021): 상관된 factor는 latent에서도 엉킨 채 남는다. Exclusive 변형을 쓰는 근거다.
- Roth et al. (2023), Almudévar & Ortega (arXiv 2408.07016): 서로 의존하는 factor에서의 disentanglement.
- Espinosa Zarlenga et al. (2023)의 Oracle Impurity Score: 정답 개념들끼리의 상관을 기준선으로 빼서, 진짜 상관을 impurity로 세지 않는다.
- Fong & Vedaldi (2018)의 Net2Vec: filter가 개념을 "완전히, 그리고 배타적으로" 담는지를 묻는다.
- Bahadori & Heckerman (2021): instrumental variable로 개념 설명의 교란을 제거한다.
- Erogullari et al. (2025): 함께 나타나는 개념의 CAV를 사후에 분리한다.
- Mu & Andreas (2020): 한 단위가 여러 개념의 조합에 반응할 수 있음(polysemantic)을 보였다.

**우리 연구에서의 해석**
- **두 값이 같이 떨어질 때**: slot의 구별력이 실제로 약해진 것이다. 예: LR2 NUS action −.29 / −.31, Flickr object −.22 / −.26.
- **기본 값만 떨어지고 Exclusive는 그대로일 때**: 축끼리 함께 나타나는 단어(co-occurrence) 탓이다. 예: 2026-10-26 AA2의 scene 하락 중 절반이 action–scene 동시 출현에서 왔다.
- **예시** (Flickr base, seed 42, e009):

| 축 | 쌍 수 (기본 → exclusive) | Other-Slot Lift | Slot Specificity |
|---|---|---|---|
| action | 32,919 → 23,561 | 3.35 → 2.56 | .30 → .39 |
| condition | 177,579 → 154,968 | 1.85 → 1.53 | .30 → .46 |
| scene | 83,520 → 66,589 | 2.10 → 1.79 | .49 → .52 |

**차이점**
- β-VAE와 IRS는 생성 factor를 통제해서 쌍을 만든다. 우리는 관찰된 캡션에서 쌍을 걸러 낸다. 그래서 정답 factor가 필요 없지만, 단어 일치로만 판단하므로 동의어("beach"와 "shore")는 다른 단어로 취급된다.
- OIS는 상관을 빼서 보정한다. 우리는 상관된 쌍 자체를 뺀다(설계 기반 보정).
- 쌍이 20–30% 줄어 신뢰구간이 넓어진다. 두 축이 거의 항상 같이 나오면 정의할 수 없게 된다.

---

## 3. Slot-Axis Matrix

**우리 정의** (`stagePD/slot_axis_matrix.py`): 각 축의 Word-Match Pairs에 대해 모든 slot의 lift를 계산해 slot × 축 표를 만든다.

**처음 제안·사용한 문헌**: Eastwood & Williams (2018)의 importance matrix(code × factor)와, Ridgeway & Mozer (2018)의 "한 행에 한 factor" template.

**가까운 문헌**: Singh et al. (2023) SysBinder의 block × factor DCI, Kumar et al. (2018)의 SAP 행렬, Chaabouni et al. (2020)의 위치 × 속성 MI.

**우리 연구에서의 해석**
- 대각선이 진하면 역할이 나뉘어 있다는 뜻이다.
- 한 행(한 slot)이 모두 높으면 그 slot이 모든 축을 담고 있다.
- 한 열(한 축)이 모두 높으면 그 축의 정보가 모든 slot에 퍼져 있다.
- Permutation check에서는 대각선이 바꾼 축 배정을 따라 이동해야 한다.

**차이점**: 회귀 중요도 대신 lift를 쓰고, 행렬을 D/C 같은 정규화 점수로 요약하지 않는다. 요약값은 §1의 Slot Specificity가 맡는다.

---

## 4. Code-to-Word AP (codon → 단어 해독)

**우리 정의** (`stagePD/codon_word_decoding.py`):
- 배포 코드로 학습 행과 held-out 행을 만든다.
- 축 j마다 학습 행의 캡션에서 그 축에만 특징적인 단어 100개를 고른다. 조건은 3글자 이상, 불용어 아님, 문서 빈도 20 이상이면서 다른 모든 축에서보다 2배 이상 많을 것이다.
- slot m, 축 j마다 smoothing한 빈도표 P(단어 | slot m codon)를 학습 행에서 만든다(α = 1, 최소 지지 10).
- held-out 이미지마다 그 표로 단어 순위를 매기고, 실제 축 j 단어에 대한 AP를 구해 이미지 평균을 낸다.
- 결과는 4 × 4 행렬 D[slot, 축]이다. 함께 내는 값:
  - 셔플 바닥값: codon을 이미지끼리 섞은 경우
  - own-slot advantage: D[j, j] − (다른 slot들의 D[m, j] 평균)

**처음 제안·사용한 문헌**
- Alain & Bengio (2016): 고정된 표현 위에 따로 학습하는 linear probe.
- Hewitt & Liang (2019): control task와 selectivity(과제 정확도 − 대조 과제 정확도).
- Bau et al. (2017) Network Dissection: 단위 ↔ 개념 정렬. 지도 방식이 다른 네트워크끼리도 비교했다.
- Harwath, Hsu & Glass (2020): 이미지–음성 검색으로 학습한 VQ 음성 unit에서 단어를 읽었다(학습된 코드가 F1 > .5로 검출한 단어 279개). 교차 모달 지도로 학습한 이산 코드에서 단어를 읽은 선례 중 가장 가깝다.

**가까운 문헌**
- Pimentel et al. (2020): probing은 MI 추정이다.
- Voita & Titov (2020): MDL probing(디코더 복잡도를 비용으로 셈).
- Hernandez et al. (2022) MILAN: 뉴런 설명을 자연어로 생성.
- Mu & Andreas (2020): 개념의 논리식으로 뉴런을 설명.
- Kim et al. (2018) TCAV: 무작위 개념 CAV에 대한 유의성 검정.
- Tamkin et al. (2024) Codebook Features: 코드 ↔ 개념 precision과 코드 개입.
- Koh et al. (2020) Concept Bottleneck Models.

**비판·주의 문헌**
- Belinkov (2022): probing의 한계 정리. 해독할 수 있다는 것이 모델이 그 정보를 쓴다는 뜻은 아니다.
- Ravichander et al. (2021): 사전학습 표현에는 과제에 필요 없는 속성이 이미 담겨 있다. 그래서 Text-OFF control이 필수다.
- Elazar et al. (2021) amnesic probing: probe 정확도가 그 정보의 과제 중요도를 예측하지 못한다.
- Margeloiu et al. (2021): 개념이 입력의 엉뚱한 곳에서 올 수 있다.
- Mahinpei et al. (2021): 개념 표현이 의도하지 않은 정보를 흘린다(leakage).
- Zhang et al. (2017): 유연한 디코더는 잡음도 맞춘다. 그래서 평가는 반드시 held-out 행에서 한다.

**우리 연구에서의 해석**
- own-slot AP와 셔플 바닥값의 차이가 slot codon이 담은 단어 정보량이다. own-slot advantage가 양수면 그 축 단어가 자기 slot에서 더 잘 읽힌다.
- **Text-OFF와 반드시 비교해야 한다.** 2026-09-21 기록에서 텍스트 모델과 OFF가 .354 vs .357로 같았다. 해독 가능성의 상당 부분이 동결 CLIP에서 물려받은 것이라는 뜻이다(Ravichander et al.의 경고와 같은 현상).
- 2026-10-27 LR2에서는 Slot Specificity가 움직였는데 Code-to-Word AP는 ±.02 안에 머물렀다. 두 지표는 같은 것을 재지 않는다.

**차이점**
- 디코더가 codon별 빈도표(64칸 lookup table)라서 용량이 설계로 제한된다. Hewitt & Liang이 걱정한 "probe가 스스로 학습하는" 문제가 작다.
- 대상이 클래스 label이 아니라 축별 특징 단어이며, 다중 단어 순위를 AP로 잰다.
- 셔플 바닥값이 control task 역할을 하지만, 단어 type 단위가 아니라 이미지 단위로 섞는다.
- 코드에 개입하는 실험(Tamkin et al.의 steering, Geiger et al.의 interchange intervention)은 하지 않았다.

---

## 5. Tag NMI

**우리 정의** (`stagePD/diag6/label_code_nmi.py`, `diag5/label_concepts.nmi_binary`):
- held-out 행의 배포 코드에서, 이진 태그 y(예: sky)와 slot codon c에 대해 **I(y; c) / H(y)**를 구한다.
- 태그를 5번 섞어 얻은 같은 값의 평균을 빼서, 표본이 유한해서 생기는 양의 편향을 보정한다.
- 태그는 평가에만 쓴다(학습에는 쓰지 않음).

**처음 제안·사용한 문헌**: Strehl & Ghosh (2002)의 NMI = I / √(H(X)H(Y))(대칭형), 그리고 Vinh, Epps & Bailey (2010)의 우연 보정(AMI).

**가까운 문헌**
- **형태가 같은 지표**:
  - Hsu et al. (2021)의 HuBERT PNMI = 1 − H(y | z) / H(y) = I(y; z) / H(y): 이산 unit과 음소 label 사이의 지표
  - Rosenberg & Hirschberg (2007)의 V-measure 중 homogeneity
- Chen et al. (2018)의 MIG도 I / H(v) 정규화를 쓴다.
- Manning et al. (2008): purity.
- Ojala & Garriga (2010): permutation 검정.

**우리 연구에서의 해석**
- 1이면 codon이 태그를 완전히 결정하고, 0이면 무관하다.
- codon 값이 64개라 우연히도 MI가 양수가 되므로, 셔플 평균을 빼는 보정이 필요하다.
- Text-OFF보다 커야 Tag check를 통과한다.
- 태그는 사람이 붙인 label이므로, 캡션과 독립된 외부 기준에서 본 해석성이다.

**차이점**
- **대칭 NMI가 아니다.** 태그 엔트로피로만 나누는 한쪽 정규화(PNMI / homogeneity 형태)다. 논문에서 "NMI"라고 쓰면 오해를 부르므로 "label-normalized MI"로 쓰는 것이 정확하다.
- codon 값의 수가 늘면 커질 수 있다(Rosenberg & Hirschberg의 경고). arm 사이에서는 codon 수(64)가 같으므로 비교할 수 있다.
- 보정 방식이 해석적 AMI가 아니라 셔플 5회 평균을 빼는 것이다. p값은 계산하지 않는다.

---

## 6. Train-Deploy Agreement (d4d6)

**우리 정의** (`stageS2/d4d6_*.py` → `d4d6_train_vs_deploy.py`): held-out 행에서 slot마다, 캡션으로 라우팅한 forward(학습 모드, 캡션 입력, quantizer 고정)와 배포 forward(캡션 없음)의 codeword가 같은 이미지 비율. 로컬 slot 4개의 평균을 보고한다.

**처음 제안·사용한 문헌**
- **학습–배포 불일치**: Bengio et al. (2015)의 scheduled sampling, Ranzato et al. (2016)이 붙인 이름 "exposure bias".
- **학습 때만 있는 정보**: Vapnik & Vashist (2009)의 learning using privileged information(LUPI). 우리 캡션은 정확히 이 의미의 특권 정보다.
- **teacher–student**: Hinton et al. (2015)의 knowledge distillation, Lopez-Paz et al. (2016)의 generalized distillation(특권 정보로 학습한 teacher가 일반 입력만 보는 student를 가르침).

**가까운 문헌**
- Hoffman et al. (2016): 학습 때만 있는 depth를 RGB로 흉내 내는 modality hallucination.
- Ma et al. (2021) SMIL: 모달리티 결손 학습.
- **Stanton et al. (2021)**: "Average Top-1 Agreement"(student와 teacher가 같은 top-1을 고르는 비율)를 정의했다. 우리 지표와 같은 통계량이다. 이 논문은 일치도(fidelity)를 높여도 일반화가 꼭 좋아지지는 않는다는 것도 보였다.

**우리 연구에서의 해석**
- 높을수록 학습 때 캡션이 만든 codeword 구조가 배포 코드로 넘어온다.
- 2026-10-06 D4에서 캡션 라우팅 코드의 Slot Specificity가 배포에서 사라졌고, 그때 일치율은 .52–.69였다.
- 그러나 Stanton et al.의 경고대로 일치율이 높다고 해석성이 오르지는 않았다. Stage 3-C에서 일치율 .83–.89에서도 Slot Specificity가 변하지 않았다.
- 따라서 이 지표는 "전달 통로가 열려 있는가"를 보는 진단이지, 그 자체로 해석성은 아니다.

**차이점**
- 출력 class가 아니라 slot별 codeword 선택의 일치를 잰다.
- teacher(캡션 라우팅)와 student(배포 라우팅)가 같은 모델 안의 두 경로다.

---

## 7. Unique Code Rate / Dead Code Rate

**우리 정의** (`evaluation_siglip2.evaluate_code_collapse`, 학습 중 평가의 **val DB 코드**):
- Unique Code Rate = 서로 다른 전체 코드의 수 / 이미지 수.
- Dead Code Rate = codebook마다 사용 횟수가 0인 codeword의 비율을 구해 codebook끼리 평균한 값.

**처음 제안·사용한 문헌**
- van den Oord et al. (2017) VQ-VAE: EMA 갱신은 이 논문 §3.2와 부록에 설명되어 있지만 실험에는 쓰이지 않았다. SoundStream은 EMA 갱신을 VQ-VAE-2(Razavi et al.)에 돌린다.
- codebook collapse: Dhariwal et al. (2020) Jukebox는 이를 "이미 알려진" 현상으로 소개하며 random restart를 쓴다. Łańcucki et al. (2020)은 codebook perplexity를 보고하고 재초기화를 쓴다. **누가 처음 관찰했는지는 확정하지 못했다.**
- hash 쪽: Weiss et al. (2008) Spectral Hashing의 bit 균형(50%)과 독립성, Jégou et al. (2011)의 product quantization. 여러 sub-codebook 인덱스를 이어 붙이는 구조가 우리와 같다.

**가까운 문헌**
- codebook 사용률과 collapse:
  - Zeghidour et al. (2022) SoundStream: EMA 사용 횟수 < 2인 codeword를 교체
  - Yu et al. (2022) ViT-VQGAN: 256장 기준 사용률 %
  - Huh et al. (2023): index collapse의 원인 분석
  - Zheng & Vedaldi (2023) CVQ-VAE: dead code를 데이터 쪽으로 당김
  - Mentzer et al. (2024) FSQ: 구조상 collapse가 없음
- hash 코드 분포:
  - Ge et al. (2013) OPQ: 독립적이고 균형 잡힌 부분공간
  - Norouzi et al. (2012) MIH: bucket 점유와 코드의 비균일성
  - Liong et al. (2015), Lin et al. (2016) DeepBit, Li & van Gemert (2021) Bi-half: 같은 데이터셋(Flickr25k, NUS-WIDE, COCO)에서의 bit 균형

**우리 연구에서의 해석**
- Unique가 낮으면 서로 다른 이미지가 같은 주소를 받아 검색 후보가 늘고, 코드의 정보량이 준다.
- Dead가 높으면 실제로 쓰이는 codon 수가 줄어 Slot Specificity의 우연 기준도 바뀐다.
- 두 값은 해석성 자체라기보다, **해석성 숫자를 믿어도 되는지 보는 건강 지표**다.

**차이점**
- 학습 중에 고치는 규칙(SoundStream, Jukebox)이 아니라, 학습이 끝난 뒤 한 split에서 센 결과다.
- perplexity를 함께 보고하지 않는다. Dead가 0이어도 사용이 일부 codeword에 쏠릴 수 있으므로 perplexity를 추가할 만하다(`slot_structure.py`는 이미 계산함).
- 비교는 반드시 같은 split 분모로 해야 한다. 예를 들어 ViT-VQGAN의 256장 기준 사용률과는 직접 비교할 수 없다.

---

## 8. Slot Similarity

**우리 정의** (`stageS1/slot_structure.py`): 배포 forward에서 한 이미지의 로컬 slot token(양자화 전)들 사이의 cosine. 6쌍을 평균하고, 다시 이미지끼리 평균한다.

**처음 제안·사용한 문헌**
- Li et al. (2018): multi-head attention의 head 출력끼리 음의 cosine을 학습 손실로 썼다. 이번 검색에서 가장 가까운 형태로, 우리는 같은 양을 평가 지표로 쓴다.
- Locatello et al. (2020): slot 개념의 원형인 Slot Attention.

**가까운 문헌**
- Michel et al. (2019), Voita et al. (2019): head를 제거해도 성능이 거의 유지됨. 기능 기준으로 잰 중복이다.
- Zbontar et al. (2021) Barlow Twins, Bardes et al. (2022) VICReg: 차원 사이 중복을 줄이는 손실. 배치 단위로 계산한다.
- Wang & Isola (2020): uniformity.
- Kornblith et al. (2019): CKA.

**우리 연구에서의 해석**
- 낮을수록 slot마다 다른 내용을 담는다.
- 2026-10-26 LR1(horizon 10)에서 +.037 / +.028로 올라 slot들이 비슷해졌다.
- Slot Specificity와 함께 읽는다. 둘 다 나빠지면 slot들이 같은 정보를 담는 쪽으로 가고 있는 것이다.

**차이점**
- 학습 손실이 아니라 평가 지표로 쓴다.
- 공통 방향을 빼지 않은 cosine이라, 모든 slot이 공유하는 평균 방향 때문에 높게 나올 수 있다. CKA처럼 중심화하는 지표가 보완책이 될 수 있다(이 점은 우리 판단이며 문헌의 주장은 아님).
- 기능적 중복(그 slot을 빼면 성능이 얼마나 떨어지나)은 재지 않는다.

---

## 9. Mask Hit Ratio / Object Entry Rate (COCO grounding)

**우리 정의.** COCO instance mask로 정답 영역을 만든다. 대상은 다음과 같고, 대상 면적이 .01–.80인 이미지만 쓴다.
- 주 사물: `C_primary_object`가 이름을 대는 물체 → slot 1
- 다른 사물: `C_other_object` → slot 2
- 배경: 1 − 모든 instance의 합집합 → scene slot

계산은 라우팅 행렬 P[p, m](patch p, slot m)에서 한다.

- **Mask Hit Ratio** (`stageS0/d7c_router_mass.py`): w_m(p) = P[p,m] / Σ_p P[p,m]일 때 Σ_p w_m(p)·cov(p) / mean_p cov(p). 우연이면 1이다.
- **Object Entry Rate** (`stageRA/router_grounding.py`의 entry_m): q_m(p) = P[p,m] / Σ_m' P[p,m']일 때 Σ_p cov(p)·q_m(p) / Σ_p cov(p). 우연이면 slot의 질량 몫(약 .25)이다.
- 같은 스크립트가 함께 내는 값:
  - prec_m = Σ_p w_m(p)·cov(p): relevance mass accuracy와 같은 형태
  - hit_m: 가장 무거운 patch가 정답 위에 있는가. pointing game과 같은 형태다.
  - top_m, kept_m

**처음 제안·사용한 문헌**
- Zhang et al. (2016 ECCV; 2018 IJCV)의 pointing game: 최대점이 정답 위에 있으면 hit. COCO segmentation mask에서도 평가했다.
- Wang et al. (2020) Score-CAM의 energy-based pointing game: 정답 영역 안 saliency 질량의 몫. Mask Hit Ratio의 분자다.
- Arras, Osman & Samek (2022) CLEVR-XAI: relevance mass accuracy와 rank accuracy.
- Plummer et al. (2015) Flickr30k Entities: 구절 → 영역 grounding(IoU ≥ .5).
- Bau et al. (2017): 단위와 개념 mask의 IoU를 "해석성"이라고 부른 대표 선례.

**가까운 문헌**
- slot / 객체 발견 평가:
  - Locatello et al. (2020): FG-ARI. 슬롯 하나에 물체 하나를 가정한다.
  - Seitzer et al. (2023) DINOSAUR: COCO mBO. FG-ARI가 큰 물체에 지배된다고 지적했다.
  - Didolkar et al. (2025) CTRL-O: 언어 질의로 정한 slot의 mask가 질의된 물체와 가장 많이 겹치면 hit으로 세는 Binding Hits.
  - Xu et al. (2022) GroupViT: 텍스트 지도만으로 patch를 묶음.
- dense CLIP의 위치 정보 문제:
  - Zhou et al. (2022) MaskCLIP
  - Wang et al. (2024) SCLIP: "CLIP은 위치를 잘 못 잡는다"
  - Lan et al. (2024) ClearCLIP: residual 연결이 잡음의 주원인
  - Li et al. (2025) CLIP Surgery: 배경을 보고 반대로 시각화됨
  - 우리 2026-10-26 기록과 맞는다. 동결 CLIP 마지막 층의 residual token이 캡션 물체의 반대쪽을 가리켰다(AUC .26).

**비판·주의 문헌**
- Adebayo et al. (2018): router를 무작위로 바꾸면 이런 점수가 떨어져야 한다. 떨어지지 않으면 모델이 아니라 이미지를 재고 있는 것이다.
- Hooker et al. (2019) ROAR: 일부를 지운 입력은 분포가 달라진다.

**우리 연구에서의 해석**
- Mask Hit Ratio > 1: slot이 정답 물체 쪽 patch를 우연보다 더 읽는다.
- Object Entry Rate: 캡션이 가리킨 물체의 patch가 그 slot으로 들어가는 확률이다. 예: 2026-10-26 AA2에서 .62 / .48(base .44 / .33).
- 이 두 지표는 **"어디를 읽는가"(입력 쪽)**를 잰다. 코드가 그 물체를 담는지(출력 쪽)는 Slot Specificity와 Code-to-Word AP가 잰다.

**차이점**
- argmax(pointing game) 대신 soft 질량을 쓴다.
- 면적으로 나눠서, energy-based pointing game이 큰 물체에 높은 점수를 주는 편향을 없앴다.
- 축마다 지정된 slot을 쓴다.
- COCO에서만 계산할 수 있고, action 축에는 mask가 없다.

---

## 10. 대조군: Text-OFF control, Permutation check

**우리 정의**
- **Text-OFF**: `--disable_text_supervision`. 텍스트 입력과 텍스트 손실을 모두 끄고, 데이터·나머지 손실·스케줄은 같은 명령 그대로 둔다.
- **Permutation check (P5)**: 학습할 때 캡션 축을 slot에 한 칸씩 돌려 배정한다(`text_slot_permutation`). object 신호가 새 slot을 따라가야 통과다. 기준은 slot 4의 object 축 Slot Specificity가 T 이상이고 slot 1의 값보다 큰 것이다.

**처음 제안·사용한 문헌**
- Adebayo et al. (2018)의 data randomization test: label을 섞어 다시 학습하면 설명이 망가져야 한다. Zhang et al. (2017)의 무작위 label 실험에서 착안했다.
- Hewitt & Liang (2019): control task.
- Ojala & Garriga (2010): 분류기 성능에 대한 permutation 검정.
- Bau et al. (2017): 지도 방식이 다른 네트워크의 해석성 비교. 이번 검색에서 찾은 가장 이른 지도 방식 비교다.

**가까운 문헌**
- Ravichander et al. (2021): 사전학습 표현이 이미 담고 있는 속성.
- Devillers et al. (2021): 언어로 학습한 모델과 시각만으로 학습한 모델의 통제 비교.
- **Fang et al. (2022)**: CLIP의 강건성은 언어 지도가 아니라 데이터 다양성에서 왔다. 텍스트 덕분으로 보이는 효과가 다른 원인에서 올 수 있다는 경고다.
- Santurkar et al. (2022): 캡션은 데이터가 크고 설명적이며 일관될 때만 도움이 된다.
- Frank et al. (2021): 추론 때 모달리티 하나를 지우는 방식. 우리와는 다르다.
- 인과적 방법: Vig et al. (2020) causal mediation, Geiger et al. (2021) interchange intervention, Elazar et al. (2021) amnesic probing.

**우리 연구에서의 해석**
- Text-OFF 대비 차이가 텍스트 지도의 몫이다(Text-gain check, Slot-2 check, Tag check).
- Permutation check를 통과하면, 효과가 "어떤 캡션 필드를 어느 slot에 줬는가"에 의해 생긴다는 뜻이다. 이는 배정에 대한 인과 테스트다.

**차이점**
- Adebayo et al.은 label을 섞으면 설명이 **망가지기를** 기대한다. 우리는 신호가 **특정 slot으로 옮겨 가기를** 미리 예측한다. 방향이 정해진, 더 강한 예측이다.
- 이번 검색 범위에서 "지도 대상을 구성 요소 사이에서 돌리고 신호가 따라 이동하는지 보는" 설계는 찾지 못했다.
- Fang et al.의 교훈대로 OFF는 데이터·손실·스케줄이 같아야 한다. 우리 OFF는 텍스트 입력과 텍스트 손실 항을 함께 끄므로, 그 차이는 "텍스트 입력 + 텍스트 손실" 전체의 몫이다.
- Geiger et al.식 개입은 아직 하지 않았다. 예를 들어 두 이미지의 한 slot codon을 바꿔 끼우고, 해독한 단어가 따라 바뀌는지 볼 수 있다.

---

## 11. CLIPScore로 해석성을 나타낼 수 있는가

### 11.1 CLIPScore와 그 계열
- **Hessel et al. (2021) CLIPScore**:
  - 정의: CLIP-S = 2.5 · max(cos(이미지, 문장), 0). 참조 캡션까지 쓰는 RefCLIP-S도 함께 제안했다.
  - 검증 방식: **사람의 캡션 품질 판단과의 상관**.
  - 저자들이 단 주석: 2.5 배율은 ViT-B/32에 맞춘 값이고 순위는 바꾸지 않는다. 점수는 사전학습 데이터의 편향을 반영한다.
- 후속 점수:
  - Sarto et al. (2023) PAC-S
  - Li et al. (2022) BLIP의 image–text matching head
  - Hu et al. (2023) TIFA: LLM이 만든 질문에 VQA로 답함
  - Lin et al. (2024) VQAScore: CLIPScore는 복잡한 문장에서 "bag of words"처럼 동작한다고 지적
  - Ghosh et al. (2023) GenEval: CLIPScore는 전체적인 점수라 instance 수준 분석에 맞지 않음
- 영역 단위 CLIP:
  - Zhong et al. (2022) RegionCLIP: 영역에 CLIP을 그대로 쓰면 domain shift가 생김
  - Liang et al. (2023) OVSeg: CLIP은 mask한 이미지에 약함
  - Shtedritski et al. (2023): 빨간 원으로 영역 가리키기
  - Sun et al. (2024) Alpha-CLIP: 영역을 alpha 채널로 입력
  - Xie et al. (2025) FG-CLIP: 영역 대조 학습
  - Tschannen et al. (2025) SigLIP 2: 위치 정보와 dense feature 개선

### 11.2 CLIP을 해석 도구로 쓴 연구
- Oikarinen & Weng (2023) CLIP-Dissect: CLIP 이미지–텍스트 유사도로 뉴런에 개념 이름을 붙인다.
- 같은 가정("CLIP 유사도 = 의미")을 쓰는 연구:
  - Oikarinen et al. (2023) Label-free CBM
  - Yang et al. (2023) LaBo
  - Kalibhat et al. (2023) FALCON: 적게 활성화된 이미지와 대조해 단어 점수를 매기고, 개별적으로 설명되는 feature가 20% 미만임을 보고
  - Gandelsman et al. (2024) TextSpan
  - Rao et al. (2024) Discover-then-Name
  - Bhalla et al. (2024) SpLiCE
  - Bai et al. (2024) Describe-and-Dissect
- **공통점**: 모두 CLIP 유사도로 **이름을 붙이고**, 그 이름이 맞는지는 **따로** 검증한다. 검증 수단은 정답 label, 사람 평가, 하류 과제에서의 편집이다. 유사도 값 자체를 해석성의 증거로 쓰지 않는다.

### 11.3 CLIP 기반 해석의 신뢰성 비판
- Oikarinen, Yan & Weng (2025): 뉴런 설명 평가 지표 19개를 한 틀로 묶었다. 많은 지표가 개념 label을 크게 바꿔도 점수가 거의 변하지 않았다. 이를 막기 위해 sanity check 두 가지를 제안했다.
- Kopf et al. (2024) CoSy: 설명에서 이미지를 생성해 뉴런의 반응으로 평가한다.
- Bykov et al. (2023) INVERT: AUC 형태의 정렬 점수에 유의성을 함께 낸다.
- Srivastava et al. (2024) VLG-CBM: CLIP으로 붙인 개념이 입력과 자주 어긋나며, 무작위 개념 집합으로도 비슷한 정확도가 나온다.
- Roth et al. (2023): 무작위 단어 설명자도 비슷한 이득을 낸다.
- Margeloiu et al. (2021): 개념이 엉뚱한 입력 영역에서 올 수 있다.

### 11.4 CLIP 점수가 흔히 실패하는 지점
- **관계·순서·속성 결합**:
  - Yuksekgonul et al. (2023) ARO: bag of words 같은 동작
  - Thrush et al. (2022) Winoground
  - Hsieh et al. (2023) SugarCrepe: 이미지를 보지 않는 텍스트 모델이 기존 benchmark를 이김
- **크기·위치·표현에 민감**:
  - Ahmadi & Agrawal (2024): 언급된 물체의 크기와 언급 횟수에 민감
  - Agarwal et al. (2026, preprint): 의미 없는 공간·표현 편집으로 점수가 평균 6–9% 변하고, 0.7% 차이의 시스템 순위가 최대 약 37% 뒤집힘
- **보정 문제**:
  - Gomes et al. (2025): CLIPScore 한 값은 보정된 양이 아님
  - Liang et al. (2022) modality gap: 이미지와 텍스트 임베딩 사이에 모델마다 다른 간격이 있음. 그래서 다른 scorer나 다른 이미지 사이에서 절댓값을 비교할 수 없다는 것은 우리의 추론이다.
- **같은 encoder로 평가할 때의 편향과 점수 최적화**:
  - Rambhatla & Misra (2023) SelfEval: CLIP ViT-L/14 기반 생성기가 같은 ViT-L/14로 채점하면 순위가 오름
  - Cho et al. (2022): CLIP 보상을 최적화하면 캡션이 퇴화함
  - Kynkäänniemi et al. (2023): FID도 embedding이 보는 것을 맞추면 품질 개선 없이 내려감
- **영역 추출 문제**: crop이나 mask는 분포 밖 입력이 된다(RegionCLIP, OVSeg, ROAR). CLIP 계열 dense token은 위치 정보가 약하다(SCLIP, ClearCLIP, CLIP Surgery).

### 11.5 결론: 부분적으로만 가능
1. **CLIPScore는 캡션 품질을 사람 판단에 맞추도록 검증된 점수이지, 표현의 해석성을 검증한 점수가 아니다** (Hessel et al. 2021; Sarto et al. 2023).
2. **Slot CLIPScore가 실제로 재는 것은 "slot이 읽는 영역이 그 축 캡션과 맞는가"**, 즉 입력 쪽 grounding의 그럴듯함(plausibility)이다.
   - 코드가 그 내용을 담는지(출력 쪽)는 재지 않는다. 그것은 Slot Specificity와 Code-to-Word AP가 맡는다.
   - slot이 맞는 영역을 읽고도 그 내용을 코드에 담지 않을 수 있다(Margeloiu et al. 2021; Srivastava et al. 2024).
   - 그래서 이름은 "Slot–Caption Agreement"가 더 정확할 수 있다.
3. **얻는 것**: mask가 없는 NUS·Flickr와 scene 축까지 grounding 측정 범위를 넓힐 수 있다. 단 정답 기반이 아니라 그럴듯함의 점수다.
4. **코드의 해석성에 더 가까운 CLIP 사용법**도 있다. CLIP-Dissect처럼 codeword마다 그 codeword를 받은 이미지들로 이름을 붙이고, 그 이름이 held-out 이미지에서 맞는지 따로 검증하는 것이다. 다만 이 방법은 Code-to-Word AP와 역할이 겹친다. 또 우리 단어는 캡션에서 오므로 CLIP 순환이 없다는 장점을 잃는다.
5. **CLIP 계열은 action·condition(관계) 축에 가장 약하다** (ARO, Winoground, VQAScore). 2026-09-15 기록에서도 동결 CLIP은 관계 foil을 우연 수준으로만 구별했다.

### 11.6 도입한다면: 권장 설계 (사전 등록할 항목)
1. **채점 encoder**: SigLIP 2를 주 scorer로 쓴다.
   - 논문에 CLIP 초기화에 대한 기술이 없어, 후보 중 가장 독립적이다.
   - Alpha-CLIP은 CLIP ViT-B/16에서 초기화하고 CLIP 텍스트 encoder를 그대로 쓴다. FG-CLIP도 CLIP에서 초기화한다. 둘 다 우리 backbone과 독립이 아니다.
   - 두 번째 scorer와 순위가 맞는지 확인한다.
   - scorer는 학습과 모델 선택에 절대 쓰지 않는다.
2. **영역 추출**: crop이나 mask 대신, scorer의 patch token을 slot 라우팅 가중치로 pooling한다(MaskCLIP 방식). 또는 alpha 채널로 넣는다. 위쪽 기준으로 oracle 영역(COCO 정답 mask)을, 아래쪽 기준으로 면적을 맞춘 무작위 영역을 함께 잰다.
3. **대비만 보고**: 같은 영역에서 "자기 축 캡션 − 다른 축 캡션"을 보고하고, 무작위 영역과 oracle 영역 사이로 정규화한다. 절댓값은 비교하지 않는다(Mask Hit Ratio를 면적으로 나누는 것과 같은 생각).
4. **sanity check**:
   - router를 무작위로 하거나 학습 전 상태로 두면 점수가 떨어져야 한다.
   - 캡션을 다른 이미지 것과 섞으면 gap이 0 근처가 되어야 한다.
   - 이미지 없이 텍스트만 쓰는 기준선을 함께 둔다(SugarCrepe의 교훈).
5. **축 범위**: object와 scene 위주로 쓴다. action·condition은 보고만 하거나 VQAScore 방식으로 따로 잰다.
6. **COCO 검증**: 체크포인트들의 순위가 Mask Hit Ratio / Object Entry Rate의 순위와 같아야 한다.
7. **판정 사용**: 위 검증을 통과한 뒤에만 판정 규칙에 넣는다. 그 전에는 보고용으로만 쓴다.

---

## 12. 참고문헌

**연관성·lift·PMI**
- Brin, Motwani & Silverstein. "Beyond Market Baskets: Generalizing Association Rules to Correlations." SIGMOD 1997. https://doi.org/10.1145/253260.253327
- Brin, Motwani, Ullman & Tsur. "Dynamic Itemset Counting and Implication Rules for Market Basket Data." SIGMOD 1997. https://doi.org/10.1145/253260.253325
- Church & Hanks. "Word Association Norms, Mutual Information, and Lexicography." Computational Linguistics 16(1), 1990. https://aclanthology.org/J90-1003/
- Dunning. "Accurate Methods for the Statistics of Surprise and Coincidence." Computational Linguistics 19(1), 1993. https://aclanthology.org/J93-1003/
- Geng & Hamilton. "Interestingness measures for data mining: A survey." ACM Computing Surveys 38(3), 2006. https://doi.org/10.1145/1132960.1132963
- Monroe, Colaresi & Quinn. "Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict." Political Analysis 16(4), 2008. https://doi.org/10.1093/pan/mpn018
- Rivals et al. "Enrichment or depletion of a GO category within a class of genes: which test?" Bioinformatics 23(4), 2007. https://doi.org/10.1093/bioinformatics/btl633
- Tan, Kumar & Srivastava. "Selecting the right objective measure for association analysis." Information Systems 29(4), 2004. https://doi.org/10.1016/S0306-4379(03)00072-3

**disentanglement·modularity·상관된 factor**
- Almudévar & Ortega. "Rethinking Disentanglement under Dependent Factors of Variation." arXiv 2408.07016, 2024. https://arxiv.org/abs/2408.07016
- Carbonneau et al. "Measuring Disentanglement: A Review of Metrics." IEEE TNNLS 35(7), 2024. https://doi.org/10.1109/TNNLS.2022.3218982
- Chen, Li, Grosse & Duvenaud. "Isolating Sources of Disentanglement in Variational Autoencoders." NeurIPS 2018. https://proceedings.neurips.cc/paper/2018/hash/1ee3dfcd8a0645a25a35977997223d22-Abstract.html
- Do & Tran. "Theory and Evaluation Metrics for Learning Disentangled Representations." ICLR 2020. https://arxiv.org/abs/1908.09961
- Eastwood & Williams. "A Framework for the Quantitative Evaluation of Disentangled Representations." ICLR 2018. https://homepages.inf.ed.ac.uk/ckiw/postscript/iclr_final.pdf
- Higgins et al. "β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework." ICLR 2017. https://openreview.net/forum?id=Sy2fzU9gl
- Hsu, Dorrell, Whittington, Wu & Finn. "Disentanglement via Latent Quantization." NeurIPS 2023. https://papers.nips.cc/paper_files/paper/2023/hash/8e63972d4d9d81b31459d787466ce271-Abstract-Conference.html
- Kim & Mnih. "Disentangling by Factorising." ICML 2018. https://proceedings.mlr.press/v80/kim18b.html
- Kumar, Sattigeri & Balakrishnan. "Variational Inference of Disentangled Latent Concepts from Unlabeled Observations." ICLR 2018. https://arxiv.org/abs/1711.00848
- Locatello et al. "Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations." ICML 2019. https://proceedings.mlr.press/v97/locatello19a.html
- Ridgeway & Mozer. "Learning Deep Disentangled Embeddings with the F-Statistic Loss." NeurIPS 2018. https://papers.nips.cc/paper_files/paper/2018/hash/2b24d495052a8ce66358eb576b8912c8-Abstract.html
- Roth, Ibrahim, Akata, Vincent & Bouchacourt. "Disentanglement of Correlated Factors via Hausdorff Factorized Support." ICLR 2023. https://arxiv.org/abs/2210.07347
- Suter, Miladinović, Schölkopf & Bauer. "Robustly Disentangled Causal Mechanisms." ICML 2019. https://proceedings.mlr.press/v97/suter19a.html
- Träuble et al. "On Disentangled Representations Learned from Correlated Data." ICML 2021. https://proceedings.mlr.press/v139/trauble21a.html

**slot·객체 중심 표현**
- Didolkar et al. "CTRL-O: Language-Controllable Object-Centric Visual Representation Learning." CVPR 2025. https://openaccess.thecvf.com/content/CVPR2025/html/Didolkar_CTRL-O_Language-Controllable_Object-Centric_Visual_Representation_Learning_CVPR_2025_paper.html
- Dittadi et al. "Generalization and Robustness Implications in Object-Centric Learning." ICML 2022. https://proceedings.mlr.press/v162/dittadi22a.html
- Greff et al. "Multi-Object Representation Learning with Iterative Variational Inference." ICML 2019. https://arxiv.org/abs/1903.00450
- Kori et al. "Grounded Object-Centric Learning." ICLR 2024. https://arxiv.org/abs/2307.09437
- Locatello et al. "Object-Centric Learning with Slot Attention." NeurIPS 2020. https://arxiv.org/abs/2006.15055
- Seitzer et al. "Bridging the Gap to Real-World Object-Centric Learning." ICLR 2023. https://arxiv.org/abs/2209.14860
- Singh, Kim & Ahn. "Neural Systematic Binder." ICLR 2023. https://arxiv.org/abs/2211.01177
- Stammer, Wüst, Steinmann & Kersting. "Neural Concept Binder." NeurIPS 2024. https://papers.nips.cc/paper_files/paper/2024/hash/8402cf3031d649066ada24514739f0dd-Abstract-Conference.html
- Wu, Lee & Ahn. "Neural Language of Thought Models." ICLR 2024. https://arxiv.org/abs/2402.01203

**이산 코드·codebook·hash**
- Andreas. "Measuring Compositionality in Representation Learning." ICLR 2019. https://arxiv.org/abs/1902.07181
- Chaabouni et al. "Compositionality and Generalization in Emergent Languages." ACL 2020. https://aclanthology.org/2020.acl-main.407/
- Chen, Bei & Rudin. "Concept whitening for interpretable image recognition." Nature Machine Intelligence 2, 2020. https://doi.org/10.1038/s42256-020-00265-z
- Chun et al. "Probabilistic Embeddings for Cross-Modal Retrieval." CVPR 2021. https://openaccess.thecvf.com/content/CVPR2021/html/Chun_Probabilistic_Embeddings_for_Cross-Modal_Retrieval_CVPR_2021_paper.html
- Dhariwal et al. "Jukebox: A Generative Model for Music." arXiv 2005.00341, 2020. https://arxiv.org/abs/2005.00341
- Ge, He, Ke & Sun. "Optimized Product Quantization." CVPR 2013 (TPAMI 2014). https://people.csail.mit.edu/kaiming/publications/pami13opq.pdf
- Harwath, Hsu & Glass. "Learning Hierarchical Discrete Linguistic Units from Visually-Grounded Speech." ICLR 2020. https://arxiv.org/abs/1911.09602
- Huh, Cheung, Agrawal & Isola. "Straightening Out the Straight-Through Estimator." ICML 2023. https://arxiv.org/abs/2305.08842
- Jégou, Douze & Schmid. "Product Quantization for Nearest Neighbor Search." IEEE TPAMI 33(1), 2011. https://doi.org/10.1109/TPAMI.2010.57
- Łańcucki et al. "Robust Training of Vector Quantized Bottleneck Models." IJCNN 2020. https://arxiv.org/abs/2005.08520
- Li & van Gemert. "Deep Unsupervised Image Hashing by Maximizing Bit Entropy." AAAI 2021. https://arxiv.org/abs/2012.12334
- Lin, Lu, Chen & Zhou. "Learning Compact Binary Descriptors with Unsupervised Deep Neural Networks." CVPR 2016. https://openaccess.thecvf.com/content_cvpr_2016/html/Lin_Learning_Compact_Binary_CVPR_2016_paper.html
- Liong, Lu, Wang, Moulin & Zhou. "Deep Hashing for Compact Binary Codes Learning." CVPR 2015. https://openaccess.thecvf.com/content_cvpr_2015/html/Liong_Deep_Hashing_for_2015_CVPR_paper.html
- Mentzer, Minnen, Agustsson & Tschannen. "Finite Scalar Quantization: VQ-VAE Made Simple." ICLR 2024. https://arxiv.org/abs/2309.15505
- Ng, Zhu, Song & Xiang. "ConceptHash: Interpretable Fine-Grained Hashing via Concept Discovery." CVPR Workshops 2024. https://openaccess.thecvf.com/content/CVPR2024W/FGVC11/html/Ng_ConceptHash_Interpretable_Fine-Grained_Hashing_via_Concept_Discovery_CVPRW_2024_paper.html
- Norouzi, Punjani & Fleet. "Fast Search in Hamming Space with Multi-Index Hashing." CVPR 2012 (TPAMI 2014). https://www.cs.toronto.edu/~fleet/research/Papers/MIH-pami2014.pdf
- Rajput et al. "Recommender Systems with Generative Retrieval." NeurIPS 2023. https://papers.nips.cc/paper_files/paper/2023/hash/20dcab0f14046a5c6b02b61da9f13229-Abstract-Conference.html
- Resnick et al. "Capacity, Bandwidth, and Compositionality in Emergent Language Learning." AAMAS 2020. https://arxiv.org/abs/1910.11424
- Salakhutdinov & Hinton. "Semantic hashing." International Journal of Approximate Reasoning 50(7), 2009. https://doi.org/10.1016/j.ijar.2008.11.006
- Tamkin, Taufeeque & Goodman. "Codebook Features: Sparse and Discrete Interpretability for Neural Networks." ICML 2024. https://proceedings.mlr.press/v235/tamkin24a.html
- van den Oord, Vinyals & Kavukcuoglu. "Neural Discrete Representation Learning." NeurIPS 2017. https://arxiv.org/abs/1711.00937
- Wei, Shen, Sun, Ye & Yang. "A²-Net: Learning Attribute-Aware Hash Codes for Large-Scale Fine-Grained Image Retrieval." NeurIPS 2021. https://papers.nips.cc/paper/2021/hash/2d3acd3e240c61820625fff66a19938f-Abstract.html
- Weiss, Torralba & Fergus. "Spectral Hashing." NIPS 2008. https://papers.nips.cc/paper_files/paper/2008/hash/d58072be2820e8682c0a27c0518e805e-Abstract.html
- Yu et al. "Vector-quantized Image Modeling with Improved VQGAN." ICLR 2022. https://arxiv.org/abs/2110.04627
- Zeghidour et al. "SoundStream: An End-to-End Neural Audio Codec." IEEE/ACM TASLP 30, 2022. https://arxiv.org/abs/2107.03312
- Zhao, Huang, Wang & Tan. "Deep Semantic Ranking Based Hashing for Multi-Label Image Retrieval." CVPR 2015. https://openaccess.thecvf.com/content_cvpr_2015/html/Zhao_Deep_Semantic_Ranking_2015_CVPR_paper.html
- Zheng & Vedaldi. "Online Clustered Codebook." ICCV 2023. https://arxiv.org/abs/2307.15139

**probing·개념 해석·leakage**
- Alain & Bengio. "Understanding intermediate layers using linear classifier probes." arXiv 1610.01644, 2016. https://arxiv.org/abs/1610.01644
- Bahadori & Heckerman. "Debiasing Concept-based Explanations with Causal Analysis." ICLR 2021. https://arxiv.org/abs/2007.11500
- Bau, Zhou, Khosla, Oliva & Torralba. "Network Dissection: Quantifying Interpretability of Deep Visual Representations." CVPR 2017. https://arxiv.org/abs/1704.05796
- Belinkov. "Probing Classifiers: Promises, Shortcomings, and Advances." Computational Linguistics 48(1), 2022. https://aclanthology.org/2022.cl-1.7/
- Elazar, Ravfogel, Jacovi & Goldberg. "Amnesic Probing." TACL 9, 2021. https://aclanthology.org/2021.tacl-1.10/
- Erogullari, Lapuschkin, Samek & Pahde. "Post-Hoc Concept Disentanglement: From Correlated to Isolated Concept Representations." arXiv 2503.05522, 2025. https://arxiv.org/abs/2503.05522
- Espinosa Zarlenga et al. "Towards Robust Metrics for Concept Representation Evaluation." AAAI 2023. https://doi.org/10.1609/aaai.v37i10.26392
- Fong & Vedaldi. "Net2Vec: Quantifying and Explaining How Concepts Are Encoded by Filters in Deep Neural Networks." CVPR 2018. https://openaccess.thecvf.com/content_cvpr_2018/html/Fong_Net2Vec_Quantifying_and_CVPR_2018_paper.html
- Hernandez et al. "Natural Language Descriptions of Deep Visual Features." ICLR 2022. https://arxiv.org/abs/2201.11114
- Hewitt & Liang. "Designing and Interpreting Probes with Control Tasks." EMNLP-IJCNLP 2019. https://aclanthology.org/D19-1275/
- Kim et al. "Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)." ICML 2018. https://proceedings.mlr.press/v80/kim18d.html
- Koh et al. "Concept Bottleneck Models." ICML 2020. https://proceedings.mlr.press/v119/koh20a.html
- Mahinpei, Clark, Lage, Doshi-Velez & Pan. "Promises and Pitfalls of Black-Box Concept Learning Models." arXiv 2106.13314, 2021. https://arxiv.org/abs/2106.13314
- Margeloiu et al. "Do Concept Bottleneck Models Learn as Intended?" ICLR 2021 Workshop on Responsible AI. https://arxiv.org/abs/2105.04289
- Mu & Andreas. "Compositional Explanations of Neurons." NeurIPS 2020. https://arxiv.org/abs/2006.14032
- Pimentel et al. "Information-Theoretic Probing for Linguistic Structure." ACL 2020. https://aclanthology.org/2020.acl-main.420/
- Ramaswamy, Kim, Fong & Russakovsky. "Overlooked Factors in Concept-Based Explanations." CVPR 2023. https://openaccess.thecvf.com/content/CVPR2023/html/Ramaswamy_Overlooked_Factors_in_Concept-Based_Explanations_Dataset_Choice_Concept_Learnability_and_CVPR_2023_paper.html
- Ravichander, Belinkov & Hovy. "Probing the Probing Paradigm: Does Probing Accuracy Entail Task Relevance?" EACL 2021. https://aclanthology.org/2021.eacl-main.295/
- Voita & Titov. "Information-Theoretic Probing with Minimum Description Length." EMNLP 2020. https://aclanthology.org/2020.emnlp-main.14/

**MI·군집 지표**
- Hsu et al. "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units." arXiv 2106.07447, 2021. https://arxiv.org/abs/2106.07447
- Hubert & Arabie. "Comparing partitions." Journal of Classification 2(1), 1985. https://doi.org/10.1007/BF01908075
- Manning, Raghavan & Schütze. Introduction to Information Retrieval. Cambridge University Press, 2008. https://doi.org/10.1017/CBO9780511809071
- Rand. "Objective Criteria for the Evaluation of Clustering Methods." JASA 66(336), 1971. https://doi.org/10.1080/01621459.1971.10482356
- Rosenberg & Hirschberg. "V-Measure: A Conditional Entropy-Based External Cluster Evaluation Measure." EMNLP-CoNLL 2007. https://aclanthology.org/D07-1043/
- Strehl & Ghosh. "Cluster Ensembles – A Knowledge Reuse Framework for Combining Multiple Partitions." JMLR 3, 2002. https://www.jmlr.org/papers/v3/strehl02a.html
- Vinh, Epps & Bailey. "Information Theoretic Measures for Clusterings Comparison." JMLR 11, 2010. https://www.jmlr.org/papers/v11/vinh10a.html

**대조군·무작위화·인과 개입·언어 지도 비교**
- Adebayo et al. "Sanity Checks for Saliency Maps." NeurIPS 2018. https://arxiv.org/abs/1810.03292
- Devillers, Choksi, Bielawski & VanRullen. "Does language help generalization in vision models?" CoNLL 2021. https://aclanthology.org/2021.conll-1.13/
- Fang et al. "Data Determines Distributional Robustness in Contrastive Language Image Pre-training (CLIP)." ICML 2022. https://proceedings.mlr.press/v162/fang22a.html
- Frank, Bugliarello & Elliott. "Vision-and-Language or Vision-for-Language? On Cross-Modal Influence in Multimodal Transformers." EMNLP 2021. https://aclanthology.org/2021.emnlp-main.775/
- Geiger, Lu, Icard & Potts. "Causal Abstractions of Neural Networks." NeurIPS 2021. https://arxiv.org/abs/2106.02997
- Hooker, Erhan, Kindermans & Kim. "A Benchmark for Interpretability Methods in Deep Neural Networks." NeurIPS 2019. https://arxiv.org/abs/1806.10758
- Ojala & Garriga. "Permutation Tests for Studying Classifier Performance." JMLR 11, 2010. https://www.jmlr.org/papers/v11/ojala10a.html
- Santurkar, Dubois, Taori, Liang & Hashimoto. "Is a Caption Worth a Thousand Images? A Controlled Study for Representation Learning." arXiv 2207.07635, 2022. https://arxiv.org/abs/2207.07635
- Vig et al. "Investigating Gender Bias in Language Models Using Causal Mediation Analysis." NeurIPS 2020. https://proceedings.neurips.cc/paper/2020/hash/92650b2e92217715fe312e6fa7b90d82-Abstract.html
- Zhang, Bengio, Hardt, Recht & Vinyals. "Understanding deep learning requires rethinking generalization." ICLR 2017. https://arxiv.org/abs/1611.03530

**학습–배포 불일치·증류**
- Bengio, Vinyals, Jaitly & Shazeer. "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks." NeurIPS 2015. https://arxiv.org/abs/1506.03099
- Hinton, Vinyals & Dean. "Distilling the Knowledge in a Neural Network." arXiv 1503.02531, 2015. https://arxiv.org/abs/1503.02531
- Hoffman, Gupta & Darrell. "Learning with Side Information through Modality Hallucination." CVPR 2016. https://openaccess.thecvf.com/content_cvpr_2016/html/Hoffman_Learning_With_Side_CVPR_2016_paper.html
- Lopez-Paz, Bottou, Schölkopf & Vapnik. "Unifying distillation and privileged information." ICLR 2016. https://arxiv.org/abs/1511.03643
- Ma et al. "SMIL: Multimodal Learning with Severely Missing Modality." AAAI 2021. https://arxiv.org/abs/2103.05677
- Ranzato, Chopra, Auli & Zaremba. "Sequence Level Training with Recurrent Neural Networks." ICLR 2016. https://arxiv.org/abs/1511.06732
- Stanton, Izmailov, Kirichenko, Alemi & Wilson. "Does Knowledge Distillation Really Work?" NeurIPS 2021. https://arxiv.org/abs/2106.05945
- Vapnik & Vashist. "A new learning paradigm: Learning using privileged information." Neural Networks 22(5–6), 2009. https://doi.org/10.1016/j.neunet.2009.06.042

**중복·유사도**
- Bardes, Ponce & LeCun. "VICReg." ICLR 2022. https://arxiv.org/abs/2105.04906
- Kornblith, Norouzi, Lee & Hinton. "Similarity of Neural Network Representations Revisited." ICML 2019. https://arxiv.org/abs/1905.00414
- Li, Tu, Yang, Lyu & Zhang. "Multi-Head Attention with Disagreement Regularization." EMNLP 2018. https://arxiv.org/abs/1810.10183
- Michel, Levy & Neubig. "Are Sixteen Heads Really Better than One?" NeurIPS 2019. https://arxiv.org/abs/1905.10650
- Voita, Talbot, Moiseev, Sennrich & Titov. "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned." ACL 2019. https://arxiv.org/abs/1905.09418
- Wang & Isola. "Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere." ICML 2020. https://arxiv.org/abs/2005.10242
- Zbontar, Jing, Misra, LeCun & Deny. "Barlow Twins." ICML 2021. https://arxiv.org/abs/2103.03230

**grounding·위치 평가·dense CLIP**
- Arras, Osman & Samek. "CLEVR-XAI: A benchmark dataset for the ground truth evaluation of neural network explanations." Information Fusion 81, 2022. https://doi.org/10.1016/j.inffus.2021.11.008
- Lan et al. "ClearCLIP: Decomposing CLIP Representations for Dense Vision-Language Inference." ECCV 2024. https://arxiv.org/abs/2407.12442
- Li et al. "A Closer Look at the Explainability of Contrastive Language-Image Pre-training." Pattern Recognition 2025. https://arxiv.org/abs/2304.05653
- Plummer et al. "Flickr30k Entities." ICCV 2015. https://openaccess.thecvf.com/content_iccv_2015/html/Plummer_Flickr30k_Entities_Collecting_ICCV_2015_paper.html
- Wang, Mei & Yuille. "SCLIP: Rethinking Self-Attention for Dense Vision-Language Inference." ECCV 2024. https://arxiv.org/abs/2312.01597
- Wang et al. "Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks." CVPR Workshops 2020. https://openaccess.thecvf.com/content_CVPRW_2020/html/w1/Wang_Score-CAM_Score-Weighted_Visual_Explanations_for_Convolutional_Neural_Networks_CVPRW_2020_paper.html
- Xu et al. "GroupViT: Semantic Segmentation Emerges from Text Supervision." CVPR 2022. https://arxiv.org/abs/2202.11094
- Zhang et al. "Top-down Neural Attention by Excitation Backprop." ECCV 2016; IJCV 126(10), 2018. https://arxiv.org/abs/1608.00507
- Zhou, Loy & Dai. "Extract Free Dense Labels from CLIP." ECCV 2022. https://arxiv.org/abs/2112.01071

**CLIPScore 계열·영역 CLIP**
- Ghosh, Hajishirzi & Schmidt. "GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment." NeurIPS 2023 Datasets & Benchmarks. https://arxiv.org/abs/2310.11513
- Hessel et al. "CLIPScore: A Reference-free Evaluation Metric for Image Captioning." EMNLP 2021. https://aclanthology.org/2021.emnlp-main.595/
- Hu et al. "TIFA: Accurate and Interpretable Text-to-Image Faithfulness Evaluation with Question Answering." ICCV 2023. https://openaccess.thecvf.com/content/ICCV2023/html/Hu_TIFA_Accurate_and_Interpretable_Text-to-Image_Faithfulness_Evaluation_with_Question_Answering_ICCV_2023_paper.html
- Li, Li, Xiong & Hoi. "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation." ICML 2022. https://proceedings.mlr.press/v162/li22n.html
- Liang et al. "Open-Vocabulary Semantic Segmentation with Mask-adapted CLIP." CVPR 2023. https://openaccess.thecvf.com/content/CVPR2023/html/Liang_Open-Vocabulary_Semantic_Segmentation_With_Mask-Adapted_CLIP_CVPR_2023_paper.html
- Lin et al. "Evaluating Text-to-Visual Generation with Image-to-Text Generation." ECCV 2024. https://arxiv.org/abs/2404.01291
- Sarto et al. "Positive-Augmented Contrastive Learning for Image and Video Captioning Evaluation." CVPR 2023. https://openaccess.thecvf.com/content/CVPR2023/html/Sarto_Positive-Augmented_Contrastive_Learning_for_Image_and_Video_Captioning_Evaluation_CVPR_2023_paper.html
- Shtedritski, Rupprecht & Vedaldi. "What does CLIP know about a red circle? Visual prompt engineering for VLMs." ICCV 2023. https://arxiv.org/abs/2304.06712
- Sun et al. "Alpha-CLIP: A CLIP Model Focusing on Wherever You Want." CVPR 2024. https://openaccess.thecvf.com/content/CVPR2024/html/Sun_Alpha-CLIP_A_CLIP_Model_Focusing_on_Wherever_You_Want_CVPR_2024_paper.html
- Tschannen et al. "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features." arXiv 2502.14786, 2025. https://arxiv.org/abs/2502.14786
- Xie et al. "FG-CLIP: Fine-Grained Visual and Textual Alignment." ICML 2025. https://proceedings.mlr.press/v267/xie25k.html
- Zhong et al. "RegionCLIP: Region-based Language-Image Pretraining." CVPR 2022. https://openaccess.thecvf.com/content/CVPR2022/html/Zhong_RegionCLIP_Region-Based_Language-Image_Pretraining_CVPR_2022_paper.html

**CLIP을 쓰는 해석 방법과 그 평가**
- Bai et al. "Interpreting Neurons in Deep Vision Networks with Language Models" (Describe-and-Dissect). arXiv 2403.13771, 2024. https://arxiv.org/abs/2403.13771
- Bhalla et al. "Interpreting CLIP with Sparse Linear Concept Embeddings (SpLiCE)." NeurIPS 2024. https://arxiv.org/abs/2402.10376
- Bykov et al. "Labeling Neural Representations with Inverse Recognition." NeurIPS 2023. https://arxiv.org/abs/2311.13594
- Gandelsman, Efros & Steinhardt. "Interpreting CLIP's Image Representation via Text-Based Decomposition." ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/5085a2b8c298edeadc46b9ffe6df5f64-Abstract-Conference.html
- Kalibhat et al. "Identifying Interpretable Subspaces in Image Representations." ICML 2023. https://proceedings.mlr.press/v202/kalibhat23a.html
- Kopf et al. "CoSy: Evaluating Textual Explanations of Neurons." NeurIPS 2024. https://arxiv.org/abs/2405.20331
- Oikarinen & Weng. "CLIP-Dissect: Automatic Description of Neuron Representations in Deep Vision Networks." ICLR 2023. https://arxiv.org/abs/2204.10965
- Oikarinen, Das, Nguyen & Weng. "Label-Free Concept Bottleneck Models." ICLR 2023. https://arxiv.org/abs/2304.06129
- Oikarinen, Yan & Weng. "Evaluating Neuron Explanations: A Unified Framework with Sanity Checks." ICML 2025. https://arxiv.org/abs/2506.05774
- Rao et al. "Discover-then-Name: Task-Agnostic Concept Bottlenecks via Automated Concept Discovery." ECCV 2024. https://arxiv.org/abs/2407.14499
- Roth et al. "Waffling around for Performance: Visual Classification with Random Words and Broad Concepts." ICCV 2023. https://openaccess.thecvf.com/content/ICCV2023/html/Roth_Waffling_Around_for_Performance_Visual_Classification_with_Random_Words_and_ICCV_2023_paper.html
- Srivastava, Yan & Weng. "VLG-CBM: Training Concept Bottleneck Models with Vision-Language Guidance." NeurIPS 2024. https://arxiv.org/abs/2408.01432
- Yang et al. "Language in a Bottle: Language Model Guided Concept Bottlenecks for Interpretable Image Classification." CVPR 2023. https://openaccess.thecvf.com/content/CVPR2023/html/Yang_Language_in_a_Bottle_Language_Model_Guided_Concept_Bottlenecks_for_CVPR_2023_paper.html

**CLIP 점수의 실패 양상**
- Agarwal et al. "Do Image-Text Metrics Respect Semantic Invariances?" arXiv 2605.24702, 2026. https://arxiv.org/abs/2605.24702
- Ahmadi & Agrawal. "An Examination of the Robustness of Reference-Free Image Captioning Evaluation Metrics." Findings of EACL 2024. https://doi.org/10.18653/v1/2024.findings-eacl.14
- Cho et al. "Fine-grained Image Captioning with CLIP Reward." Findings of NAACL 2022. https://arxiv.org/abs/2205.13115
- Gomes, Martins & Zerva. "A Conformal Risk Control Framework for Granular Word Assessment and Uncertainty Calibration of CLIPScore Quality Estimates." Findings of ACL 2025. https://arxiv.org/abs/2504.01225
- Hsieh et al. "SugarCrepe: Fixing Hackable Benchmarks for Vision-Language Compositionality." NeurIPS 2023 Datasets & Benchmarks. https://arxiv.org/abs/2306.14610
- Kynkäänniemi et al. "The Role of ImageNet Classes in Fréchet Inception Distance." ICLR 2023. https://arxiv.org/abs/2203.06026
- Liang et al. "Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning." NeurIPS 2022. https://arxiv.org/abs/2203.02053
- Rambhatla & Misra. "SelfEval: Leveraging the discriminative nature of generative models for evaluation." arXiv 2311.10708, 2023. https://arxiv.org/abs/2311.10708
- Thrush et al. "Winoground: Probing Vision and Language Models for Visio-Linguistic Compositionality." CVPR 2022. https://openaccess.thecvf.com/content/CVPR2022/html/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.html
- Yuksekgonul et al. "When and why vision-language models behave like bags-of-words, and what to do about it?" ICLR 2023. https://arxiv.org/abs/2210.01936

---

## 13. 확인하지 못한 부분과 메모

- **학회 정보를 원 페이지가 아니라 arXiv 주석이나 2차 목록에서만 확인한 것**:
  - Alain & Bengio (arXiv로 인용)
  - Harwath et al. (ICLR 2020)
  - Network Dissection (CVPR 2017)
  - Describe-and-Dissect (TMLR 2025로 알려져 있으나 arXiv로 인용)
  - Santurkar et al. (ICLR 2023 판본; arXiv로 인용)
  - Mahinpei et al., Erogullari et al. (arXiv로 인용)
  - Resnick et al. (AAMAS 2020)
  - Almudévar & Ortega (OpenReview에 TMLR 게재로 표시되나 연도 미확인; arXiv로 인용)
  - HuBERT 저널판 (TASLP 29, 2021; arXiv로 인용)
  - CLIP-Dissect, LF-CBM, DINOSAUR, ARO, Kynkäänniemi (ICLR 2023)
  - Slot Attention (NeurIPS 2020), ROAR (NeurIPS 2019), MaskCLIP (ECCV 2022)
  - Cho et al. (Findings NAACL 2022), Gomes et al. (Findings ACL 2025)
  - SpLiCE (NeurIPS 2024), Discover-then-Name (ECCV 2024)
- **본문을 직접 확인하지 못한 내용**:
  - Brin et al. (DIC)의 "conviction" 정의: 2차 자료로만 확인
  - Manning et al. (2008)에서 purity와 NMI를 정의한 절
  - mBO의 기원(Pont-Tuset et al. 2017)과 FG-ARI 규약(IODINE / MONet): Seitzer et al.과 Locatello et al.의 인용에서 가져옴
- **원 페이지를 확인한 것**: Agarwal et al. (2026, arXiv 2605.24702), Oikarinen, Yan & Weng (ICML 2025), Tamkin et al. (PMLR 235, ICML 2024), Espinosa Zarlenga et al. (AAAI 2023)은 이 문서 작성자가 원 페이지를 직접 다시 열어 확인했다.
- **SigLIP 2의 독립성**: 논문에 OpenAI CLIP 초기화에 대한 언급이 없다는 데서 추론한 것이다. 명시적 진술은 아니다.
- **codebook collapse를 처음 관찰한 문헌**은 확정하지 못했다. Jukebox(2020.04)는 이미 알려진 현상으로 소개하고, Łańcucki et al.(2020.05)도 거의 같은 시기다.
- **새로움 주장 주의**: §1의 "쌍 단위 same-code lift + 지정 slot 대 나머지 log 비"와 §10의 "지도 대상을 돌려 신호가 따라가는지"를 쓴 선행 연구는 이번 검색 범위에서 찾지 못했다. 논문에서 새로움을 주장하려면 별도의 검색이 더 필요하다.
