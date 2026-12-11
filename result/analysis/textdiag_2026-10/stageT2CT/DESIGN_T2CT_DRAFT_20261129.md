# T2CT 설계·사전 등록 초안 — top-2 codeword 가중합 codon 입력을 학습과 추론 모두에 적용 (2026-11-29, 감독 검토용 초안, 결과 전)

**상태:** 초안이다. 아직 고정본이 아니며 구현·실행은 없다. 감독 검토 뒤 결정 사항(§7)을 반영해 `PREREGISTRATION_T2CT.md`로 고정하고, 그 sha로 패키지를 만든다.

**사용자 지시**
- 11-29 제안 원문: "codeword → (continuous) codon으로 linear layer를 통과하여 생성될 때, 기존에는 top-1 codeword로 결정됐다면, 내 제안에서는 top-2 codeword를 합/가중합/concat 해서 layer를 통과하는 것"
- 11-29 T2C 보고 직후 질문에 대한 답: "학습 arm 열기"
- 기존 결정:
  - CURRENT와 CPD 둘 다 base로 삼고, 결과를 합치지 않는다(11-29).
  - 모든 실험에 긴 길이 endpoint를 넣는다(11-28).
  - epoch checkpoint와 민감도를 남긴다(10-14).
- 범위 밖: concat, student router 5a.

**근거 (T2C, 학습 없음, seed 42)**
- CPD는 COCO·NUS에서 사전 등록 조건이 성립했다. CURRENT는 COCO M2가 미달했다.
- 양성은 주로 Hamming ≤ 1 근접 공유의 증가였다. 정확 공유와 선택성은 축에 따라 오르지 않거나 내려갔다.
  - CPD COCO 행동: exact-E1 −.0157, near-U1 +.0320
  - CPD COCO 장소: exact precision −.0186 [−.0368, +.0002]
- T2C는 top-1로 학습된 head의 what-if이므로 이 학습 arm의 결과를 예측하지 않는다.
- 이 arm이 묻는 것: 학습 중에도 head가 섞인 입력을 받으면, 같은 요소 쌍의 **정확한** codon 공유가 늘어나는가.

## 1. 변경 (flag 하나, 기본값은 지금과 비트 동일)

**flag:** `--codon_input_mix {top1, top2_weighted}`, 기본값 `top1`. 이름 충돌이 없음을 grep으로 확인했다(config / model / train / loss에 top2·codon_input_mix·codeword_mix 0건).

**규칙** — T2C의 rule W와 같고, local slot 1–4에만 적용한다. global slot 0은 top-1 그대로다.
- 거리
  - quantizer가 계산한 제곱 L2 거리에 √를 취한다.
  - 비활성 codeword는 이미 +inf다.
  - 정렬은 stable이다. k1은 기존 argmin 배정과 같아야 한다. 이는 forward 안의 assert와 테스트로 확인한다.
- 가중치
  - w1 = d2 / (d1 + d2), w2 = 1 − w1
  - d1 = d2 = 0이거나 d2 = inf이면 w1 = 1이다.
  - 가중치는 detach한다. 즉 거리를 통해 gradient가 흐르지 않는다.
- head 입력: x = z + (w1·C[k1] + w2·C[k2] − z).detach(). z는 quantizer 입력 token이다.
  - 값은 혼합 codeword이고, z로 가는 gradient는 지금의 STE와 같은 항등이다.
  - 바뀌는 것은 codon head가 받는 값과, 그 값을 거친 손실 gradient의 크기뿐이다.
- 계산 위치: `SemanticCodebookQuantizer.forward` 안에서, EMA 갱신 **전의** codebook으로 계산해 별도 출력(`quantized_tokens_codon`)으로 돌려준다.
  - 이유: quantizer가 반환한 뒤 codebook을 다시 읽으면, 학습 중에는 EMA가 이미 갱신한 값을 섞게 된다.
- 적용 경로
  - 이미지 codon 경로(`model_siglip2.py` head_src, 현재 6667행): 학습의 두 view, validation, 추출/배포 forward 모두
  - text DNA 경로의 codon 입력(현재 4572–4583행): 같은 규칙. 결정 D1을 보라.
- 그대로 두는 것
  - VQ 배정 index, EMA 갱신(top-1 소속), dead-code revival, commitment
  - codeword를 읽는 다른 손실(xmodal_commit, text_code_kl 등)
  - routing, BIOG 투영, 저장 code 길이(15 nt)
- validator 거부(혼합의 선형성과 STE 가정이 깨지는 조합)
  - `disable_global_gate` False
  - `codon_input_source routed`
  - `codon_residual_gamma` > 0
  - `codon_text_anchor` True
  - `codon_head_hidden_dim` > 0
  - `codon_chunk_layernorm` True
  - Gumbel on
  - `distance_mode cosine`
  - `quant_center_local`
  - `sphere_local`
  - `pq_slot_subspace`
  - concept layout / label EMA
  - quantizer bypass
- 진단 출력: batch마다 local slot별 평균 w1과, top-1 codon 대비 바뀐 비율. 로그 열을 추가하는 것은 결정 D4를 보라.

## 2. Arm, cell, endpoint (TCX와 같은 형식)

**arm**

| 이름 | 명령 | 새로 학습 |
|---|---|---|
| CUR-T2 | CURRENT(ds, s) + `--codon_input_mix top2_weighted` | 9 |
| CPD-T2 | CPD(ds, s) + `--codon_input_mix top2_weighted` | 9 |
| CUR-B (긴 길이 기준) | CURRENT(ds, s), stop 59 | 9 |
| CPD-B | TCX BASE N59 run s42–44 재사용(11-28 학습, 3 데이터셋 × 3 seed, e004–e059 checkpoint 12개) | 0 |

- 모든 cell은 `--stop_after_epoch 59`다. `-e 60`, lr horizon 60, Sinkhorn horizon(COCO 45, NUS·Flickr 10)은 짧은 recipe와 같다.
- 명령은 생성기가 만든다. TCX `gen_tcx.py` 방식으로 기존 seed 명령에 token만 더하고, 바뀐 token을 검사한다.
- 합계: 학습 cell 27개(3 데이터셋 × seed 42/43/44). GPU 0–5는 지금 모두 비어 있다(11-29 12:5x 확인).
- 추정(측정 아님)
  - wall: TCX 18 cell이 6 GPU에서 약 2.5시간이었으므로 약 3.8시간
  - 저장: TCX 18 run이 13.66 GiB였으므로 약 20.5 GiB(epoch checkpoint 12개 모두 보존, 최대치 기준)
  - 디스크 여유: / 111 GB

**endpoint**: 주 endpoint P = COCO e044, NUS·Flickr e009. 긴 endpoint L = e059. 이른 endpoint e004(COCO는 e019도)는 서술만 한다. best epoch는 고르지 않는다.

## 3. 사전 gate (결과 전 고정, 각각 실패하면 다음으로 가지 않음)
- **G-off: 기본값 동일성.** flag가 없는 현재 tree로 짧은 cell을 돌려 기존 run과 비교한다. Flickr CPD s42, epoch 0–4.
  - log.csv 행이 문자열 그대로 같아야 하고, e004 tensor가 비트 단위로 같아야 한다.
  - 기준은 11-24 CPD Flickr s42다(TCX nest gate에서 이미 TCX BASE와 같음이 확인된 run).
- **G-nest: CUR-B.** CUR-B s42의 주 endpoint까지 log.csv 행과 e009/e044 tensor가 기존 CURRENT s42 run(SR attempt-2 code의 checkpoint)과 같아야 한다.
  - 이 gate는 cell 뒤에 확인한다. 실패하면 CUR-B 비교는 NA로 둔다.
- **G-mech: smoke.** CPD-T2 Flickr s42, epoch 0–4. 다음을 확인한다.
  - args.txt에 flag가 있다.
  - 학습 forward에서 혼합이 실제로 작동한다: 바뀐 codon 비율 > 0, k1 = 배정 index, local slot만 바뀌고 slot 0은 그대로.
  - 저장 checkpoint로 offline head에 w = (1, 0)을 넣으면 top-1 head 출력이 재현된다.
  - 추출 경로(SR extraction 도구)가 flag를 읽어 같은 혼합을 적용한다. 학습 forward의 validation codon과 추출 codon이 같아야 한다.
  - non-finite 값이 없다.
- **합성 테스트와 mutant**(CPU, 격리 snapshot)
  - 기본값 forward 비트 동일
  - 혼합 값 = 손계산
  - weight detach, z로 가는 gradient = top-1 STE와 같음
  - EMA가 top-1 소속으로만 갱신됨
  - text 경로에도 같은 규칙
  - validator 거부 각각
  - 비활성 codeword 제외, 동점일 때 k1 = argmin
  - mutant마다 조건 전체를 끈다.

## 4. 채점 (학습 뒤 별도 패키지·별도 감독 확인; 범위만 지금 고정)
- SR 채점 도구를 TCX와 같은 방식으로 쓴다. 모집단은 attempt-2와 같다(COCO 1000/9000, NUS 1050/9450, Flickr 500/4500).
- CTRL: 기존 CURRENT s42와 CPD s42의 주 endpoint를 재추출하면 SR attempt-2 code와 비트 단위로 같아야 한다.
- 짝 비교: CUR-T2 − CUR-B, CPD-T2 − CPD-B. 같은 seed, 같은 endpoint끼리 비교하고 base를 서로 섞지 않는다.
- 지표
  - own-slot E1 / U1 / precision: exact와 near(Hamming ≤ 1) 둘 다
  - own-slot AP와 own − other 우위
  - A층 축별 AP@R
  - label mAP@R(legacy와 tie-aware를 따로)
  - gallery unique, 무관 쌍 충돌

## 5. 판정 (base마다 따로, COCO·NUS로 판정, Flickr는 보고만)
- 주 목적은 TCX와 같다. **(나) 같은 의미 공유의 개선**: exact own-slot 지표로 TCX §5.3의 B1, B2, C1–C4를 그대로 쓴다.
  - B1: 판정 축의 절반 이상에서 exact E1 Δ > 0이 3/3이다.
  - B2: 어느 축에서도 exact E1 Δ < 0이 3/3이 아니다.
  - C1: 어느 축에서도 exact U1 Δ > 0이 3/3이 아니다.
  - C2: 어느 축에서도 own AP가 3 seed 모두 ▼가 아니다.
  - C3: 3-seed 평균 mAP@R ≥ base − .008이다.
  - C4: 무관 쌍 충돌비 ≤ 1.00이다.
- **(가) 선택성 절충**(보조, 이름 붙임): TCX A1 + C1–C4.
- **(나′) 근접 공유**(보조, 이름 붙임, T2C와 이어짐): (나)와 같은 구조에 near-E1 / near-U1을 쓴다. 결정 D3을 보라.
  - (나′)만 통과하고 (나)가 실패하면 결론은 "근접 공유만 늘었다"이다. 연구 목표인 같은 codon 공유의 근거로 쓰지 않는다.
- 주 endpoint와 긴 endpoint는 따로 판정한다. 둘이 엇갈릴 때의 해석은 TCX §5.4 표를 그대로 쓴다.
- 결과를 본 뒤 유리한 판정을 고르지 않는다. 어느 판정이 통과해도 자동 채택은 없고, 기본값 변경은 사용자가 결정한다. scientific_goal_met=false.
- 실패할 때의 해석: "시험한 recipe·혼합 규칙에서 미리 정한 조건을 충족하지 못했다." 이것으로 top-2 계열 전체나 concat을 판정하지 않는다.

## 6. 범위 밖
- concat(head 입력 차원 변경)
- 정규화하지 않은 합
- 혼합 규칙·온도 탐색, top-k > 2
- student router 5a
- 4 seed 이상, 다른 arm과의 결합
- 공식 test, horizon 변경

## 7. 감독 검토가 필요한 결정 (내 제안을 먼저 적음)
- **D1 text 경로.** 제안: 이미지와 같은 규칙을 적용한다(대칭).
  - 이유: 사용자 안은 "codeword → codon 변환" 자체를 바꾸는 것이다. text_hash_ntxent가 비교하는 image codon과 text codon이 같은 변환을 거쳐야 목표가 어긋나지 않는다.
  - 대안: 이미지만 적용. 이번에 돌리지 않는다.
- **D2 seed 범위.** 제안: 3 seed를 한 번에 돌린다(27 cell, TCX와 같음).
  - 이유: 판정이 3/3 규칙이고, CUR-B 긴 길이 기준이 어차피 필요하다.
  - 대안: seed 42 screen(9 cell, 약 1.3시간) → 조건부 확장.
- **D3 근접 판정 (나′)을 보조로 둘지.** 제안: 이름 붙인 보조로 둔다. 주 판정은 exact (나)다.
- **D4 학습 로그 열.** 제안: `train_codon_mix_w1_mean`과 `train_codon_mix_changed`를 추가한다. flag가 꺼져 있으면 열을 만들지 않아 기본값 log.csv가 비트 동일하다.
  - 대안: 로그를 추가하지 않고 smoke harness로만 측정한다.

## 8. 진행 순서
1. 감독이 이 초안을 검토한다.
2. 고정 사전 등록을 만든다.
3. 격리 snapshot에서 구현한다(`/home/yschoi/gdna_bb_dev/t2ct_20261129/`, 기본값 off). 테스트·mutant를 거쳐 소스 패키지를 낸다.
4. 감독 확인 → shared tree 적용(그 tree를 import하는 실행이 없을 때) → 회귀 suite → G-off.
5. smoke(G-mech) → 보고 → 감독 확인 → 27 cell → check-cells → 채점 패키지 → 감독 확인 → 채점 → 판정 → MODI → 사용자 보고.
