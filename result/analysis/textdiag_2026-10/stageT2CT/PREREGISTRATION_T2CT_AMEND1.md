# T2CT 사전 등록 amendment 1 (2026-11-29, 결과 전·학습 전·실데이터 실행 전)

**근거.** 감독 groundeddna-a9의 조기 검토 `T2CT_prereg_and_T2C_closure_review_20261129.json`(b123a859) 가운데 T2CT-FIX-W1과 T2CT-FIX-SEED.

**적용 방식.**
- 원본 `PREREGISTRATION_T2CT.md`(74d5679a)는 바꾸지 않는다. 이 문서가 그 위에 덧붙는다.
- 결과와 실데이터 실행은 아직 하나도 없다.

## F1. G-mech의 w1 범위 (원본 115행, T2CT-FIX-W1)
- 원문 "w1은 [.5, 1)이다"를 **"w1은 [.5, 1]이다"**로 고친다.
  - d1 = 0 < d2(token이 codeword 위에 있음)와 d1 = d2 = 0은 모두 유효한 w1 = 1을 낸다.
  - 가중치 식(§1)은 바꾸지 않는다.
- 혼합이 실제로 작동한다는 증거는 이와 **별도의 조건**으로 둔다: 학습 log의 `codon_mix_img_changed_s*` 가운데 0보다 큰 slot이 하나 이상 있어야 한다(원본 115행 앞 문장). w1이 1보다 작다는 것을 작동 증거로 쓰지 않는다.

## F2. G-nest의 args.txt 허용 차이 (원본 131행, T2CT-FIX-SEED)
- 허용 목록에서 **seed를 뺀다.** 남는 허용 차이는 다음뿐이다.
  - path류(save_result_path, save_log_path 등 경로 값)
  - date, tag, stop_after_epoch
  - 새 metadata key `codon_input_mix=top1`(기준에 없고 새 run에만 있음)
- 각 비교 쌍의 `random_seed`는 manifest에 고정한 같은 데이터셋·seed 기준 run의 값과 **같아야 한다**(42/43/44).
- `val_split_seed`(P0 split seed)는 모든 run에서 42로 고정이다.
- 정규화가 필요한 값은 manifest의 entry identity(데이터셋·seed·기준 경로)와 비교한다. 그 밖의 seed 불일치는 허용하지 않는다.
- 위반하면 G-nest의 기술 실패다. 원본 §3 G-nest의 실패 처리를 그대로 따른다: 그 데이터셋·seed의 CURRENT 비교는 P와 L 모두 NOT ESTABLISHED이고, 자동 진행·대체·추가 cell은 없다.

## 범위
- 나머지 판정, endpoint, gate는 원본 그대로다.
- 실행 허가가 아니다. scientific_goal_met=false.
