# D-b (텍스트 block 10–11 학습) 전 텍스트 특징 소비처 목록과 처리안 — 제출본 v1 (2026-11-25)

근거:
- `plan_backbone_adaptation_20261125.md` v2.1 §3 텍스트.
- 감독 요구(audit_SR_W_BB_plans C4, WK3 승인 메시지 §4): `cached_text_part_raw`뿐 아니라 `text_part_transformed` / `centered` / `text_global_feat`, dynamic temperature 소비처까지 목록과 gradient 경로를 낸 뒤 D-b로 넘어간다.

조사 방법:
- 읽기 전용으로 코드를 조사했다(`/home/yschoi/gdna_textdiag`, CPD Flickr args.txt 기준으로 활성 여부 판단).
- 핵심 줄은 원본에서 직접 다시 확인했다: model 4905–4909, 5238–5245, 5521–5528; loss 1770–1782, 3763–3773.
- 줄 번호는 지금 공유 트리 기준이다. BB snapshot에서는 추가된 줄만큼 밀린다.

## 1. 지금 CPD에서 텍스트 특징이 쓰이는 방식

- 입력 변수 하나(`feats["text_part_raw"]` = `cached_text_part_raw`, model 4691)가 두 역할을 한다.
  - **입력**: whitening → slot text adapter → routing anchor / text code 경로.
  - **온도·통계**: `text_global_feat`(5245), `text_part_centered`(5240–5243), `text_part_transformed`(4909).
- 지금은 cache 값이라 둘을 나눌 필요가 없었다. D-b에서 입력을 live로 바꾸면 온도·통계도 함께 live가 된다(F0).
- 텍스트 쪽으로 gradient를 주는 활성 손실은 셋이다.
  - Wasserstein(.15): routing anchor → `ot_cost`
  - text_hash_ntxent(.05): text code
  - xmodal_commit의 텍스트 쪽(.05 × .5)
- `routing_plan_detach_pool`이라 pooling 경로로는 gradient가 가지 않는다. **예외: cibhash dynamic τ**(아래 T1).

## 2. 분류표 (활성 = CPD에서 실제로 계산·사용)

| 항목 | 위치 | 분류 | detach | 활성 | D-b 처리 |
|---|---|---|---|---|---|
| 입력 원천 | m 4691, 4856 | 입력 | 아니오 | 예 | 새 live 변수로 바꾼다(0열은 정확히 0) |
| per-slot whitening | m 4883–4884 (μ / W 버퍼는 offline 통계) | 입력(통계는 고정) | 아니오 | 예 | live 입력에 고정 μ / W를 적용 |
| slot text adapter → `text_part_tokens` | m 4944–4953 | 입력 | 아니오 | 예 | live |
| routing anchor → `ot_cost` | m 5132, 5561–5566, 5878; l 3083 | 입력 | 아니오 | 예 | live (gradient 경로 1) |
| text code 경로 | m 6617–6636; l 3146–3361 | 입력 | 아니오 | 예 | live (경로 2) |
| xmodal 텍스트 쪽 | l 3440 | 입력 | 아니오 | 예 | live (경로 3) |
| **T1 `text_global_feat`** | m 5245 → l 3765–3772 → 1774–1780 | **온도** | **아니오** | **예** (cibhash dyn τ, α .3, raw space) | **반드시 cache 값으로 바꾼다.** live면 τ를 통해 block으로 gradient가 샌다. 추가로 `.detach()` |
| T2 `text_part_centered` | m 5240–5243 | 온도 공간 | 예 | 계산만, 소비 없음 | cache 값으로 |
| T3 `text_part_transformed` | m 4909 | 온도·공유 표 | 예 | 계산만, 소비 없음 | `whiten(cache).detach()` |
| ntxent dyn τ | l 3679, 1017–1030 | 온도 | 아니오(text_cos) | 아니오(λ 0) | cache 값으로(T1과 같은 출력을 읽는다) |
| anchor_pred target | m 5222 | target | 예 | 아니오 | cache 값으로 |
| anchor memory 자기 제외 | m 5076 | 통계(벡터 일치) | — | 아니오 | cache 값으로 |
| u2 caption / axis_soft / concept / clip_dense / ground plan / concept EMA | m 5235, 5301, 5362, 5908, 6368 | target·label | 예 / no_grad | 아니오 | 이미 `cached_text_part_raw`를 직접 읽는다(변경 없음) |
| eval 텍스트 DNA fallback | m 6583–6596 | 입력(validation 손실값만) | no_grad | val만 | cache 유지 |
| prototype EMA, 손실 쪽 EMA anchor | m 5175–5189; l 3077 | 통계(CPD에서 읽히지 않음) | no_grad | 갱신만 | 영향 없음 |
| offline 파일 판독(whitening npz, arch_exp, anchor_memory, caption_relation, a3_v2 near scorer) | §3 of the audit | 통계·표 | 파일 | npz와 a3_v2만 | 파일을 읽으므로 자동으로 고정 |
| **F1 text_code_kl `p_t`** | l 3894, 1404 / 1434 | 모델 출력에서 온 target | 예 | 예 | 결정 필요 |
| **F1 xmodal 시각 쪽 target `q_t`** | l 3433 | 모델 출력에서 온 target | 예 | 예 | 결정 필요 |
| **F2 anchor_distill 교사** | m 5528; l 3623–3629 | 모델 출력에서 온 target | 예 | 예 | 결정 필요 |
| **F2 plan_distill 교사** | m 5956–5958; l 3559–3567 | 모델 출력에서 온 target | 예 | 예 | 결정 필요 |
| F3 이미지 codebook EMA | m 6381 (`ema_writer=caption`) | 간접 통계 | EMA | 예 | anchor가 live이면 따라 움직인다(피할 수 없음) |
| view 2 forward | t 2234 | 입력(view 2 텍스트 출력을 읽는 손실은 없음) | — | 예 | view 1과 같은 live 값을 detach해서 넘긴다(두 번째 backward 방지) |

## 3. 처리안 (D-b 구현 시)

1. live 텍스트 특징을 새 변수로 만들고, 입력 자리(m 4856, routing-only 4971)에만 넣는다. T1–T3, anchor_pred target, memory 자기 제외는 `cached_text_part_raw`를 읽게 바꾼다.
2. cibhash / ntxent dynamic τ에 넣는 텍스트 특징에 `.detach()`를 더한다. 지금 CPD에서는 값이 바뀌지 않는다(cache라 gradient가 없음). G1으로 비트 동일을 확인한다.
3. live 특징은 step당 한 번(view 1) 계산하고, view 2에는 같은 값을 detach해 넘긴다.
4. 양성 대조: 고정 block으로 다시 계산한 live 특징과 cache `text_part`의 최소 cos ≥ .999(텍스트 prefix 생성 때), step 0에서 같은 비교를 한 번 더 한다.
5. 테스트:
   - T1–T3가 cache 값과 같다(학습 block을 바꿔도 변하지 않는다).
   - τ 경로로 block에 gradient가 0이다.
   - 입력 경로 셋으로는 block에 gradient가 있다.
   - 기본값 off 동일성.
   - mutant: T1을 live로 둠, detach 제거.

## 4. 감독 결정 요청 (F1, F2)

- **F1과 F2는 데이터 통계가 아니라 모델 출력에서 온 target이다.**
  - text_code_kl `p_t`와 xmodal `q_t`는 지금도 학습되는 text adapter와 함께 움직인다.
  - anchor_distill / plan_distill 교사는 "이 forward가 실제로 쓴 anchor와 plan"으로 정의되어 있다(m 5523–5524 주석).
- 둘 다 detach되어 block으로 gradient는 가지 않는다. 그러나 값은 block과 함께 움직인다.
- **내 제안: 지금 정의 그대로 두고(모델 출력 target), 한계로 적는다.**
  - 고정하려면 두 번째 고정 텍스트 pass와 두 번째 router 호출이 필요하다. 그러면 손실 정의가 바뀌어 "block 학습" 하나만 바꾼 비교가 아니게 된다.
  - 특히 F2를 고정하면 교사 plan이 이 forward가 쓴 plan이 아니게 된다.
- 감독이 고정을 요구하면, 그 변경을 별도 arm으로 설계해 제출한다.

## 5. 범위
- 이 문서는 목록과 처리안이다. D-b 구현, 텍스트 prefix 생성, 학습은 하지 않았다.
- 순서는 D-a(FZ / VB2) 검토 → 텍스트 prefix → D-b 구현과 테스트 → smoke → VTB2 3 cell이다.
