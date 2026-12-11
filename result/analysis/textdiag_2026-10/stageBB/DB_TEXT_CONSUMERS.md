# D-b (텍스트 block 10–11 학습) 준비 조사 — 제출본 v3.1 (2026-11-25)

- **v3.1에서 바뀐 것** (감독 11:0x 작성 중 builder 감사)
  - §8 E1: E-T2 상태 정책. 비소비 통계 세 개를 허용 변경 목록으로 두고, 정상 학습 동작과 분리했다.
  - §8 E-T 표: mutant 행 정정.
  - §12.2: T0 순서, P0(c) `get_text_features` gate(G1), sentinel finite 규칙(G2).
- **이전 판 보존**
  - v3: `DB_TEXT_CONSUMERS_v3_1832944b.md`. 감독이 검토한 v3를 이 파일에서 수정해 v3.1을 만들었고, 원래 bytes는 수정 4개를 거꾸로 적용해 다시 만들었다(sha 일치 확인).
  - v2: `DB_TEXT_CONSUMERS_v2_8f0642ab.md`
  - v1: `DB_TEXT_CONSUMERS_v1_f42eced9.md`. v1은 Flickr 중심이었고, 시각 suffix를 적용하기 전의 줄 번호를 썼다.
- **v3에서 바뀐 것** (감독 `audit_BB_Db_design_builderprep_20261125.txt` 반영)
  - §0 4–5: 음성 대조 정의와 L = 16 계약
  - §2.3: builder 구현과 mask 전달 방식을 하나로 정함
  - §5.1: batch 키에 mask 포함
  - §8: E-T2 계약 E1–E4
  - §9: endpoint 구분 E5
  - §12 신설: builder, 합성 검사, 64행 표본 실행안
- **근거**
  - 감독 감사 `audit_BB_Da_results_Db_readonly_20261125.txt` §3, `audit_BB_Db_design_builderprep_20261125.txt` §3–§4
  - 계획 `plan_backbone_adaptation_20261125.md` v2.1 §2.2, §3, §6, §7
- **범위:** 읽기 전용 조사와 설계다. 소스 변경, prefix 생성, smoke, VTB2 학습은 하지 않았다.
- **유일한 계산:** caption 문자열을 tokenizer로만 잘라 길이를 셌다(§2.2). model forward와 GPU는 쓰지 않았다.
- **조사 방법**
  - 세 갈래를 읽기 전용으로 조사했다: model / loss 소비처, text prefix 정렬, 저장·복원과 scorer 경로.
  - 결론에 쓰인 핵심 줄은 내가 원본에서 다시 확인했다(아래 "직접 확인" 표시).
- **표기**
  - 줄 번호는 현재 공유 트리 `/home/yschoi/gdna_textdiag` 기준이다.
  - m = `model_siglip2.py`, l = `loss_siglip2.py`, t = `train_siglip2.py`, sr = `models/semantic_router.py`, HF = 설치된 transformers 5.8.0.
- **v1 대비 줄 번호:** model은 v1 + 93, loss는 그대로, train은 + 13–15.

## 0. 요약

1. **입력 뿌리**
   - 활성 텍스트 입력 뿌리는 하나다: `feats["text_part_raw"]`(m 4784) → `raw = feats["text_part_raw"]`(m 4949).
   - 같은 변수가 cibhash dynamic τ의 `text_global_feat`(m 5338)로도 나간다. 직접 확인.
2. **gradient가 텍스트 쪽으로 가는 활성 손실은 셋이다.** 세 데이터셋 모두 활성이고 λ만 다르다.
   - Wasserstein: cost와, detach되지 않은 plan P 둘 다로 간다(sr 590). 직접 확인.
   - text_hash_ntxent
   - xmodal_commit의 텍스트 절반
3. **T1 누수**
   - cibhash dynamic τ는 raw `text_global_feat`를 detach 없이 읽는다(l 3766–3772, l 1774–1780). 직접 확인.
   - 가장 큰 손실항이다(λ 1.5 / 1.5 / 1.0).
   - VTB2에서는 반드시 cache 값으로 두고 `.detach()`를 더한다.
4. **causal mask는 명시해야 한다**
   - 시각 suffix처럼 `layer(h, None)`로 부르면 텍스트 block이 **양방향**으로 동작한다.
   - 이유: `CLIPAttention.is_causal = False`(HF clip 293)이고, sdpa는 mask와 `is_causal` 인자가 없으면 이 값을 쓴다(HF sdpa_attention 65). 직접 확인.
   - `layer_signature`도 `is_causal` False를 기록하므로 이 차이를 잡지 못한다.
   - **정상 경로 (v3):** HF text model과 똑같이 호출한다.
     - `attention_mask = create_causal_mask(text_config, h, mask2d, past_key_values=None)`
     - 그리고 `is_causal=True`
   - **양방향 음성 대조 (v3):** `attention_mask=None` **그리고** `is_causal=False`로만 정의한다. 아래 둘은 음성 대조가 아니다.
     - "mask만 None": `is_causal=True`가 남아 있으면 SDPA가 causal을 복원한다(eager에서는 양방향).
     - "padding mask만 제거": 연속 prefix에서는 EOS 행이 padding key를 보지 않으므로 pooled 값이 바뀌지 않는다.
     - 두 경우 모두 합성 검사로 확인했다(§12).
5. **prefix 길이**
   - 세 데이터셋 caption의 EOS 위치 최댓값은 9 / 10 / 10이고, 잘린 caption은 0이다(§2.2, 설계 추정치). builder가 snapshot tokenizer로 다시 잰다.
   - causal이므로 EOS 뒤 토큰은 pooled 출력에 영향이 없다.
   - **L = 16 계약 (v3)**
     - tokenizer 계약은 max_length 64 그대로다.
     - 저장하는 것은 **64-token 원래 경로에서 얻은 `hidden_states[10]`의 앞 16 위치**다. L = 16은 저장 길이만 바꾼 것이다.
     - full-64 기준과 잘린 16 경로를 P0b로 비교한다.
     - 모든 행의 `eos < 16`, EOS / argmax / mask 일치, 유한성은 최종화 전에 통과해야 한다.
   - 크기는 1.68 GB로, 계획의 L = 64 기준 6.7 GB보다 작다.
6. **배포 code는 텍스트를 읽지 않는다**
   - scorer는 모두 eval에서 `cached_text_part_raw=None`으로 forward한다. 배포 routing은 `free_router`(이미지 key로 만든 student anchor)다.
   - 그래서 텍스트 suffix는 학습을 거쳐서만 code에 영향을 준다.
   - BB scorer 다섯 개로는 텍스트 suffix가 쓰였는지 확인할 수 없다. 별도 검사가 필요하다(§6).
7. **load hook과 scorer**
   - 지금 load hook은 `clip_vision_suffix.`만 검사한다(m 2152–2162). 직접 확인.
   - mideval, near, collision, slot_redundancy는 빠진 텍스트 suffix 키를 조용히 받아들인다.
   - 따라서 hook을 `clip_text_suffix.`까지 넓히는 것이 필수다.
8. **F1 / F2와 F3**
   - F1 / F2는 기존 결정대로 stop-gradient 모델 출력 target을 유지한다. detach는 gradient만 끊는다. 값은 텍스트 block과 함께 시간에 따라 움직인다.
   - F3 codebook EMA는 epoch 0에서만 쓰기가 일어난다(`codebook_freeze_after_epoch=1`). 그 동안에는 live plan을 따라간다.
9. **VB2 재사용 근거:** 동등성 검증 계획 E-T1 / E-T2를 §8에 제시한다. 통과하지 못하면 VTB2 − VB2를 "text unfreeze 효과"라고 부르지 않고 대조 설계를 제출한다(자동 승인 아님).

## 1. 세 데이터셋의 실제 설정 차이 (VB2 / FZ run의 args.txt)

| 항목 | COCO | NUS | Flickr | D-b에서의 의미 |
|---|---|---|---|---|
| caption 파일 | `captions_axes_v6r3a.jsonl` | `captions_axes_v6r1.jsonl` | `captions_axes_v6r1.jsonl` | text prefix 입력 문자열 |
| slot 2 축 | `C_other_object` | `C_condition` | `C_condition` | SLOT_MAP에서 읽는다(하드코딩 금지) |
| per-slot whitening npz | v6c1f perSlot | v6f perSlot | v6f perSlot | live 특징에 고정 통계로 적용 |
| λ text_hash_ntxent | .10 | .05 | .05 | 텍스트로 gradient(경로 2) |
| λ xmodal_commit (텍스트 절반은 ×.5) | .10 | .05 | .05 | 텍스트로 gradient(경로 3) |
| λ text_code_kl | .10 | .05 | .05 | target만(F1). 텍스트로 gradient 없음 |
| λ cibhash_ntxent | 1.5 | 1.5 | 1.0 | dynamic τ(T1)가 곱해지는 항 |
| λ codon_joint | .03 | .05 | .02 | 텍스트와 무관 |
| top-p min / max | .6 / .95 | .4 / .8 | .6 / .95 | caption-routing plan의 mask(Wasserstein 경로) |
| Sinkhorn ε init / horizon | 1.0 / 45 | .5 / 10 | 1.0 / 10 | plan의 날카로움(Wasserstein 경로) |
| `bidirectional_token_prune_text_ratio` | 1.0 | .5 | .5 | 무관. flag가 꺼져 있어 읽히지 않는다(m 4833 안에서만 읽힘) |

- **세 데이터셋 공통 설정**
  - routing / 텍스트: λ Wasserstein .15, plan_distill 1.0, anchor_distill 1.0, `train_routing_mode text`, `free_router anchors`, `routing_plan_detach_pool True`, `text_embed_transform partial_whiten`(per-slot, γ .25), `axis_center none`, `per_slot_text_adapter`, `ema_writer caption`
  - cibhash dynamic τ: on, α .3, `skip_global`, space `raw`
  - codebook: `codebook_freeze_after_epoch 1`, `codebook_revive True`
  - 꺼진 것: `mm_ema False`, `use_text_token_attention False`, `bidirectional_token_prune False`, `route_global_text False`
  - `text_slot_permutation` 비어 있음
- **cache 사실:** has_text는 세 데이터셋 모두 전부 True다(10,000 / 10,500 / 5,000). 그래서 has-text mask는 실제로 아무것도 거르지 않는다. text token 파일은 없다.

## 2. text prefix 정렬 계약

### 2.1 원래 `text_part`가 만들어진 방식 (`stageV6/build_v6_cache.py`, sha c1d29d53, donor meta와 일치)
- **문자열**
  - `texts = [str(cap.get(i, {}).get(k, "") or "") for i in ids for k in fields]` (95). 행 우선, strip 없음.
  - caption은 `image_id`로 찾는다(`codebook_texts`, 89–92).
  - fields는 SLOT_MAP의 slot 1–4다.
- **tokenizer:** `padding="max_length", truncation=True, max_length=64`, attention mask 포함(55–56). `AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")`.
- **출력**
  - `get_text_features`의 pooled 값이다(61). `final_layer_norm` → EOS pooling → `text_projection`까지이고, L2 정규화는 없다.
  - fp32로 계산해 fp16으로 저장했다. slot 0은 0으로 채웠다(97).
- **pooling:** config `eos_token_id = 2`라서 legacy 분기다. `input_ids.argmax(-1)`, 즉 첫 `<|endoftext|>`(49407) 위치(HF clip 568–578). 직접 확인.
- **mask:** text model은 `create_causal_mask`를 만들고 `is_causal=True`로 encoder에 넘긴다(HF clip 550–562). 직접 확인.
- **`hidden_states[10]`:** layer 10의 입력이다(HF output capturing). position embedding은 이미 포함돼 있다.
- **pfx10 cache의 text 파일 출처**
  - COCO와 NUS: donor 파일의 hard link다.
  - Flickr: `text_part`, `has_text`, `image_ids`, `source_rows`는 donor `[:5000]` 복사본이다. caption 파일과 whitening은 hard link다.

### 2.2 측정: caption 토큰 길이 (tokenizer만, 10:18, 12 s)
- **파일:** `stageBB/db_survey_20261125/text_token_lengths.py`, 결과 `text_token_lengths_v2.json` (4e1e4014).
- v1 결과 파일은 has_text 파일 이름을 잘못 찾아 has_text 비교가 None이었다. 그 파일은 보존했다.

| | COCO (10,000행) | NUS (10,500행) | Flickr (5,000행) |
|---|---|---|---|
| EOS 위치 최댓값 (slot 1 / 2 / 3 / 4) | 8 / 6 / 6 / 9 | 9 / 8 / 7 / 10 | 10 / 7 / 8 / 9 |
| EOS 위치 중앙값 | 5 / 2 / 2 / 5 | 4 / 4 / 2 / 5 | 4 / 4 / 2 / 4 |
| 64에서 잘린 caption | 0 | 0 | 0 |
| BOS 첫 위치, EOS 위치 = argmax(ids) = 첫 EOS, mask 연속 | 모두 참 | 모두 참 | 모두 참 |
| has_text 규칙(build_v6_cache 98) = 저장값 | 참 (10,000) | 참 (10,500) | 참 (5,000) |

### 2.3 저장안과 builder 검사
- **저장:** 새 cache 폴더 `<pfx10 이름>t`를 만든다. pfx10 파일은 모두 hard link로 두고 아래 파일과 새 meta를 더한다. 기존 pfx10 폴더는 바꾸지 않는다.

  | 파일 | 모양 | 내용 |
  |---|---|---|
  | `text_prefix_l10.f16.npy` | [N, 4, 16, 512] | slot 1–4의 `hidden_states[10]` |
  | `text_prefix_mask.bool.npy` | [N, 4, 16] | attention mask |
  | `text_prefix_eos.i16.npy` | [N, 4] | EOS 위치 |
  | `text_prefix_ids.i32.npy` | [N, 4, 16] | 검사용 token id |

  - L = 16은 builder가 모든 행에서 `eos < L`을 확인할 때만 쓴다. 아니면 실패한다.
  - 크기: COCO 0.66 GB, NUS 0.69 GB, Flickr 0.33 GB. 합계 1.68 GB.
- **시각 builder에서 그대로 가져오는 검사** (`build_prefix_cache.py`)
  - 행 whitelist와 `source_rows`
  - snapshot revision, weight, config, tokenizer 5개 파일의 hash
  - transformers 버전 일치
  - P0 / P1 / P2 / P3
  - `.partial`에서 통과할 때만 이름을 바꾸는 원자적 완료
  - `donor_meta_sha256`, builder sha, `positive_controls_pass`
- **텍스트 전용 검사**
  - SLOT_MAP slot 1–4 = meta `text_part_slot_map`
  - caption 파일 sha = meta `captions_sha256`. 행마다 네 문자열의 sha를 저장한다.
  - pfx10 `image_ids` = donor `ids[:n]`
  - has_text 재계산이 저장값과 같다.
  - `ids[:,0] == 49406`, `ids[eos] == 49407`, `eos == argmax(ids) == mask.sum − 1`, mask가 연속이다. 잘린 행 수를 센다.
  - **P0-text:** fp32에서 h10 → block 10 / 11(causal + key-padding mask, `is_causal=True`) → `final_layer_norm` → EOS gather → `text_projection`이 `get_text_features`와 같다(max |Δ| < 1e-4).
  - **P1-text:** fp16 prefix에서 다시 계산한 값과 저장된 `text_part[:,1:5]`의 최소 cos ≥ .999다. 모든 행과 slot에 적용하고, 반올림하지 않은 값으로 판정한다. max |Δ|도 기록한다.
  - slot 0은 0으로 남기고 cos 계산에서 뺀다.
  - **음성 대조(반드시 실패해야 함)**
    - mask 없이(양방향)
    - EOS를 15로 고정
    - slot 순서 뒤집기
    - 행 하나 밀기
  - tokenizer는 snapshot 폴더에서 offline으로 읽는다. `/data`는 읽지 않는다.

## 3. 소비처 표: live / frozen과 gradient 경계

활성 여부는 세 데이터셋 args 기준이다. 모두 학습 중 caption forward(view 1)다. nr = 이 args에서는 도달하지 않음.

### 3.1 live로 바꾸는 입력 (VTB2)

| 위치 | 무엇 | 지금 | VTB2 |
|---|---|---|---|
| m 4949 `raw = feats["text_part_raw"]` | 유일한 활성 입력 자리 | cache leaf, gradient 없음 | live 특징(slot 1–4)을 **새 변수로 이 자리에만** 넣는다. slot 0은 정확히 0 |
| m 4976–4977 → m 3553–3555 per-slot whitening | `(x − μ) @ W` (μ / W는 frozen 특징으로 맞춘 buffer) | 활성 | 고정 μ / W를 live에 적용한다. 재적합하지 않는다(§9 한계) |
| m 5037–5046 slot text adapter → `text_part_tokens`, `local_text_tokens` | caption anchor와 text code의 입력 | 활성 | live |
| m 5183–5187, 5225, 5424, 5656 → sr 162–168, 342–350, 476–508, 590 | caption anchor → router cost와 UOT plan → `ot_cost = (P * cost).sum` | 활성. P는 detach 없음 | live (gradient 경로 1) |
| m 6712–6729 → m 4466–4513 text DNA | 텍스트 quantizer(eval 모드라 EMA 쓰기 없음), STE, codon head → `text_continuous_code`, `q_t` | 활성 | live (경로 2, 그리고 F1의 `q_t` 값) |
| m 5304 → l 3414, 3440 | xmodal 텍스트 절반 `mse(t_v, q_v.detach())` | 활성 | live (경로 3) |

### 3.2 frozen으로 두는 값 (cache 값 + detach)

| 위치 | 무엇 | 지금 | VTB2 |
|---|---|---|---|
| **T1** m 5338 `text_global_feat = feats["text_part_raw"]` → l 3766–3772 → l 1774–1780 | cibhash dynamic τ: `tau_ij = T·(1 + α·cos_tt)`, raw 공간, view 1 값을 두 view에 같이 쓴다 | **활성, detach 없음** | `feats["text_part_raw"]`는 cache로 남긴다. 여기에 `.detach()`를 더한다. live 변수는 이 자리에 오지 않는다 |
| T1의 다른 독자: l 3679 ntxent τ, l 2053–2058 bit-mode cibhash τ, l 4034 / 4060 | 온도·target | nr (λ_ntxent 0, l 3665 조건) | 위 detach로 함께 막힌다 |
| T2 m 5333–5336 `text_part_centered` | τ 공간 | 계산만 하고 소비 없음 | cache |
| T3 m 5002 `text_part_transformed` | τ 공간과 share target | 계산만 하고 소비 없음(`text_code_kl_share 0`) | `whiten(cache).detach()` |
| m 4760 `has_real_text`, l 3570 / 3607 / 3631 `has_text_mask` | gate, label | 활성(전부 True) | cache `has_text`. `cached_text_part_raw`는 학습 batch에 계속 넣는다(gate가 None 여부를 본다) |
| m 5315 anchor_pred target, m 5169–5170 memory 자기 제외, m 5327–5329 u2, m 5393–5394, m 5455 clip_dense anchor(입력이지만 nr), m 5995–6003 ground distill | target, label, 통계 | nr | cache. 도달하는 flag 조합은 validator가 거부한다(§5.3) |
| m 5268–5282 `text_prototype_ema`, l 3077 loss 쪽 EMA anchor | 통계 | 갱신만, 독자 없음 | 그대로 |
| validation fallback m 6670–6689 | `text_adapter(cache)` (**whitening 없이**) | val 손실 기록만 | 그대로. VTB2의 validation 텍스트 손실은 frozen cache 텍스트를 계속 잰다(§9 한계) |

### 3.3 모델 출력에서 온 target (F1 / F2)과 간접 통계 (F3)
- **기존 결정 유지:** stop-gradient 모델 출력 target으로 둔다.
  - **F1**
    - text_code_kl `p_t`: l 1404 / 1434 `p_t.detach()`, confidence는 no_grad, 문턱 .2
    - xmodal 시각 절반 target `q_t`: l 3433 `.detach()`
  - **F2**
    - plan_distill 교사: l 3567 `_pt.detach()`, postmask, `local_routing_matrix`
    - anchor_distill 교사: m 5621 `route_centroids.detach()`, l 3629
- **detach의 의미:** 텍스트 block으로 gradient가 가지 않는다는 뜻이다. 값은 텍스트 block과 함께 시간에 따라 움직인다. "고정 teacher"라고 부르지 않는다.
- **F3 이미지 codebook EMA**
  - `ema_writer=caption`(m 6474 → m 1301–1333, `_ema_z` detach)이라 caption plan으로 pooling한 token이 codebook을 갱신한다.
  - 쓰기는 epoch 0에서만 일어난다(`codebook_freeze_after_epoch=1`). view 1과 view 2 모두 쓴다.
  - 그 동안 live anchor → plan → pooling 값을 따라간다. 피할 수 없는 간접 변화이고, 보고한다.

## 4. gradient 경로

- **지금:** `cached_tp`는 `torch.from_numpy` leaf라 requires_grad가 없다. whitening은 buffer만 쓴다. 그래서 텍스트 쪽 gradient는 slot text adapter 1–4에서 멈춘다.
- **VTB2에서 텍스트 block까지 오는 경로**
  - 공통 꼬리: `W_mᵀ`(whitening) → live slot 1–4 → frozen `text_projection` → EOS 행 → frozen `final_layer_norm` → `clip_text_suffix` block 11 → block 10.
  1. Wasserstein: l 4094 ← l 3085 ← m 6894 `ot_cost` ← sr 590. cost(`1 − cos(v, t)`)와 plan P(unrolled log-Sinkhorn, top-p 재정규화) 둘 다로 온다.
  2. text_hash_ntxent: l 4104 ← l 3341 / 3344 CE ← `text_continuous_code` ← codon head ← STE ← 텍스트 quantizer ← `text_part_tokens`.
  3. xmodal 텍스트 절반: l 4106 ← l 3440 ← m 5304 ← adapter.
- **0이어야 하는 경로**
  - T1 τ: VTB2 테스트에서 확인한다.
  - F1 / F2: detach.
  - F3: EMA, detach.
  - view 2의 텍스트 출력: 어떤 손실도 읽지 않는다.
- **slot 0은 어떤 손실에서도 gradient를 받지 않는다**
  - text_hash_ntxent는 slot 0을 뺀다(l 3192).
  - xmodal과 text_code_kl은 index 1부터 쓴다.
  - routing은 local slot만 쓴다.

## 5. forward 구조, 저장·복원, 기본값 off

### 5.1 forward
- **모듈**
  - top-level `self.clip_text_suffix`: snapshot `text_config`(hidden 512, 8 head, eps 1e-5, quick_gelu, dropout 0)로 만든 `CLIPEncoderLayer` 두 개.
  - weight는 snapshot `text_model.encoder.layers.{10,11}.*`에서 block별 strict로 읽는다(32 tensor, 6,304,768개).
  - 시각 suffix와 같은 방식이다(m 3448–3498): 생성 중 RNG 보존, attention 구현 복사, signature 대조, backbone block과의 weight 대조.
- **`final_layer_norm`과 `text_projection`**
  - backbone의 frozen 모듈을 그대로 호출한다. `clip_text_suffix` 밑에 alias로 등록하지 않는다.
  - 이유: 두 slimmer가 backbone과 저장 공간을 공유하는 tensor를 지운다. 그러면 `backbone.`이 없는 빠진 키가 생긴다.
  - 생성 때 snapshot과 같은지 확인한다.
- **계산**
  1. h10 [B·4, 16, 512]를 fp32로 바꾼다.
  2. mask = `tril & key_padding`.
  3. block 10과 block 11에 mask와 `is_causal=True`를 넘긴다.
  4. `final_layer_norm`
  5. EOS 행을 gather한다.
  6. `text_projection` → [B, 4, 512]. slot 0 자리에 0을 붙여 [B, 5, 512]로 만든다.
- **입력 경로와 계산 시점**
  - 새 batch 키는 셋이다(v3에서 mask 추가): `cached_text_prefix_l10`, `cached_text_prefix_mask`, `cached_text_prefix_eos`.
  - mask 전달 방식은 하나로 정한다. **저장 mask를 그대로 넘기고, loader와 모델은 `mask == (arange(16) <= eos)`가 비트 동일하지 않으면 거부한다.** 그래서 연속 mask가 아닌 입력은 들어오지 못한다.
  - loader는 meta `text_input == "clip_text_prefix_l10"`이고 `text_positive_controls_pass`가 참일 때만 이 키들을 넣는다.
  - `compute_text_path`(학습 + caption)일 때만 요구하고 계산한다. eval scorer는 이 키를 넘기지 않는다. 시각처럼 무조건 요구하면 모든 scorer가 깨진다.
- **view 2:** view 1의 live 특징을 detach해서 넘긴다. dropout이 0이라 값이 같다. 두 번째 graph만 줄인다. view 2의 텍스트 출력은 어떤 손실도 읽지 않는다.
- **시점과 로그:** 한 번 "`[clip-text-suffix] active`" 줄을 찍는다. 시각의 `[clip-suffix]` 줄과 접두어를 다르게 한다(`check_bb`가 시각 group 줄을 정확히 1개로 센다).

### 5.2 optimizer와 저장
- **optimizer**
  - 별도 group `clip_text_suffix`, lr 1e-5(시각과 같고, eta_min 1e-5라 평평), weight decay .06.
  - 시각 group 뒤에 붙인다. 기본값 off에서 group 순서는 그대로다.
  - 선언한 이름 목록과 대조한다. 실효 lr을 epoch마다 기록한다.
- **저장:** `_slim_state_dict`(t 1533–1542)와 `compact_save`는 backbone과 저장 공간을 공유하지 않는 tensor를 남긴다. 그래서 별도 저장 공간인 suffix는 남는다. 테스트로 확인한다.
- **load hook (m 2152–2162):** `clip_text_suffix.` 접두어를 더하고, 빠진 키와 예기치 않은 키 모두 오류를 낸다. 시각 메시지 문자열은 바꾸지 않는다(`real_path_checks.py:278`이 그 문자열을 대조한다).
- **이름 규칙:** 모듈 이름에 `backbone.`이 들어가면 안 되고, `text_encoder.` 밑에 두면 안 된다. scorer들이 이런 빠진 키를 허용하기 때문이다.

### 5.3 validator (거부할 조합)
- **거부할 조합:** 텍스트 suffix를 켠 상태에서 아래 flag를 쓰는 것. 이 경로들은 `feats["text_part_raw"]`를 입력으로 읽으므로, 새 live 변수를 쓰지 않고 조용히 cache를 쓰게 된다.
  - `text_transform_routing_only`(m 5064)
  - `routing_cls_verified_consensus_mask`(m 4951)
  - `bidirectional_token_prune`
  - `use_text_token_attention`
  - `routing_space clip_dense`(m 5455)
  - `route_global_text`
  - `anchor_source ≠ codebook_mean`
  - `disable_text_supervision`
  - 비어 있지 않은 `text_slot_permutation`
  - `use_codebook_text_prompts`
  - 시각 suffix 없이 텍스트 suffix만 켜기
- **prefix 대조:** prefix cache가 아니거나 cache meta의 slot map이나 caption sha가 run의 caption 파일과 다르면 거부한다.

### 5.4 기본값 off 동일성 (G1V15)
- **(a) CPD 경로:** CPD Flickr smoke 명령에서 tag만 바꿔 새 소스로 돌리고, 저장된 CPD smoke와 비교한다.
- **(b) FZ 경로:** FZ smoke 명령에서 tag만 바꿔 저장된 FZ smoke와 비교한다. 시각 suffix 32 tensor도 포함한다.
- **비교 항목**
  - `log.csv`의 모든 칸
  - config의 새 키는 기본값과 타입뿐이어야 한다.
  - `model_state_dict`의 모든 tensor. `clip_text_suffix.*`는 없어야 한다.
  - `criterion_state_dict`(G1V14는 비교하지 않았다)
  - sidecar의 epoch과 ε
  - 로그에 텍스트 suffix 줄이 없을 것
  - optimizer group 순서
  - 같은 GPU index
- **CPU 테스트**
  - flag off일 때 state dict와 forward 결과 tree가 같다. view 1 / view 2와 caption 유무를 모두 본다.
  - 손실 dict가 같다.
  - adapter, router, codebook의 gradient가 같다.

## 6. scorer와 배포 경로

- **배포 forward에는 텍스트 입력이 없다**
  - eval에서 `compute_text_path = self.training and has_real_text`가 거짓이다(m 4777–4785). 직접 확인.
  - `route_with_text`가 거짓이라 `routing_mode = "free_router"`(m 5647–5651)다. 직접 확인.
  - scorer는 모두 `cached_text_part_raw=None`이다.
- **scorer별 텍스트 출처와 load 규칙**

  | scorer | 텍스트 출처 | 빠진 `clip_text_suffix.*` 키 (지금) |
  |---|---|---|
  | mideval (`offline_mideval.py:35–41`) | 없음 | 조용히 받아들임 (free_router 키만 검사). 직접 확인 |
  | near (`a3_v2.py:209`) | caption 단어, `--reference_text_cache`의 frozen `text_part` | 조용히 받아들임 (검사 없음). 직접 확인 |
  | collision (`collision_decomp.py:48`) | 없음 | 조용히 받아들임. 직접 확인 |
  | slot_redundancy | 없음 | 조용히 받아들임 |
  | decoding (`codon_word_decoding.py:73–74`) | caption 단어(jsonl) | 거부 (`backbone.`이 아닌 빠진 키) |
  | usage (`u2_usage.py:26–28`) | 없음 | 거부 |
  | SR 추출 (`sr_codes.py:122–124`) | 없음 | 거부 |
  | SR 채점 | COCO caption JSON, lexicon | 모델 없음 |
  | real_path_checks | 없음 | 거부. 단, `text_encoder.` 밑이면 slim restore에서 통과하므로 이름 규칙(§5.2)이 필요하다 |

  - 조용히 받아들이는 scorer 네 개는 hook 확장(§5.2)으로 막는다.
- **near의 reference text cache:** frozen `text_part`를 가리켜야 한다. 새 `…t` 폴더의 `text_part`는 hard link라 inode가 같다. 실행 전에 확인한다.
- **wrapper의 배포 판정:** `postbio_score.py:32`, `codon_distance_sharing.py:24`, `global_stratified.py:29`는 `not training and cached_text_part_raw is None`으로 배포 forward를 판정한다. scorer는 새 키를 넘기지 않으므로 영향이 없다. 직접 확인.
- **텍스트 suffix 사용을 확인하는 방법:** scorer log의 "active" 줄로는 확인할 수 없다(배포 forward가 텍스트를 쓰지 않는다). 대신 `check_bb` 확장으로 확인한다.
  - 학습 log: `[clip-text-suffix] active` 줄, group 줄(32 tensor, lr 1e-5), epoch마다 실효 lr
  - checkpoint: `clip_text_suffix.*` 32개, pretrained 모양. VTB2는 pretrained와 달라야 한다.
  - scorer가 이 checkpoint를 hook 아래에서 load했다는 것
- **쓸 수 없는 도구**
  - `router_probe`: 10월 snapshot을 import한다. suffix 코드가 없다.
  - MAIN `regen_viz_routing` 단독 실행: MAIN model을 import한다.
  - 둘 다 VB2 / VTB2를 바르게 만들지 못한다. COCO grounding 추가 보고를 하려면 새 경로가 필요하다(D-a의 미완료 항목과 같은 문제).

## 7. VTB2 판정과 보고 (계획 §6 그대로)

- **판정:** VTB2 vs FZ는 시각과 텍스트를 함께 적응한 효과다. seed 확장 후보 조건은 같다. 3개 중 2개 이상 데이터셋에서 다음을 모두 만족해야 한다.
  - precision 상승 3/4축
  - E1 비하락 3/4축
  - 평균 decoding AP ≥ FZ − .01
  - label 미공유 충돌 ≤ FZ
  - mAP@R ≥ FZ − .008
- **VTB2 − VB2:** 추가 텍스트 경로의 비교로 따로 보고하고, 판정에는 쓰지 않는다. 이름은 §8 결과에 따른다.
- **같이 보고할 것:** 같은 요소 공유(E1, precision)와 무관한 공유(U1, label 미공유 충돌)를 나눠 보고한다. 모집단은 지표별로 적는다(D-a 정정 R3).
- **추가 보고 (비교와 섞지 않음)**
  - 텍스트 suffix 파라미터 수(6,304,768)
  - 시간
  - live와 frozen 특징의 차이: 학습 중 epoch마다 slot별 cos 분포와 평균 이동. whitening 통계와 얼마나 어긋나는지 보는 진단이다.
  - patch 변화와 grounding은 D-a와 같이 별도 승인 대상이다.

## 8. 동등성 검증 계획: VB2 재사용의 근거

- **질문:** "VB2 = VTB2에서 텍스트만 고정한 것"이라고 볼 수 있는가.
- **필요한 조건:** 텍스트를 frozen 텍스트 suffix로 다시 계산한 경로가 기존 cache 경로와 같아야 한다.
- **eval forward는 쓸 수 없다:** 텍스트를 읽지 않으므로 항상 통과한다. 그래서 **학습 모드 caption forward**로 비교한다.

| 단계 | 대상 | 비교 | 사전 gate |
|---|---|---|---|
| E-T1 (prefix 생성 때, 모든 행) | pretrained 텍스트 block으로 다시 계산한 값 vs 저장된 `text_part[:,1:5]` | 행·slot별 cos, max abs | 최소 cos ≥ .999 (§2.3 P1-text) |
| E-T2 (같은 가중치, CPU) | VB2 최종 checkpoint 3개(COCO e044, NUS e009, Flickr e009)에 대해 A = cache 텍스트 vs B = text prefix + frozen 텍스트 suffix | 아래 목록 | ① 텍스트 특징 최소 cos ≥ .999 ② caption-routed codeword 일치 ≥ .95(slot별·전체, 시각 동등성과 같은 기준) ③ 활성 손실항별 상대 차이 ≤ .01 ④ 텍스트가 아닌 학습 파라미터 group(시각 suffix, adapter, router / free_router, codon head)의 gradient cos ≥ .99 |
| E-T3 (음성 대조) | 같은 쌍의 eval 배포 forward | 최종 code | 비트 동일. 텍스트를 읽지 않는다는 확인이며 동등성 근거로 세지 않는다 |
| mutant (v3.1 정정) | B에서 양방향 대조(`attention_mask=None` **그리고** `is_causal=False`), EOS 한 칸 어긋남 | ① 텍스트 특징 cos가 실패해야 한다. ②(codeword 일치)는 결과를 보고만 하고, 바뀐다고 가정하지 않는다(특징이 바뀌어도 quantize된 codeword는 그대로일 수 있다) | harness가 실패할 수 있음을 보이는 검사. v3의 "mask 없음이면 ①② 실패"는 철회한다 |

- **E-T2 설정 (v3 계약, 감독 E1–E3)**
  - **E1. 같은 상태에서 입력 경로만 바꾼다** (v3.1: 감독 11:0x 감사에 따라 상태 정책을 고쳤다)
    - A와 B는 같은 checkpoint에서 만든 model과 criterion의 깨끗한 복사본으로 시작한다. **batch마다 새 복사본**을 쓴다.
    - 시작 상태가 같아야 하는 것: buffer, epoch과 ε(sidecar resolver), RNG(batch마다 같은 seed로 torch / numpy / random 재설정).
    - 한쪽 forward가 다른 쪽 상태를 바꾸지 못한다. 복사본이 따로이므로 구조상 그렇다.
    - quantizer는 `frozen_for_diag`로 codebook EMA 쓰기와 revive를 끈다.
    - **"quantizer EMA만 끄면 모든 buffer가 그대로"라는 v3 문장은 틀렸다.** 학습 모드 caption forward는 소비하지 않는 통계도 갱신한다.
      - model: `text_prototype_ema`, `_text_prototype_initialized`(m 5268–5282). `eval_routing_mode codebook_mean`이라 읽히지 않는다.
      - criterion: `ema_text_anchor`. `_loss_anchor`(l 2332)가 `_update_ema_text_anchor`(l 689–725)를 부르고, λ_anchor 0이라 값이 소비되지 않는다.
    - **E-T2 진단의 상태 정책:** 위 세 buffer만 "허용 변경 목록"에 이름으로 올린다.
      - 이 셋은 바뀌어도 되고 A와 B에서 달라도 된다(입력 텍스트가 다르므로).
      - 그 밖의 model과 criterion의 모든 파라미터와 buffer(codebook, EMA count, revive 상태 포함)는 forward 앞뒤 hash가 같아야 한다. 다르면 그 batch는 실패다.
      - 목록은 실행 전에 manifest에 고정하고 결과를 보고 늘리지 않는다.
      - 실제 학습의 EMA와 view 2 동작은 이 진단 때문에 바꾸지 않는다.
    - `wdiag.py`는 두 view 사이의 EMA 갱신을 유지하는 도구다. 그래서 그대로 복사하지 않고, 손실별 gradient 계산 부분만 가져온다.
  - **정상 학습(VTB2)의 상태 동작은 E-T2와 별개다.** view 2 forward, epoch 0 caption EMA 쓰기, prototype EMA 갱신은 기존 학습과 똑같이 유지한다(E4).
  - **E2. 행**
    - batch당 64행 × 8 batch = **512행**. opt_train 행에서 고정 seed 20261125로 무작위 순열을 만들고 앞 512행을 쓴다.
    - view 1 / view 2는 그 행의 cache aug0 / aug1 보기로, 같은 행끼리 짝짓는다.
    - 행 목록과 seed는 manifest에 고정한다.
    - 실제 가중치와 행 접근은 따로 확인받은 실행에서만 한다.
  - **E3. 사전 고정 규칙**
    - 손실 상대 차이 = |A − B| / max(|A|, 1e-6).
      - |A| < 1e-6이면 절대 차이 ≤ 1e-6으로 판정하고 그렇게 표시한다.
      - 판정 대상은 활성 손실 각각이다: Wasserstein, text_hash_ntxent, xmodal, text_code_kl, cibhash, plan_distill, anchor_distill, vq, quant, dna, bu, codon_joint.
    - gradient group은 파라미터 이름 목록으로 고정한다.
      - group: 시각 suffix 32 tensor, visual adapter, text adapter 1–4, free_router, codon head, routing key / value 쪽 학습 파라미터.
      - 목록은 실행 전에 manifest에 적는다. frozen 텍스트 suffix는 이 비교에 넣지 않는다.
    - group별로 cos, 양쪽 norm, norm 차이를 보고한다.
      - 양쪽 모두 의도된 0이면 cos는 NA이고 이유를 적는다.
      - 한쪽만 0이거나 연결이 끊겼거나, None이거나 비유한값이면 실패다.
      - 빈 group은 실패다(`all([])`로 통과시키지 않는다).
  - **E4.** view 2에 view 1의 live 특징을 detach해서 넘긴다. view 2 forward 자체와 epoch 0 caption EMA 쓰기는 생략하지 않는다.
    - 지금 비활성인 경로를 켜는 flag 조합은 validator로 거부한다(§5.3).
    - T1–T3와 F1 / F2의 gradient 경계는 구현 테스트에서 항목마다 따로 검사한다.
  - `stageWD/wdiag.py`의 학습 모드 caption forward와 손실별 gradient 계산을 본으로 쓴다. 학습 루프와 같은 `criterion` 호출이다.
- **E-T2 비교 출력**
  - `text_global_feat`
  - `text_part_tokens`, `free_teacher_anchors`
  - `local_routing_matrix`(argmax 일치, max |Δ|), `ot_cost`
  - `codebook_indices`, `text_codebook_indices`
  - `text_continuous_code`
  - 손실 dict
  - gradient
- **결과에 따른 해석**
  - **통과:** VTB2 − VB2를 "추가 텍스트 경로 비교(단일 seed, 따로 학습한 run 사이의 차이)"로 보고한다. 같은 가중치의 입력이 fp16 수준에서 같다는 것까지만 말한다. 따로 학습한 run 사이의 궤적 차이는 남는다(D-a의 FZ − CPD 사례). 그래서 "순수한 text unfreeze 효과"라고 부르지 않는다.
  - **실패:** 원인을 보고하고 VTB2 − VB2를 텍스트 경로 비교로도 쓰지 않는다. 대조 설계를 제출한다.
- **대조 설계 (자동 승인 아님)**
  - **VB2T0**는 VB2 + text prefix 경로이고, 텍스트 block은 frozen(requires_grad False)이다.
  - VTB2와 입력 경로가 완전히 같고 학습 여부만 다르다. FZ / VB2와 같은 짝 구조다.
  - 비용은 3 cell이고, 시간은 VB2와 거의 같다.
  - **내 의견:** text unfreeze 효과를 이름 붙여 말하려면 E-T2를 통과하더라도 VB2T0가 가장 깨끗한 대조다. 열지 여부는 감독과 사용자의 결정이다.

## 9. 한계와 위험

- **고정 whitening:** μ / W는 frozen 특징으로 맞춘 통계다. 텍스트 block이 바뀌면 live 특징과 어긋난다. 재적합하면 정의가 바뀌므로 재적합하지 않고, 어긋나는 정도를 진단으로 기록한다.
- **validation 텍스트 손실:** fallback이 whitening 없이 cache를 쓴다. 그래서 VTB2의 validation 텍스트 손실은 학습된 텍스트를 반영하지 않는다. 기존 동작이고 그대로 둔다.
- **endpoint (v3 정정, 감독 E5)**
  - v2의 "checkpoint 선택은 mid-eval mAP@R"은 trainer가 best 파일을 따로 저장하는 동작을 말한 것이다.
  - BB 비교의 endpoint는 사전에 고정한 COCO e044, NUS e009, Flickr e009다. best 파일은 쓰지 않는다.
  - validation 텍스트 손실의 한계는 endpoint를 바꾸지 않는다.
- **배포 code:** 텍스트 suffix 효과는 학습을 거쳐서만 나타난다. 단일 seed에서 작은 차이는 run 사이 흔들림과 가르기 어렵다.
- **F3:** epoch 0의 codebook EMA는 live plan을 따라가므로 초기 codebook이 FZ / VB2와 달라진다.
- **E-T2:** VB2 최종 가중치 기준이다. 학습 초기 가중치에서의 동등성은 따로 보장되지 않는다. 필요하면 VB2 e004 / e009 epoch checkpoint를 더한다.
- **hard link:** `…t` 폴더의 hard link 파일은 쓰기 권한이 있어 한쪽에 쓰면 양쪽이 바뀐다. 쓰지 않는다는 규칙과 pin으로 막는다.
- **donor 텍스트 생성 환경:** 10-22에 만들 때의 transformers 버전은 기록되지 않았다. E-T1이 실제 일치를 직접 잰다.

## 10. 실행 순서 (각 단계는 감독 확인 뒤)

1. **(지금) 이 문서 제출.**
2. **텍스트 prefix builder:** 새 파일, 시각 builder 방식. 합성 테스트와 mutant(§2.3의 음성 대조), 64행 표본 양성 대조를 하고 제출한다.
3. **prefix 본생성:** 세 데이터셋 모든 행에 대해 E-T1을 하고 제출한다.
4. **소스 구현:** 고정 snapshot에서 기본값 off로 만든다.
   - 테스트
     - T1–T3가 cache와 같다.
     - τ 경로로 block에 gradient가 0이다.
     - 입력 경로 셋으로는 gradient가 있다.
     - causal mask
     - hook
     - slim / compact 저장
     - group
     - validator
     - flag off 동일성
   - mutant: T1 live, detach 제거, mask 제거, hook 접두어 제거.
   - 제출한다.
5. **공유 트리 적용:** 트리를 import하는 작업이 없을 때 적용한다. 그 뒤 suite, G1V15(CPD와 FZ), E-T2(CPU), `check_bb` 확장, VTB2 Flickr smoke(시간과 크기 실측)를 하고 제출한다.
6. **VTB2 3 cell:** 기존 scorer 다섯 개와 표를 만든다. 판정은 §7이다.

- **디스크:** text prefix 1.7 GB, VTB2 3 cell 약 2.4 GB(VB2 + 텍스트 suffix 25 MB × checkpoint 수), smoke와 G1V15 약 0.4 GB. 합계 약 4.5 GB. 현재 /home 여유는 159 GB다.
- **GPU:** smoke와 cell 전에 `nvidia-smi`로 확인한다.

## 12. 텍스트 prefix builder (v3; 소스와 CPU 합성 검사만, 실제 forward 없음)

### 12.1 파일
- builder: `stageBB/text_prefix/build_text_prefix.py`
- 테스트: `stageBB/text_prefix/tests/`
  - `test_text_prefix_source_tokens.py`
  - `test_text_prefix_suffix.py`
  - `test_text_prefix_gate_finalize.py`
  - `test_text_prefix_tokenizer_identity.py`
  - `test_text_prefix_main_path.py`
  - fixture `_tp_fixtures.py`
- mutation: `tests/mutants_text_prefix.py`. log는 `tests/mutants_text_prefix.log`.
- sha와 결과는 제출 회신에 적는다.

### 12.2 builder가 하는 일 (요약; 자세한 정의는 docstring)
- **입력:** 시각 prefix cache `<ds>_pfx10`(학습 split 행 0..n−1). 그 text 파일은 donor의 앞 n행이다.
- **출력:** 새 빈 폴더(같은 파일시스템)
  - `text_prefix_l10.f16.npy` [n, 4, 16, 512]
  - `text_prefix_mask.bool.npy` [n, 4, 16]
  - `text_prefix_eos.i16.npy` [n, 4]
  - `text_prefix_ids.i32.npy` [n, 4, 16]
  - 원본 pfx10의 다른 파일은 모두 hard link로 둔다.
  - 새 `meta.json` = pfx10 meta + 텍스트 절 + `text_positive_controls_pass`
- **T0 (모든 행, CLIP weight를 올리기 전)**
  - source 검사
    - 시각 prefix 통과 여부
    - tokenizer 계약 64 / max_length / get_text_features
    - SLOT_MAP이 meta와 같고 slot 0이 placeholder인지
    - caption sha, donor meta sha
    - `image_ids` = donor `[:n]`
    - `text_part` = donor `[:n]`(비트 단위), 0열이 모두 0
    - has_text = donor = build_v6_cache 규칙
  - token 검사
    - BOS가 첫 위치
    - eos 위치의 token이 `<|endoftext|>`
    - eos = argmax = 첫 `<|endoftext|>`
    - mask가 연속
    - 64 초과 caption 없음
    - eos < 16
- **순서 (v3.1)**
  - T0(source → metadata에서 snapshot 경로 → tokenizer identity → token 검사)를 CLIP weight를 읽기 **전에** 끝낸다.
  - 그 뒤에 `load_pinned_clip`(weight / config / revision 검증과 load)을 부른다. 이것은 같은 snapshot 경로를 돌려줘야 하고, 시각 prefix build의 identity와도 같아야 한다.
- **P0 (batch마다, fp32)**
  - (a) full-64 suffix vs 같은 forward의 `text_projection(pooler_output)`
  - (b) 앞 16 위치 suffix vs full 64 suffix
  - (c) (v3.1, 감독 G1) 첫 batch의 `get_text_features` vs (a)의 기준
    - g와 차이를 finite로 검사하고 gate에 넣는다.
    - 값이 기록되지 않았으면 실패다.
  - 셋 다 max |Δ| < 1e-4.
- **P1:** fp16 저장 prefix로 다시 계산한 값과 `text_part[:, 1:5]`의 최소 cos ≥ .999. 모든 행·slot에 적용하고, 반올림하지 않은 값으로 판정한다.
- **P2 / P3:** 유한성, 행 순서.
- **PC causal sentinel (첫 batch, 실제 prefix)**
  - q = eos − 1 뒤의 위치에 noise를 넣는다.
  - 정상 경로에서는 q까지의 layer-11 출력이 그대로다(< 1e-5).
  - 양방향 대조에서는 바뀐다(> 1e-3).
  - 둘 다 성립해야 통과다. 약한 대조 두 종류의 값도 같이 기록한다.
  - (v3.1, 감독 G2) 두 판정 수치는 반드시 있고 finite여야 한다. 없거나 NaN / ±inf이면 PC 실패이고, P2 비유한값으로도 기록한다.
- **실패 처리:** 실패하면 `.partial`과 `FAILED_REPORT.json`만 남기고 `meta.json`은 쓰지 않는다. T0가 실패하면 장치 작업 없이 멈춘다.
- **identity**
  - CLIP: 시각 builder의 `load_pinned_clip`(경로로 import, sha 기록)으로 읽는다. snapshot revision, weight hash, tokenizer blob, transformers 버전을 확인한다.
  - tokenizer: 같은 snapshot에서 5개 파일이 각각 donor 기록 blob으로 resolve되고 hash가 같을 때만 `local_files_only`로 읽는다.
  - 시각 prefix build의 `model_identity`와 revision / weight가 같아야 한다.

### 12.3 64행 표본 실행안 (제출만; 확인 전에는 실행하지 않음)
- **표본 규칙:** 데이터셋마다 `np.unique(np.linspace(0, n−1, 64).astype(int64))`(시각 builder `--pc_rows`와 같음).
  - 대상 행: 64행 × slot 4 = 256 caption.
  - T0는 표본과 관계없이 모든 행에 적용한다.
- **명령** (데이터셋마다 한 번, 순차): `GDNA_TMUX_STATE_DIR=… tmux_run.sh bb_textpfx_pc env -u PYTHONPATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=<빈 GPU 하나> timeout 1800 python stageBB/text_prefix/build_text_prefix.py --dataset <ds> --pc_rows 64 --report_dir stageBB/text_prefix/out/pc_20261125`
  - 세 데이터셋을 한 shell 안에서 순서대로 돈다.
- **출력:** 새 폴더 `stageBB/text_prefix/out/pc_20261125/pc_text_<ds>.json`만 쓴다. cache는 쓰지 않는다.
- **자원:** GPU 하나(`nvidia-smi`로 빈 것 확인), 수 분, 디스크 수 MB.
- **실행 직전 확인**
  - builder와 테스트 sha가 제출본과 같은지
  - pin(builder, 시각 builder, 세 pfx10 meta / SLOT_MAP / caption / text_part / has_text, snapshot의 weight / config / tokenizer 5개) `sha256sum -c`
- **실패 처리:** 자동 재시도, 기준 완화, 다른 데이터셋으로 넘어가기를 하지 않는다. 실패한 데이터셋의 report와 log를 남기고 원인을 제출한다.
- **본생성(`--full`)은 표본 결과를 확인받은 뒤 따로 요청한다.**

## 11. v1에서 바뀐 것

- **줄 번호:** model + 93, train + 13–15.
- **λ와 데이터셋:** v1은 Flickr λ로만 썼다. COCO 텍스트 λ는 .10이고, cibhash는 1.5(COCO, NUS)다.
- **F3:** 쓰기가 epoch 0에만 일어난다는 점(`codebook_freeze_after_epoch=1`)과 view 2도 쓴다는 점이 빠졌다.
- **view 2의 detach 이유:** v1은 "두 번째 backward 방지"라고 썼지만 틀렸다. backward는 원래 한 번이고, view 2의 텍스트 출력은 어떤 손실도 읽지 않는다. detach는 계산과 메모리만 줄인다.
- **validation fallback:** whitening을 생략한다. no_grad는 trainer가 걸고, `text_part_tokens`는 None으로 남는다.
- **clip_dense(m 5455):** v1은 target으로 분류했지만 입력이다(nr).
- **v1에 빠졌던 항목**
  - has_text gate
  - 텍스트 quantizer가 eval 모드라 EMA 쓰기가 없음
  - text_code_kl confidence 가중치
  - Wasserstein gradient가 plan P로도 감
  - m 4951 / 5064의 다른 독자
  - bit-mode τ
  - whitening 통계의 출처
- **v1 처리안의 "routing-only 4971"은 활성 입력이 아니다(nr).** 활성 입력 자리는 m 4949 하나다.
- **ntxent dynamic τ:** "λ 0으로 계산"이 아니라 l 3665 조건 때문에 도달하지 않는다.
- **새로 확인한 것**
  - causal mask 함정
  - prefix 길이 측정
  - scorer의 빠진 키 처리
  - 배포 routing이 `free_router`라는 점
  - 쓸 수 없는 도구
  - 동등성 계획
