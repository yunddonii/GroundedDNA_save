# T2CT gate 1 결과 — G-off + G-mech (Flickr CPD s42, epoch 0–4) (2026-11-29, 허가 T2CT_gate1_once_20261129 소진)

**한 줄 요약.** gate 1의 모든 단계를 통과했다(rc 0, 294 s, GATE1_OK).
- G-off: flag를 생략한 새 tree의 학습이 11-24 CPD Flickr s42 run과 epoch 0–4에서 같다. log 행이 문자열로 같고, e004 checkpoint는 파일 바이트까지 같다.
- G-mech: 실제 checkpoint에서 혼합 경로의 flag·raw·BIOG·w = (1, 0)·import 항목이 모두 통과했다.
- 이것은 기술 gate다. top-2 혼합의 과학적 효과는 판정하지 않았다. scientific_goal_met=false.

## 실행
- 허가: groundeddna-42, clearance `T2CT_gate1_once_clearance_20261129.json`(1e3bb6c0). launcher는 로컬 v2다(감독 결정).
- 사전 확인: `PRELAUNCH_gate1_20261129.txt`(cbfa6a51), 17:50:19
  - package fa2912d3, PIN 6bf31c6d, launcher ada5d874, runner b6a9b710
  - PIN 203줄 전체 verify rc 0
  - 출력·세션·run tag 없음, GPU 6개 유휴
- 명령: `GDNA_TMUX_STATE_DIR=…/stageV8/r7_checks/tmux bash …/stageT2CT/tmux_local_run.sh t2ct_gate1_20261129 timeout --kill-after=120 21600 bash …/stageT2CT/run_t2ct_gate1.sh "0 1"`
  - G-off는 GPU 0(GPU-4ac2ea6b-1925-e1ba-5463-02827507d897), G-mech는 GPU 1(GPU-47b162a4-5db7-e986-03ea-181752d39fd5)
- canonical 기록: `stageV8/r7_checks/tmux/t2ct_gate1_20261129.{cmd,log,status}`(dcbb4a21 / 1393f773 / 4f33cbd8). status는 `rc=0 seconds=294 end=2026-11-29 17:55:33`이다.

| 단계 | 시각 (KST) | 결과 |
|---|---|---|
| launcher 시작 → runner start | 17:50:39 → 17:50:47 | preflight 통과: PIN, gen check, 참조, run dir 없음, disk, GPU |
| G-off cell (GPU 0) | → 17:53:12 | rc 0 |
| G-mech cell (GPU 1) | → 17:53:22 | rc 0. 두 cell을 모두 기다린 뒤 판정했다 |
| run checks goff / gmech | 17:53 | 17/17 PASS, 22/22 PASS |
| G-off gate | 17:53:29 | O1–O5 PASS |
| SR 추출(G-mech e004, CPU, BIOG, dump) | 17:53:29–17:54:27 | rc 0. deployment forward 79회, 5000행 |
| G-mech harness | 17:54:27–17:55:3x | 23/23 PASS |
| caps | 17:55 | G-off run 174,661,850 B, G-mech run 174,677,698 B(상한 각 2 GiB), out/gate1 1,847,468 B(상한 1 GiB) |
| PIN after | 17:55 | 정식 PIN = 시작 사본 = 시작 sha 6bf31c6d, 내용 verify 통과 |
| record | 17:55:33 | `GATE1_OK.json` 77bfb059, pass true |

- 실행 뒤 내가 다시 PIN 전체를 verify했다: 17:58:39, rc 0, 정식 PIN이 시작 사본과 같다.
- 실패는 없었다. 디스크 여유는 실행 중 최저 108 GiB였다.

## G-off (`goff_gate.json` b97e95e5, `run_goff.json` f456391d)
- O1 header가 같다.
- O2 기준은 0–4로 시작하고, 새 run은 정확히 0–4행이다.
- O3 0–4행이 모든 열에서 문자열로 같다.
- O4 e004가 `check_equal`이다.
- O5 sidecar가 맞다.
- 덧붙여, 새 run의 e004 파일 sha **630c95b30f4614f5…**가 11-24 기준 e004의 sha와 같다(파일 바이트까지 동일).
- args(AMEND1 F2)
  - 기준 key가 빠지지 않았다.
  - 공유 key 가운데 경로·date·tag·stop 말고는 값이 같다(seed 포함).
  - random_seed 42, val_split_seed 42, stop 4다.
  - 새 key는 정확히 D-a/D-b 기본값 6개(TCX BASE 값)와 `codon_input_mix=top1`이다.
- log에 codon_mix 열이 없다.
- 범위: 적용된 tree에서 flag를 생략한 학습이 Flickr CPD s42 epoch 0–4라는 **이 한 경로**에서 기존 run과 같다는 것이다. 다른 데이터셋·seed는 G-nest와 G-reuse가 맡는다.

## G-mech (`run_gmech.json` 7a78d4dc, `gmech_harness.json` d5e7421b)
- run checks 22/22
  - args: `codon_input_mix=top2_weighted`, 나머지 규칙은 G-off와 같다.
  - log 32개 열이 모두 있다.
  - train img·train txt·val img가 유한하다. w1은 [.5, 1], changed는 [0, 1]이다.
  - **train img changed 최대 .558 > 0**(혼합 작동 증거). val img 최대 .694는 진단으로만 둔다.
- harness 23/23
  - F1–F5
    - flag가 args.txt, config.pt, 추출 loader가 만든 model·quantizer, trainer parser가 만든 model·quantizer에서 모두 top2_weighted / True다.
    - key가 없는 과거 args는 top1 / False로 읽힌다.
  - e004 resolved epoch는 4다.
  - R: 행 순서가 SR npz와 같다. raw↔raw(복원한 e004의 CPU mid-eval식 encoding 대 SR 추출의 dump)가 query 500·gallery 4500행 모든 base에서 같다.
  - B: BIOG(raw)가 SR q_dna / g_dna와 같다.
  - W(logit 층위)
    - logits가 유한하다.
    - top-1 token에 대한 두 model의 logits가 **비트 단위로 같다**(최대 차이 0.0).
    - 그 argmax가 top1 model의 raw와 같다.
    - 혼합 token logits의 argmax가 top2 model의 raw와 같다.
    - global slot이 같다.
  - D(관측, query 500행)
    - slot 1–4의 평균 w1: .550 / .552 / .548 / .550
    - top-1 대비 local raw codon이 바뀐 행의 비율: .464 / .554 / .512 / .436
  - I / I2
    - harness import 29개와 SR 추출 import가 모두 PIN과 같은 sha다(미pin 0).
    - SR sidecar의 checkpoint가 이 e004이고, epoch 4, BIOG다.
- 범위
  - 혼합 경로가 학습·저장·복원·추출에서 설계대로 동작한다는 기술 확인이다.
  - D의 비율은 학습 epoch 4의 한 run에서 관측한 값이다. 효과의 증거가 아니다.

## 정정 1건 (사실 서술의 오류, 판정 영향 없음)
- 사전 등록 §1 D4와 gate-1 패키지 §3에는 "validation은 이미지 호출만이고, text 경로는 학습 forward에서만 돈다(val txt는 NaN 예상)"라고 적었다. 이 서술은 **text-DNA codon 경로에 대해서는 틀렸다.**
- 관측
  - G-mech log의 val txt 진단이 유한하다(예: slot 1 w1 .503–.516, changed .364–.692).
  - val의 text-hash 손실도 0이 아니다(3.70–3.98).
  - 합성 fixture로 확인했다: eval 모드에 caption을 넣으면 routing은 caption 없는 `codebook_mean`이고 `text_part_tokens`는 None이다. 그런데 text-DNA codon 경로는 돌고, txt 진단이 출력된다.
- 판정 영향: 없다. val txt는 사전 등록과 checker 모두에서 "관측값으로 기록"일 뿐이고, 어떤 gate에도 쓰지 않는다.
- 처리
  - 고정된 사전 등록과 패키지는 바꾸지 않는다.
  - 이후 보고에서는 "validation에서는 routing이 caption 없이(codebook_mean) 돌지만, text-DNA codon 경로와 그 진단은 돈다"로 쓴다.
  - 그 경로가 eval에서 켜지는 정확한 소스 위치는 이번에 추적하지 않았다(`compute_text_path`는 `self.training`을 요구하므로 다른 경로다).

## 다음
- 남은 단계(감독 검토 뒤, 각각 따로 허가): CUR-B 9개 + G-nest(AMEND2), CUR-T2 / CPD-T2 cell, G-reuse·채점.
- 이번 허가에는 27 cell, G-nest/G-reuse, 다른 데이터·seed·endpoint, 효과 채점, source 재적용이 들어 있지 않다.
