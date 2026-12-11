# T2CT CUR-T2 9 실행 패키지 (2026-11-30 02:09:57 KST, 제출, 실행 전)

**요청.** 이 패키지에 대한 감독 기술 확인과, **CUR-T2 9 cell 한 번**(사후 T2 검사 포함)에 대한 소진형 허가를 요청한다.
- 범위 밖
  - CPD-T2 9: 같은 runner를 ARM=CPDT2로 쓰되, 별도 패키지·별도 PIN·별도 출력·별도 허가로 낸다(§10).
  - G-reuse / CTRL, 추출, 채점, e004·e019·e044·e059 값 읽기
  - 다른 seed·dataset·endpoint, 재시도, source 재적용
  - official·sealed test, concat, student router 5a, 자동 채택
- 이 패키지를 준비하며 학습·추출·채점·실데이터 forward는 하지 않았다. 실데이터 파일은 다음 용도로만 읽었다.
  - hash: base manifest 생성, preflight 개발 실행 2회, PIN
  - test fixture 복사: gate-1 run과 TCX BASE Flickr s42의 args / log / e004를 tmp로 복사해 읽기만 했다.
- scientific_goal_met=false. 이 패키지는 CUR-T2가 정해진 차이 하나로만 학습되었는지를 보는 기술 검사까지다. top-2 효과는 판정하지 않는다.

**근거**
- PREREGISTRATION_T2CT.md 74d5679a
  - §2 arm·endpoint, §2 S4(CUR-B 9 + G-nest 뒤에 CUR-T2)
  - §3 실패 시 출력 보존, 재시도·기준 변경 없음
- AMEND1 05b334da F1: w1 ∈ [.5, 1]. 작동 증거는 학습 log의 img changed > 0이다.
- CUR-B 9 + G-nest v2 종료(11-29 22:59:23, rc 0)
  - CURB_OK 8ce7da4b, 9/9 PASS
  - 감독 groundeddna-ff 종료 검토: `result/research_supervision_20261113/T2CT_CURB_terminal_{accounting,gnest,identity}_review_20261129.json`
- 감독 ff 준비 지시(11-29 23:20)
  - CUR-B 자기 seed 명령에 `--codon_input_mix top2_weighted`만 더한다.
  - GATE1_OK와 CURB_OK / G-nest 전체 통과에 의존한다.
  - source·args·manifest·PIN을 기계 검사로 묶는다.
  - CURB runner 계약을 재사용한다.
  - 바뀐 부분은 집중 검사와 음성·양성 대조로 확인한다.

**PIN.** `stageT2CT/PINS_T2CT_CURT2.txt` **9efed058f5093ff38f1fd90d601e5cd6fc16d008abcacc5266248dba81fed798**, 325줄.
- builder `make_t2ct_t2_pins.sh` fbc4a3ee로 만들었다(PINS_OK, 2026-11-30 02:07:4x KST). 내가 따로 `sha256sum -c`를 돌려 rc 0을 확인했다.
- 구성: 적용 tree·generator·helper .py 52 + 그 밖의 gate-1 PIN .py, CUR-B base run 파일 54, cache 48, CLIP 2, stageT2CT 75(도구·test·manifest·명령·검증 기록) 등. TCX BASE run 파일은 0개다.
- 들어 있는 것
  - gate-1 PIN의 .py 전체: 지금도 verify되며, 다시 hash했다.
  - gate-1 증거 7개
  - CUR-B 증거: CURB_OK.json, gnest_gate.json, gnest_preflight.json, out/curb/PINS_at_start.txt, PINS_T2CT_CURB.txt(지금도 verify), tmux 기록 3개
  - 명령: CURRENT 9, XB 9, CPD 3, stageT2CT/cmds 29
  - base manifest가 나열한 base 파일 54개와 base 기록(CURB_OK)
  - COCO·NUS·Flickr cache(visual_tokens 배열 제외)와 CLIP snapshot
  - 이 패키지의 도구·test, manifest 5개
  - 채택한 검증 증거(§6): battery run 1 JSON과 tmux 기록, 집중 검사 driver·JSON·tmux 기록, run 1의 원본 test 사본, builder mutant 기록 v1–v4
  - 취소된 run 2의 CANCELLED 기록과 tmux 기록은 있으면 넣는다. builder는 이것을 요구하지 않는다(test가 기록 없이도 발행되는지 검사).
- 넣지 않은 것: visual_tokens 배열, `/data` 경로, `dataset/*/setting1` split 파일(test.txt를 hash하면 공식 label을 읽게 된다)

## 1. cell과 결속
| 조합 | tag | 명령 sha256(앞 16자) | base = 자기 seed CUR-B run (11-29) | P |
|---|---|---|---|---|
| COCO s42 | td1_coco_V6c1fK64apG0PSLT10W15CURT2_N59_s42 | ad209157ea0c601a | 261129+mscoco_…CURB_N59_s42 | e044 |
| COCO s43 | td1_coco_V6c1fK64apG0PSLT10W15CURT2_N59_s43 | 152aafa6073b3b8c | 261129+mscoco_…CURB_N59_s43 | e044 |
| COCO s44 | td1_coco_V6c1fK64apG0PSLT10W15CURT2_N59_s44 | d5d4f2ea4a1e3568 | 261129+mscoco_…CURB_N59_s44 | e044 |
| NUS s42 | td1_nus_V6fK64apG0PSCURT2_N59_s42 | a2d63ba235d740e9 | 261129+nuswide_…CURB_N59_s42 | e009 |
| NUS s43 | td1_nus_V6fK64apG0PSCURT2_N59_s43 | cb2660d82a13eb1f | 261129+nuswide_…CURB_N59_s43 | e009 |
| NUS s44 | td1_nus_V6fK64apG0PSCURT2_N59_s44 | 17659d4a7a6e2561 | 261129+nuswide_…CURB_N59_s44 | e009 |
| Flickr s42 | td1_flickr_V6fK64apG0PSCURT2_N59_s42 | 79971883bd5d12b3 | 261129+flickr25k_…CURB_N59_s42 | e009 |
| Flickr s43 | td1_flickr_V6fK64apG0PSCURT2_N59_s43 | 22136b3b6cd03701 | 261129+flickr25k_…CURB_N59_s43 | e009 |
| Flickr s44 | td1_flickr_V6fK64apG0PSCURT2_N59_s44 | 7bddf00a60577a04 | 261129+flickr25k_…CURB_N59_s44 | e009 |

- **명령은 CUR-B 자기 seed 명령에 `--codon_input_mix top2_weighted`만 더한 것이다(tag 제외).**
  - `gen_t2ct.py --check` 116/116이 조합마다 "CURT2 = CURB + flag except the tag"를 검사한다. runner preflight도 같은 검사를 다시 돌린다.
  - 그대로인 것: `--stop_after_epoch 59`, `--epoch 60`, `--lr_schedule_horizon 60`, Sinkhorn horizon COCO 45 / NUS·Flickr 10, `--routing_plan_detach_pool` 없음(9개 파일에서 확인).
- endpoint: P = COCO e044 / NUS·Flickr e009, L = e059, 서술용 e004와 COCO e019. best epoch 선택은 없다. 이 패키지는 값을 읽지 않는다.
- **base manifest** `manifests/T2_BASE_MANIFEST_CURT2.json` **679cc2169d8f5fb4a95e4a7d8408f02e4542d5467badeabf4c2fb227e9b98706**
  - 만든 도구: `build_t2_base_manifest.py` 2cd41296
  - base = CURB_OK.json(8ce7da4b, pass, 9 PASS)의 run_dirs에서 고른 9개 CUR-B run이다.
  - entry마다 args.txt, log.csv, e{P}와 e059 checkpoint + runtime sidecar = 6개, 합계 54개 파일의 sha를 담는다.
  - entry마다 arm 규칙을 담는다.
    - 바뀌는 key는 `codon_input_mix` top1 → top2_weighted 하나다.
    - 새 key는 없다.
    - base 값: `codon_input_mix` top1, `routing_plan_detach_pool` False
- CURRENT와 CPD base는 섞지 않는다. CUR-T2 base는 모두 11-29 CUR-B run이고 CPD-T2 base(TCX XB)와 겹치지 않는다(test가 검사).

## 2. 실행 명령과 launcher
- launcher는 검토된 로컬 wrapper v2(`stageT2CT/tmux_local_run.sh` ada5d874)다. `/data`로 자동 전환하지 않는다. runner에 `/data` 경로와 tmux_run.sh 호출이 없음을 test가 검사한다.
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh t2ct_curt2_20261130 \
  timeout --kill-after=120 28800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/run_t2ct_t2.sh CURT2 "<G0> <G1> <G2> <G3> <G4> <G5>"
```
- GPU: 실행 직전 `nvidia-smi`로 유휴 GPU 6개를 고른다. runner가 유효·서로 다름·유휴(조회 실패도 실패)를 다시 검사하고, index와 UUID를 `out/curt2/gpu_map.tsv`에 남긴다.
- canonical 기록: `stageV8/r7_checks/tmux/t2ct_curt2_20261130.{cmd,log,status}`(status는 소문자 rc=)

## 3. 단계와 시간 상한 (runner `run_t2ct_t2.sh` b96f5af8)
| 단계 | 내용 | 시간 상한 |
|---|---|---|
| 인자 | ARM ∈ {CURT2, CPDT2}(대소문자 구분), GPU 문자열 하나. 그 밖이면 rc 2 | — |
| preflight 1 | out/curt2 없음; PINS_T2CT_CURT2.txt verify; `gen_t2ct.py --check` | PIN 1800 s, gen 600 s |
| preflight 2 (gate-1, 적용 source) | GATE1_OK.json bytes = 77bfb059.., pass, start PIN = PIN = 6bf31c6d..; gate-1 status bytes = 4f33cbd8.., `rc=0`; POST_APPLY bytes = ad63f3eb.., shared tree에서 verify | 각 120 s |
| preflight 3 (CUR-B 증거, CURT2에만) | CURB_OK.json bytes = 8ce7da4b..; CUR-B gnest_gate.json bytes = 645552ba..; CUR-B tmux status bytes = 700c4dad.., `rc=0`; 내용: CURB_OK pass, 9 entry 모두 PASS, PIN sha 셋(정식·시작·사본) = 65db5c15.., 기록된 gate sha = 그 gate 파일; gate pass, 9 entry PASS | 각 120 s |
| preflight 4 (T2 base 전체) | out/curt2 생성, PIN 시작 사본; `check_t2ct_t2.py preflight --arm CURT2`: manifest bytes = 679cc216.., version 1, complete, arm = CURT2, 정확히 9 entry, P 44/9/9·L 59·checkpoint e004..e059, entry마다 arm 규칙; base 기록(CURB_OK)이 manifest sha이고 pass·9 PASS·모든 base run을 run_dirs에 포함; **base 파일 54개를 모두 다시 hash**; base args가 seed s·split 42·stop 59·base tag·base 값을 가짐; base log가 epoch 0..59. 하나라도 어긋나면 rc 9, cell 0개 | 1800 s |
| preflight 5 | runner 9 tag = manifest t2_tag; 9개 명령의 절대 경로 인자가 `/data`로 풀리지 않음; 9개 run dir 없음(main + worktree result/); /home ≥ 38432 MiB(= 20000 + 9 × 2048, df 종료 코드 직접 검사); GPU 6개 유효·서로 다름·유휴 | 120 s, df 60 s, nvidia-smi 각 60 s |
| cells | 6 queue 병렬, GPU당 하나: Q0–Q2 = COCO s42/43/44(G0–G2); Q3–Q5 = NUS s → Flickr s(G3–G5). cell마다 rc, GPU index + UUID, 시작·끝·초를 `timings.tsv`에 기록 | COCO 7200 s, NUS 7200 s, Flickr 3600 s(각 +60 kill) |
| run dir | tag마다 정확히 하나 | — |
| T2 gate | `check_t2ct_t2.py gate --arm CURT2`: 9 entry 모두 평가, entry별 PASS / NOT ESTABLISHED와 실패 항목 전부 보존(§5) | 3600 s |
| caps | run dir 각 ≤ 2 GiB, out/curt2 ≤ 1 GiB(측정 실패도 실패) | du 각 300 s |
| PIN after | 정식 PIN = 시작 사본 = 시작 sha를 먼저 보고, 그다음 내용 verify | 1800 s |
| record | `out/curt2/T2_OK.json`(§8) | 300 s |

- **실패 정책**은 CUR-B runner와 같다.
  - 실패는 queue별로 멈춘다. 그 queue의 다음 cell은 시작하지 않고 `not_started.txt`에 남긴다. 다른 queue는 계속 간다(이미 시작한 cell을 죽이지 않는다).
  - 하나라도 rc ≠ 0이면 rc 10이다. gate를 읽지 않고 완료 기록도 만들지 않는다. log, timings, run dir은 그대로 둔다.
  - T2 gate 실패는 크기와 PIN을 증거로 남긴 뒤 rc 15로 끝나고, T2_OK는 없다.
  - 한 번만 실행한다(out/curt2가 있으면 거부). 재시도·덮어쓰기·삭제는 없다.
- rc 표
  - 2 usage, 3 pins, 4 출력이나 run dir 존재, 5 construction / tag·경로
  - 6 disk, 7 GPU, 8 gate-1·CUR-B 증거 또는 적용 source, 9 T2 preflight
  - 10 cell, 11 run dir 수, 12 PIN 변경, 13 cap, 15 T2 gate, 18 record

## 4. 시간·공간 추정과 근거
- 근거 1: CUR-B 9를 같은 6-cell 부하(GPU당 하나)에서 실측했다(11-29). COCO 3555 / 3661 / 3621 s, NUS 3677 / 3780 / 3646 s, Flickr 1791 / 1806 / 1744 s. run 크기는 815,145,866–815,146,598 B다(checkpoint 12개 포함).
- 근거 2: gate 1에서 같은 CPD Flickr s42 5 epoch을 top2(G-mech) 155 s, top1(G-off) 145 s로 쟀다(2-cell 부하, 시작 시간 포함). 비율은 약 1.07이다.
- 예상(측정이 아니라 환산)
  - COCO ≈ 3.8–3.9 ks, NUS ≈ 3.9–4.0 ks + Flickr ≈ 1.9 ks
  - wall ≈ max(COCO, NUS + Flickr) ≈ 5.9 ks ≈ 1.65 h, preflight·gate·PIN 포함 약 1.75 h
  - 새 arm의 완료를 가정하지 않는다.
- cell timeout의 여유
  - CUR-B 실측 최대 대비: COCO 1.97배, NUS 1.90배, Flickr 1.99배
  - 1.07배 환산값 대비: COCO 1.84배, NUS 1.78배, Flickr 1.86배
- 최악 합계는 약 6.9 h다(preflight ≈ 1.5 h, cells 10920 s, gate 3600 s, du 10 × 300 s, PIN 1800 s, record 300 s). 바깥 상한은 28800 s(+120 kill)다.
- 디스크
  - 9 × 약 815 MB ≈ 7.3 GB를 예상한다. top2는 parameter를 더하지 않으므로 checkpoint 크기는 같을 것으로 본다(gate 1 e004 key·shape 동일, §6 실제 replay).
  - 하한은 38432 MiB다. 지금 /home 여유는 103119 MiB다(02:09).
- GPU 6개는 실행 직전에 다시 고른다. NUS와 Flickr는 같은 GPU에서 순차로 돈다.

## 5. T2 사후 검사 (entry별 36항목, `check_t2ct_t2.py` 1eb95288)
- **값을 읽지 않는다.** mAP·SR·해석 지표는 열지 않는다. log에서는 열 존재, epoch, 유한성, 범위만 본다.
- entry 기본 5항목
  - base 파일이 아직 manifest sha와 같다.
  - runner rc 0
  - run dir이 main result/에 정확히 하나, worktree result/에는 없다.
  - route 줄이 있다.
  - Traceback이 없다.
- args 10항목(자기 seed CUR-B와 비교)
  - base key가 빠지지 않는다.
  - 새 key는 정확히 없다(arm 규칙). 새 key 값 검사도 같은 규칙이다.
  - 공유 key는 save 경로 셋 / date / tag 말고 모두 같다. 단 **정확히 `codon_input_mix` 하나만** 다르다. 이 key는 base top1 → T2 top2_weighted로 정확히 바뀐다.
  - `codon_input_mix` = top2_weighted
  - random_seed = s, val_split_seed = 42, stop 59가 두 파일 모두에서 성립한다.
  - tag 줄이 CURT2 tag를 담는다.
- log 7항목
  - epoch 0..59가 순서대로 있다.
  - header = base header + 정확히 codon_mix 32열. mix 열을 빼면 base header와 순서까지 같다.
  - base의 train_* 값이 모든 행에서 유한하다.
  - train img / train txt / val img mix 진단이 모든 행에서 유한하다(val txt는 기록만 하고 검사하지 않는다).
  - 모든 w1 ∈ [.5, 1](AMEND1 F1), 모든 changed ∈ [0, 1]
  - **학습 행**의 img changed 가운데 0보다 큰 값이 하나 이상 있다. 이것이 mix가 작동했다는 증거이고, validation 값은 세지 않는다.
- checkpoint 14항목
  - e004..e059 12개가 모두 있고, 각각 bytes = 자기 runtime sidecar sha
  - P와 L에서 state_dict key·shape·dtype이 base의 같은 epoch과 같다. 이것은 뒤 채점의 load 가능성을 보는 항목이다. tensor 값은 비교하지 않으며 달라야 정상이다.
- **예외 계약**은 CUR-B checker와 같은 `_stage` helper를 그대로 쓴다(import).
  - 단계 안의 오류는 `<단계>: evaluated without an exception` 실패가 되고, info.errors에 기록되며, 다른 단계와 entry는 계속 평가한다.
  - 읽을 수 없는 manifest는 manifest 실패다.
  - entry 밖 backstop도 같은 방식이다. 다만 manifest 검사를 통과한 entry로는 그 경로에 닿을 수 없어 mutant 대상에서 뺐다.
- **NOT ESTABLISHED 처리.** 한 entry라도 NOT ESTABLISHED이면 rc 15이고 T2_OK는 없다. 그 데이터셋·seed의 CUR-T2 − CUR-B 비교는 P와 L 모두 NOT ESTABLISHED다. 재실행, 대체 run, 기준 수정, 자동 진행은 없다.

## 6. 검증 결과 (CPU, 실데이터 forward 없음)
| 검증 | 결과 | 기록 |
|---|---|---|
| 새 test `tests/test_t2ct_t2.py` 367365de(최종) | **187 passed**: 집중 검사의 정상 baseline, 337.29 s, rc 0 | `mutants_t2_focus3_20261130.json` 0ddf84a2 |
| ↳ 실제 base manifest preflight(두 arm) | PASS. arm을 바꿔 주면 manifest 실패, 두 base가 겹치지 않음 | |
| ↳ 실제 run replay(복사본) | G-mech args(stop 59, CPD-T2 tag) vs TCX BASE Flickr s42 → CPD-T2 규칙 전부 통과; G-off(top1) args vs G-mech args → CUR-T2 규칙 전부 통과(실제 tree에서 flag가 args 한 줄만 바꿈을 확인); flag off args는 CPD-T2 규칙에서 정확히 2항목 실패; G-mech log vs XB log header → 길이(0..59) 항목만 실패; G-off log → mix 규칙 6항목 실패; G-mech e004 vs G-off e004 → key·shape·dtype 같음, bytes 다름 | |
| ↳ 합성 음성(두 arm) | args 9종, log 9종, checkpoint 6종, entry 8종(모호하거나 base가 바뀐 entry는 5항목만, 읽을 수 있는 entry는 36항목인지도 검사), 읽을 수 없는 checkpoint, 잘못된 cells 줄, manifest 10종, base 기록 3종, base 7종: 모두 지정 항목만 실패 | |
| ↳ runner rig(복사본, 가짜 학습기·nvidia-smi·df·timeout, 합성 base) | 두 arm 성공 경로; CPD-T2는 CUR-B 증거 없이 실행, CUR-T2는 거부; usage 5종; preflight 거부 30종(CUR-T2; df 종료 코드, CUR-B 증거 8종, manifest 규칙과 runner tag 불일치 포함) + CPD-T2 manifest 규칙 1종; compute-apps 조회 강제 124 → rc 7 + 양성 대조; NUS 실패 → Flickr 미시작; COCO 실패; entry 하나 NOT ESTABLISHED 3종; 첫 entry 파일 오류에도 9개 상태; cap; construction; PIN 변경 2종; 시간 상한·`/data` 없음 정적 검사; **CUR-B runner 계약 줄(helper·cell·queue·dispatch·cap·PIN) 바이트 동일** | |
| **mutation battery run 1** (driver `run_t2_mutants.py` 8f5a0038, runner b96f5af8, checker 1eb95288, test aab644ed) | **77/80 검출.** status rc=1, 23:44:31–01:03:46, 4755 s. baseline 185 passed(342.04 s). 미검출이 하나라도 있으면 rc 1을 내는 설계대로 끝났고, 실행 오류는 없다. 미검출 3개는 등가 mutant가 아니라 **test의 검증 공백**이다. (1) base tag check off: base args의 tag 줄을 바꾸는 test가 없었다. (2) ambiguous entry read further, (3) changed-base entry read further: test가 실패 항목만 보고, 더 읽은 항목이 모두 통과해 구별되지 않았다. 이 기록과 원본 test는 그대로 보존한다 | `mutants_t2_run1.json` ed584c79, tmux `t2ct_t2_mutants_run1_20261129`, `pre_t2_run2/test_t2ct_t2_run1_aab644ed.py` |
| ↳ test 보강(aab644ed → 367365de) | 추가만 했다. 기존 줄 변경은 base 음성 test의 parametrize 목록 한 줄(`base_tag` 추가)뿐이고 기존 assertion은 모두 남아 있다. entry 음성 test는 이제 항목 수도 검사한다(모호하거나 base가 바뀐 entry 5, 읽을 수 있는 entry 36, args 단계 자체가 예외면 27) | `pre_t2_run2/test_run1_to_final_20261130.diff` 8388ea43 |
| **집중 검사** (`run_t2_focus3.py` 700a42f8. driver 8f5a0038의 M 목록에서 세 mutant의 정의를 parse로 읽었고 다시 적지 않았다. runner·checker는 run 1과 같고 test는 367365de) | 정상 baseline **187 passed**(337.29 s). 세 mutant 모두 **검출**(-x, 지정 assertion 실패). base tag → `test_preflight_base_negatives[CURT2-base_tag]` 실패: preflight가 base 문제를 보고하지 않아 `assert (0 == 1)`. ambiguous → `test_gate_entry_negatives[CURT2-also_in_worktree]` 실패: `assert 36 == 5`. changed-base → `test_gate_entry_negatives[CURT2-base_changed]` 실패: `assert 36 == 5`. status rc=0, 02:00:52–02:07:18, 386 s | `mutants_t2_focus3_20261130.json` 0ddf84a2(mutant별 old/new 문자열, FAILED id, assertion 줄 포함), tmux `t2ct_t2_focus3_20261130` |
| ↳ run 1의 77개 재사용 근거 | runner·checker·driver bytes가 run 1과 같다. test 변경은 위와 같이 추가뿐이라, run 1에서 검출된 77개를 실패시킨 assertion이 최종 test에도 그대로 있다. 따라서 77개는 다시 돌리지 않았다(감독 25 지시) | |
| battery run 2(**취소, partial**) | 01:05:53에 최종 test로 시작했다. 감독 25 지시를 받고 02:00:04에 내가 그 process group(79293)에 SIGTERM을 보냈다. status rc=143, 3251 s. 끝난 22개 mutant는 모두 검출이었고, JSON과 baseline 기록은 없다. **80/80이나 정상 완료로 세지 않으며, 판단 근거로도 쓰지 않는다** | `mutants_t2_run2_CANCELLED_20261130.txt` 207dab76, tmux `t2ct_t2_mutants_run2_20261129` |
| PIN builder test `tests/test_t2ct_t2_pins.py` 73f86d33 | 14 passed: 두 arm 정상 발행(목록 수·arm 분리), 해시 뒤 검증 실패 → 발행 없음, 기존 PIN 거부, 빌드 중 생긴 PIN을 덮어쓰지 않음, gate-1 PIN 깨짐, CUR-T2만 CUR-B PIN 요구, 파일 누락, 다른 arm manifest 거부, usage 3종, **취소된 run 2 기록 없이도 발행**, **채택한 집중 검사 기록이 없으면 거부** | |
| builder mutant(`run_t2_pin_builder_mutants.py` 0f83da1c, 7종) | v1 6/7: "배타적 ln → 덮어쓰기" 미검출. 시작 검사가 먼저 막아 test가 구별하지 못한 검증 공백이다. 빌드 중 PIN이 생기는 test를 더해 v2 7/7. 목록을 바꾼 builder로 v3 7/7. 최종 builder fbc4a3ee(채택 증거 목록)로 **v4 7/7**(baseline 14 passed) | `mutants_t2_pin_builder_20261129.txt`(v1, 보존), `_v2`, `_v3`, `_v4.txt` |
| import closure(정적, model·data 없음, 이 PIN 기준) | 학습 경로(`import_closure_check.py` aa443410): **28개, 미pin 0, 불일치 0**. entry `storage_entry_r7.py`와 `stageCK/compact_save.py`도 PIN에 있다. T2 도구 경로(`t2_closure_check.py` 43755304: `gen_t2ct.py --check`와 `check_t2ct_t2.py`, file spec으로 불린 gen_tcx / check_t2ct_gnest / nest_gate 포함): **10개, 미pin 0, 불일치 0**. 이 도구는 개발 중 옛 CUR-B PIN에 대고 돌렸을 때 새 checker 하나를 미pin으로 잡았다(실패할 수 있음을 확인). 첫 판은 file spec 모듈을 놓쳤고, 그 dry run에서 발견해 고쳤다 | `IMPORT_CLOSURE_curt2_20261130.json` 8d226c43, `T2_TOOL_CLOSURE_curt2_20261130.json` ec114e87 |
| 생성기 | `gen_t2ct.py --check` 116/116, rc 0 | |

- fixture 범위
  - 실제 파일은 읽기만 하고, test가 보는 실제 파일은 모두 tmp로 복사한다(hard link 없음).
  - runner 흐름은 합성 base 9개 × 2 arm과 가짜 학습기로 시험했다. 실제 GPU, 실제 결과 root, 실제 `out/`는 건드리지 않는다.
- 전체 suite와 CUR-B battery는 다시 돌리지 않았다(지시대로).

## 7. CUR-B runner(df02df0b) 대비 변경 (`run_t2ct_t2.sh`)
- 그대로 가져온 것(test가 줄 단위로 동일함을 검사)
  - helper: pins / filesha / floor / gpuvalid / gpufree / nodir / onedir / size_ok
  - cell / queue 함수와 dispatch 줄, wait·rc 집계, run dir 확인, caps
  - PIN 시작 사본과 전후 검사
  - timeout 값(COCO·NUS 7200 s, Flickr 3600 s)과 하한 38432 MiB, cap 2 GiB / 1 GiB
- 바꾼 것
  - 인자 ARM 추가. arm별 manifest·sha·tag 목록을 상수로 고정했다. PIN = `PINS_T2CT_<ARM>.txt`, 출력 = `out/<arm>`(소문자)
  - CURT2에만 CUR-B 증거 단계를 추가했다(§3 preflight 3).
  - G-nest preflight·gate 호출을 `check_t2ct_t2.py preflight/gate --arm`으로 바꿨다. 출력 이름은 t2_preflight / t2_gate다.
  - path check가 manifest의 `t2_tag`를 읽는다.
  - 완료 기록 이름은 `T2_OK.json`이다. arm, CUR-B 증거 sha(CURT2), T2 preflight·gate sha를 담는다.
  - 머리 주석, log 접두어 `[t2ct-t2 <ARM>]`
- diff 전문: `stageT2CT/t2_runner_vs_curb_20261130.diff` 36d1dc5c

## 8. 출력 목록 (이 범위 밖으로는 쓰지 않음)
- `stageT2CT/out/curt2/` 아래
  - PINS_at_start.txt, t2_preflight.{json,log}, path_check.log, gpu_map.tsv
  - cells.txt, not_started.txt, timings.tsv, `<tag>.log` 9개
  - t2_gate.{json,log}, sizes.tsv, T2_OK.{json,log}
- run dir 9개: `/home/yschoi/GroundedDNA/result/<date>+{mscoco,nuswide,flickr25k}_setting1_<CURT2 tag>+bs+64+e+60+proj_lr+0.001`(각 ≤ 2 GiB)
- tmux 기록: `stageV8/r7_checks/tmux/t2ct_curt2_20261130.{cmd,log,status}`
- T2_OK.json이 담는 것
  - arm, pass, entry별 status
  - PIN sha(정식·시작·사본), runner sha, manifest 경로·sha
  - gate-1 증거 sha 2개, POST_APPLY sha, CUR-B 증거 sha 3개, T2 preflight·gate JSON sha
  - timings 9행, GPU 대응 6행, run dir 9개, 크기 10행

## 9. 한계와 위험
- **COCO 이미지 폴더는 `/data`(I/O error)로 링크돼 있다.** CUR-B COCO 3개가 같은 cache 모드에서 e059까지 rc 0으로 끝났으므로, 이 위험은 CUR-B에서 실제로 문제되지 않았다. 같은 경로의 CUR-T2에서도 같을 것으로 보지만 보장은 아니다. 틀리면 rc 10이다.
- top2는 학습을 약간 느리게 한다(gate 1 실측 약 7%). 6-cell 부하에서의 값은 재지 않았다. timeout 여유는 §4에 적었다.
- T2 검사는 tensor 동일성을 보지 않는다. CUR-T2는 epoch 0부터 CUR-B와 다르게 학습되므로 G-nest 같은 재현 검사는 없다. "정해진 차이 하나로 학습했다"는 args 규칙, log 규칙(mix 작동), 명령 생성 검사로 본다.
- validation의 text mix 값은 검사하지 않는다(사전 등록 §1 D4: val은 이미지 호출만 관측한다).
- CUR-B run 9개는 base이자 PIN 대상이다. 채점이 끝날 때까지 바꾸거나 지우지 않는다.
- runner의 첫 실제 실행이 이 run이다. 시험은 가짜 학습기·합성 base로 했다. 실제 run 재현은 replay test(gate-1 run 복사본)로만 했다.
- dataset split 파일은 PIN에 넣지 않았다(test.txt를 hash하면 공식 label을 읽게 된다).

## 10. 다음 패키지와 준비 구분 (지금 실행 없음)
- **CPD-T2 9**는 별도 패키지 `T2CT_CPDT2_PACKAGE_20261130.md`로 낸다.
  - runner·checker·test는 이 패키지와 같은 bytes를 쓴다.
  - base manifest `T2_BASE_MANIFEST_CPDT2.json` 506f0013은 TCX BASE 9개(11-28)를 GREUSE_MANIFEST 18f533c4에 묶는다. 규칙: 새 key `codon_input_mix` = top2_weighted 하나, base 값 `routing_plan_detach_pool` True, base에 `codon_input_mix` 없음
  - 의존성: gate 1
  - PIN `PINS_T2CT_CPDT2.txt`, 출력 `out/cpdt2`, 허가는 따로 받는다. 두 run은 GPU 6개를 다 쓰므로 겹치지 않는다(runner의 유휴 검사).
- **G-reuse / CTRL·채점**은 그 뒤 별도 패키지로 낸다.
  - 지금 읽기만 해도 되는 준비 자료
    - GREUSE_MANIFEST(TCX BASE 9의 P/L/e004/COCO e019 checkpoint sha, TCX SR code)
    - SR attempt-2 manifest와 CURRENT s42 / CPD s42 code(CTRL 기준)
    - TCX 채점 도구, 모집단 파일
    - T2 run args의 flag를 읽는 추출 경로(G-mech에서 확인)
  - 실행이 필요한 것(각각 허가 필요)
    - CTRL 재추출(P, SR attempt-2와 비트 동일)
    - G-reuse bridge(TCX BASE를 새 top1 추출기로 재추출 → TCX SR code와 비트 동일. 실패하면 그 비교를 멈추고, 임의 baseline 추가 학습은 없다)
    - CUR-B·CUR-T2·CPD-T2 추출(P, L, e004, COCO e019)
    - 짝 채점: CUR-T2 − CUR-B, CPD-T2 − CPD-B, 같은 seed·endpoint
    - 판정표
