# T2CT gate-1 실행 패키지 — G-off + G-mech (Flickr CPD s42, epoch 0–4) (2026-11-29, 실행 전)

**요청.** 이 패키지에 대한 감독 기술 확인이다. 실행 요청이 아니다.
- 확인을 받으면 gate 1을 한 번 실행한다. 실행 허가는 감독이 따로 발행한다.
- 지금까지 학습·추출·채점·실데이터 forward는 하지 않았다. 실데이터 파일은 hash 계산과 테스트 fixture 복사(읽기만)에만 썼다.

**근거**
- PREREGISTRATION_T2CT.md 74d5679a, AMEND1 05b334da, **AMEND2 {AMEND2}**(G-nest의 새 key 규칙. gate 1에는 영향 없음)
- 감독 지시 groundeddna-7c(G-off/G-mech 패키지 준비), groundeddna-ea(사전 검토의 좁은 수정 5개)
- shared tree는 T2CT 적용 상태다(POST_APPLY ad63f3eb, 적용 1회는 소진됐다).

**PIN.** `stageT2CT/PINS_T2CT_GATE1.txt` {PIN} ({PINN}줄, verify rc 0)

## 1. 무엇을 하나
| 단계 | 내용 | 시간 상한 |
|---|---|---|
| preflight | out/gate1 없음; PIN 확인; `gen_t2ct.py --check`(116 항목); 참조 파일 존재; 두 run dir 없음; /home 여유 ≥ 20000 MiB(df 종료 코드를 직접 검사); GPU 2개가 유효·서로 다름·유휴(조회 실패도 실패) | gen 600 s, PIN 1800 s, df 60 s |
| cells | **G-off**: CPD(Flickr, s42) epoch 0–4, flag 생략. **G-mech**: 같은 명령 + `--codon_input_mix top2_weighted`. 둘을 병렬로 돌리고 GPU를 하나씩 쓴다 | 각 3600 s (+60 kill) |
| run checks | `check_t2ct.py run`(goff, gmech): rc 0, run dir 하나, route 줄, Traceback 없음, args(AMEND1 F2), log | 각 900 s |
| G-off gate | `check_t2ct.py goff`: 11-24 CPD Flickr s42와 log.csv 0–4행이 문자열로 같고, e004 `check_equal`, sidecar | 900 s |
| SR 추출 | 생산 경로 `stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py`로 G-mech e004를 추출한다. `POSTBIO_DUMP`로 추출 자신의 raw code도 저장한다 | 3600 s (+60) |
| G-mech harness | `gmech_harness.py`: F1–F5, R, B, W, D, I, I2(아래) | 3600 s (+60) |
| caps | run dir 각 ≤ 2 GiB, out/gate1 ≤ 1 GiB. 측정에 실패해도 실패다 | du 각 600 s |
| PIN after | 시작 때 저장한 PIN과 정식 PIN 파일이 같은지 먼저 본 뒤, 내용을 verify한다 | 1800 s |
| record | `GATE1_OK.json`: 모든 입력·출력 identity, 시작 PIN sha | 300 s |

- 최악의 경우 합계는 약 5.6시간이다. 실행은 바깥에도 상한을 둔다: `timeout --kill-after=120 21600`.
- 예상 소요는 10–15분이다. TCX smoke의 Flickr 15 epoch cell 실측 423 s와 run 291 MB를 근거로 한 환산이며, 측정값이 아니다.
- 한 번만 실행한다. 첫 실패에서 멈추고, 재시도·덮어쓰기·삭제는 없다.
- rc: 2 usage, 3 pins, 4 출력이나 run dir이 이미 있음, 5 construction / reference, 6 disk, 7 GPU, 10 cell, 11 run checks, 12 PIN 변경, 13 cap, 15 G-off gate, 16 SR 추출, 17 harness, 18 record

**명령 (확인 뒤 1회)**
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh t2ct_gate1_20261129 \
  timeout --kill-after=120 21600 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/run_t2ct_gate1.sh "<G_OFF> <G_MECH>"
```
- **현재 `/data`가 Input/output error다(16:03 KST부터 `ls`도 실패).** 위 공유 launcher를 읽을 수 없다.
- dataset, cache, CLIP, 모든 gate 도구와 PIN 원천은 `/home`에 있다. `/data`를 참조하지 않는 것도 확인했다.
- 실행 시점에 `/data`가 복구되지 않았다면, 같은 기록 형식(.cmd / .log / .status, 소문자 rc=)을 쓰는 로컬 wrapper `stageT2CT/tmux_local_run.sh`로 바꿀지 감독이 정한다. 이 wrapper는 지금까지 CPU 개발 실행에만 썼다. 자기 검사에서 rc 3을 기록했다.

## 2. G-mech 항목 (모두 통과해야 함)
- **F flags**
  - F1: args.txt
  - F2: config.pt
  - F3: 추출 loader(`slot_role_probe.parse_args_txt`)로 만든 model과 quantizer
  - F4: trainer parser로 명령 argv를 읽어 만든 model과 quantizer
  - 위 넷 모두 top2_weighted / True여야 한다.
  - F5: flag key가 없는 실제 과거 args.txt(11-24 기준)를 추출 loader로 읽으면 top1 / False다.
- **R rows**: harness의 query·gallery 행이 SR npz의 q_rows / g_rows와 같다.
- **R raw↔raw**: 복원한 e004의 CPU mid-eval식 encoding(명령 argv로 만든 model, eval, BIOG wrapper 없음, `extraction_siglip2.encode_split`)이 SR 추출의 dump raw와 모든 행·base에서 같다(query, gallery).
  - 원래 GPU 학습 trace나 one_epoch의 validation-loss loop와 대조한 것이 아니다.
- **B BIOG↔BIOG**: `batch_global_first(harness raw)`가 SR q_dna / g_dna와 같다. raw와 투영된 DNA가 같다고 요구하지는 않는다.
- **W w = (1, 0)**: logit 층위로 고정한다(`w10_items`).
  - top-1 STE token에 대한 공유 head의 logits가 유한하고, top2 model과 top1 model(같은 e004)에서 비트 단위로 같다.
  - 그 argmax가 top1 model의 local raw codon과 같다.
  - 혼합 token의 logits도 유한하고, 그 argmax가 top2 model의 raw와 같다.
  - global slot raw는 두 model에서 같다.
- **D 관측**: query 행 수 n, slot별 평균 w1, top-1 대비 바뀐 비율을 기록한다. w1은 유한하고 [.5, 1]이다. 이것은 보고값이다. 혼합이 작동한다는 증거(gate)는 학습 log의 train img changed > 0이다(AMEND1 F1).
- **I / I2**: harness와 SR 추출이 import한 모든 source가 PIN에 같은 sha로 있다. SR sidecar의 checkpoint가 이 e004이고, epoch이 4이며, wrapper mode가 BIOG다.

## 3. run checks / G-off gate 항목
- **args**(AMEND1 F2)
  - 11-24 기준 key가 빠지면 안 된다.
  - 공유 key 가운데 경로·date·tag·stop 말고는 값이 같아야 한다. seed는 예외에 넣지 않는다.
  - random_seed 42, val_split_seed 42가 기준과 같아야 하고, stop은 4다.
  - 새 key는 정확히 D-a/D-b 기본값 6개(TCX BASE 값)와 codon_input_mix(goff top1 / gmech top2_weighted)다.
- **log**
  - epoch 0–4가 있고, 기준의 train_* 열이 모두 유한하다.
  - G-off에는 codon_mix 열이 없어야 한다.
  - G-mech: 32개 열이 있어야 한다. train img·train txt·val img는 유한하다. w1은 [.5, 1], changed는 [0, 1]이다. **train img changed > 0인 slot이 하나 이상** 있어야 한다(val 값은 세지 않고 진단으로만 남긴다). val txt는 관측값으로 기록한다(text 경로는 학습 forward에서만 돈다).
- **G-off prefix gate**(TCX nest gate N1/N3/N4/N5를 그대로 쓰고 N2만 고침)
  - header가 같다.
  - 기준은 0–4로 시작하고(그 뒤 행이 있어도 된다), 새 run은 정확히 0–4행이다.
  - 0–4행이 모든 열에서 문자열로 같다.
  - e004가 check_equal이다.
  - 새 e004의 bytes가 sidecar sha와 같다.
  - 범위: G-off는 이 한 경로(Flickr CPD s42, epoch 0–4)의 동일성이다. 다른 데이터셋·seed의 동일성은 G-nest와 G-reuse가 맡는다.

## 4. 감독 groundeddna-ea 사전 검토 반영 (수정 전 판 보존 `pre_ea_review/`, diff `*.ea_fix.diff`)
| 항목 | 수정 | 검증 |
|---|---|---|
| G1-TRAIN-POSITIVE | 혼합 작동 증거를 train_codon_mix_img_changed_s*만으로 판정하고, val은 진단으로 분리 | train = 0 / val > 0 거부 테스트, mutant |
| G1-FINITE-HEAD | `w10_items`: 세 logits와 그 차이가 유한해야 함, 두 model의 logits가 비트 동일해야 함(dmax는 보고만), 층위를 고정 | 가짜 head의 NaN(양쪽)·가중치 차이·argmax 불일치 거부 테스트, mutant 2개 |
| G1-START-PIN | 시작 PIN 사본과 sha를 저장하고, 사후 verify 전에 정식 PIN이 같은 파일인지 확인, 기록에 결속 | 고정 source를 바꾸고 PIN도 맞춰 다시 쓰면 rc 12이고 GATE1_OK 없음(가짜 runner), mutant |
| G1-DF-STATUS | df 종료 코드를 직접 보존·검사 | 숫자 출력 + df rc 1 → rc 6(가짜 runner), mutant |
| G1-TIME-BOUND | 모든 단계에 timeout(위 표), 바깥 상한 21600 s | 정적 테스트(이어진 줄을 합친 뒤 python / extraction / harness / training 호출과 pins / df / du helper 모두에 timeout), mutant(harness timeout 제거) |
| G-nest 새 key | AMEND2 + manifest v2 | 아래 §5 |

## 5. 후속 G-nest / G-reuse 참조 (이번 gate 1에서는 읽지 않음)
- `manifests/GNEST_REF_MANIFEST_v2.json` {GNV2}
  - CUR-B 9개 × 과거 CURRENT 9개 기준
  - P = 44/9/9까지 log·checkpoint와 sidecar sha
  - entry별 기대 새 key와 값(COCO 25, NUS·Flickr 33, AMEND2)
  - seed 기대값
- v1 aab42bcc는 보존하고, 쓰지 않는다.
- `manifests/GREUSE_MANIFEST.json` {GRV1}
  - CPD-B = TCX BASE N59 9개
  - 명령·args·log·config·P/L/이른 endpoint checkpoint와 sidecar
  - TCX 채점 SR code npz(새 top1 추출기가 비트 단위로 재현해야 할 고정 출력)
- 두 manifest 모두 complete이고 누락 0이다. 참조가 없거나 맞지 않으면 그 비교를 멈춘다. 대체 baseline이나 추가 학습은 없다.
- 27 cell 명령은 생성기 검사를 통과했다(stop 59, -e 60, lr horizon 60, Sinkhorn 45/10/10, CUR-B·CUR-T2·CPD-T2). 실행은 별도 패키지에서 한다.

## 6. 검증 (CPU, 실데이터 forward 없음)
- `tests/test_t2ct_gate1.py` **45 passed**
  - G-off gate 양성 2개: 기준 자신, 그리고 같은 source로 따로 학습한 TCX BASE s42. 음성 5개: 행 변조, 행 추가, 다른 seed, sidecar, header.
  - args 양성 2개, 음성 9개
  - log 양성 2개(w1 = 1 허용 포함), 음성 6개(gmech 5개: w1 < .5, txt NaN, changed 전부 0, changed > 1, train = 0이고 val > 0; goff 1개: codon_mix 열이 있음)
  - 생성기 검사 통과, 그리고 고친 명령 검출
  - w10 양성 1개, 음성 4개
  - runner 사본(stub: 학습, SR, harness, nvidia-smi, df)
    - 성공 경로
    - G-off gate 실패 → 15, 추출 안 함
    - cell 실패 → 10, gate 안 읽음
    - run check 실패 → 11
    - 추출 실패 → 16, harness 안 부름
    - harness 실패 → 17
    - PIN 내용 변경 → 12, PIN 다시 쓰기 → 12
    - df rc 1 → 6
    - preflight 거부 9종
  - 정적 timeout 검사
- mutant run2: {MUT}(조건 하나씩을 통째로 끈 사본, 사본 밖 basetemp, 디스크 하한)
  - run1은 디스크 사고로 결과 없이 끝났다(아래).
- 생성기 `gen_t2ct.py --check` 116/116
- manifest complete

## 7. 사고와 한계 (보존)
- **디스크 가득 참(15:11–15:55 KST)**: `INCIDENT_disk_full_20261129.txt` 41441ce0.
  - 원인: mutant run1의 basetemp가 사본 안에 있었고, 생성기 테스트가 자기 디렉터리를 복사해 basetemp를 반복 복사했다. 105 GB가 됐고, `/`가 100%(12 MB)였다.
  - 조치: scratch 사본만 지웠다.
  - 수정: 테스트는 필요한 파일만 복사한다. battery는 basetemp를 사본 밖에 두고, 실행마다 지우며, 시작 40 GiB / 실행 30 GiB 하한을 둔다.
  - 그 시간 다른 세션의 쓰기가 실패했는지는 내가 확인할 수 없었다.
- **`/data` I/O error(16:03 KST)**: 공유 launcher를 읽지 못한다. gate 도구는 `/data`에 의존하지 않는다. 실행 전에 상태를 다시 확인한다.
- harness는 실제 checkpoint 없이는 끝까지 시험할 수 없다. 구성 요소(w10, 비교 규칙, I/O 형식)만 가짜로 시험했다. 실제 checkpoint에서의 첫 검증이 이 gate 1이다.
- default-off 증거와 G-off의 범위는 이 한 경로다. 과학적 효과는 아직 검증하지 않았다. scientific_goal_met=false.
