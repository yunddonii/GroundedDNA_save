# T2CT gate-1 실행 패키지 — G-off + G-mech (Flickr CPD s42, epoch 0–4) (2026-11-29 17:2x KST, 최종 제출, 실행 전)

**요청.** 이 패키지에 대한 감독 기술 확인과 launcher 결정, 그리고 gate 1 한 번에 대한 소진형 허가 발행을 요청한다.
- 지금까지 학습·추출·채점·실데이터 forward는 하지 않았다. 실데이터 파일은 hash 계산과 테스트 fixture 복사(읽기만)에만 썼다.
- WIP 판(`T2CT_GATE1_PACKAGE_20261129_wip_6fe19f27.md`)은 보존했다.

**근거**
- PREREGISTRATION_T2CT.md 74d5679a
- AMEND1 05b334da
- AMEND2 981f9ba3: G-nest의 새 key 규칙. gate 1에는 영향이 없다. 감독 68의 지적으로 원문을 정정했고, 원문은 `pre_68_review/`에 보존했다.
- 감독 지시: 7c(준비), ea(사전 수정 5개), 68(마무리), 23(실행기 확인)
- shared tree는 T2CT 적용 상태다(POST_APPLY ad63f3eb). 적용 1회는 소진됐고 다시 적용하지 않는다.

**PIN.** `stageT2CT/PINS_T2CT_GATE1.txt` **6bf31c6defc8ddd4cccdeafdff016abc998d4a0718fe572e86dad025b129dcc7**, 203줄, `sha256sum -c` rc 0(17:18).
- 학습·추출 source(재계산), Flickr 명령과 기준, 11-24 참조 run, TCX BASE args, Flickr cache(visual_tokens 배열 제외), CLIP snapshot, 이 패키지의 도구·테스트·명령 29개·manifest 3개·사전 등록 3개·실행기·사고 기록을 담았다.

## 1. 실행 명령과 launcher (결정 요청)
- **`/data`는 여전히 Input/output error다**(16:03 KST부터, 17:18에 다시 확인). 원래 launcher `/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh`는 읽을 수 없고, 그 identity도 지금 확인할 수 없다.
- **제안: 로컬 실행기 v2** `stageT2CT/tmux_local_run.sh`(ada5d874, PIN 포함)
  - 같은 기록 형식을 쓴다(.cmd / .log / .status, 소문자 rc=).
  - 명령 파일은 임시 파일에 쓰고 내용을 재확인하며, 배타 link가 성공한 뒤에야 tmux를 부른다.
  - 테스트 6 passed. 실행기 mutant 3/3을 검출했고, 지적된 쓰기 실패 결함은 v1에서 실제로 재현됐다.
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh t2ct_gate1_20261129 \
  timeout --kill-after=120 21600 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/run_t2ct_gate1.sh "<G_OFF> <G_MECH>"
```
- **대안**: 실행 시점에 `/data`가 복구돼 있으면 원래 launcher를 쓴다. 이때 launcher identity를 그 시점에 다시 확인해 기록하고, 같은 바깥 상한(`timeout --kill-after=120 21600`)을 둔다.
- 어느 launcher를 쓸지는 감독이 정한다.
- 출력
  - `stageT2CT/out/gate1/`: 기록, gate JSON, SR npz·dump, harness JSON, GATE1_OK.json
  - run dir 2개: `/home/yschoi/GroundedDNA/result/<date>+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDT2{OFF,MECH}_N4_s42+bs+64+e+60+proj_lr+0.001`
  - tmux 기록: `stageV8/r7_checks/tmux/t2ct_gate1_20261129.{cmd,log,status}`
- GPU: 실행 직전 `nvidia-smi`로 비어 있는 GPU 2개를 고른다. 2개가 유효하고 서로 다르며 유휴인지는 runner가 다시 검사한다.

## 2. 단계, 시간·공간 상한 (실제 runner b6a9b710과 같음)
| 단계 | 내용 | 시간 상한 |
|---|---|---|
| preflight | out/gate1 없음; PIN verify; `gen_t2ct.py --check`(116/116); 11-24 기준 파일과 TCX BASE args 존재; 두 run dir 없음; /home ≥ 20000 MiB(df 종료 코드를 직접 검사); GPU 유효·서로 다름·유휴(조회 실패도 실패) | gen 600 s, PIN 1800 s, df 60 s |
| cells | **G-off**: CPD(Flickr, s42) epoch 0–4, flag 생략. **G-mech**: 같은 명령 + `--codon_input_mix top2_weighted`. 병렬로 돌리고 GPU를 하나씩 쓴다 | 각 3600 s (+60) |
| run checks | `check_t2ct.py run` goff / gmech | 각 900 s |
| G-off gate | `check_t2ct.py goff`(prefix nest gate) | 900 s |
| SR 추출 | `stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py`(G-mech e004, CPU 8 thread, `POSTBIO_DUMP`) | 3600 s (+60) |
| harness | `gmech_harness.py` | 3600 s (+60) |
| caps | run dir 각 ≤ 2 GiB, out/gate1 ≤ 1 GiB. 측정에 실패해도 실패다 | du 각 600 s |
| PIN after | 시작 PIN 사본·sha와 정식 PIN이 같은지 먼저 보고, 그다음 내용을 verify한다 | 1800 s |
| record | `GATE1_OK.json`. 시작 PIN sha를 결속한다 | 300 s |

- 최악의 경우 합계는 약 5.6시간이고, 바깥 상한은 21600 s(+120 kill)다.
- 예상 소요는 10–15분이다. TCX smoke의 Flickr 15 epoch 실측 423 s와 run 291 MB를 근거로 한 환산이며 측정값이 아니다.
- 디스크는 /home ≥ 20000 MiB 하한을 두고, 출력 상한은 위와 같다. 지금 여유는 109 GB다.
- 한 번만 실행한다. 첫 실패에서 멈추고, 재시도·덮어쓰기·삭제는 없다.
- rc: 2 usage, 3 pins, 4 출력이나 run dir 존재, 5 construction / reference, 6 disk, 7 GPU, 10 cell, 11 run checks, 12 PIN 변경, 13 cap, 15 G-off gate, 16 SR 추출, 17 harness, 18 record

## 3. 판정 항목
- **run checks**
  - args(AMEND1 F2)
    - 11-24 기준 key가 빠지면 안 된다.
    - 공유 key 가운데 경로·date·tag·stop 말고는 값이 같아야 한다(seed는 예외에 넣지 않는다).
    - random_seed 42, val_split_seed 42가 기준과 같아야 하고, stop은 4다.
    - 새 key는 정확히 TCX BASE의 D-a/D-b 기본값 6개(값 고정)와 codon_input_mix(goff top1 / gmech top2_weighted)다.
  - log
    - epoch 0–4가 있고, 기준의 train_* 열이 모두 유한하다.
    - G-off에는 codon_mix 열이 없어야 한다.
    - G-mech
      - 32개 열이 있어야 한다.
      - train img·train txt·val img가 유한하다.
      - w1은 [.5, 1], changed는 [0, 1]이다.
      - **train img changed > 0인 slot이 하나 이상** 있어야 한다(val은 세지 않고 진단으로만 남긴다).
- **G-off gate**: TCX nest gate N1/N3/N4/N5를 그대로 쓰고 N2만 고쳤다.
  - header가 같다.
  - 기준은 0–4로 시작하고, 새 run은 정확히 0–4행이다.
  - 모든 열이 문자열로 같다.
  - e004가 `check_equal`이다.
  - sidecar가 맞다.
  - 범위: 이 한 경로의 동일성이다.
- **G-mech harness**
  - F1–F4: args.txt / config.pt / 추출 loader / trainer parser에서 model·quantizer flag가 모두 top2_weighted / True다.
  - F5: key가 없는 실제 과거 args.txt를 읽으면 top1 / False다.
  - R rows: query·gallery 행이 SR npz와 같다.
  - R raw↔raw: 복원한 e004의 CPU mid-eval식 encoding이 SR 추출의 dump raw와 모든 행·base에서 같다. 원래 GPU 학습 trace와 대조한 것은 아니다.
  - B BIOG↔BIOG: `batch_global_first(raw)`가 SR q_dna / g_dna와 같다.
  - W w = (1, 0)(logit 층위, `w10_items`)
    - logits가 유한하다(top-1 token은 두 model 모두, 혼합 token, 그 차이).
    - 두 model의 logits가 비트 단위로 같다.
    - argmax가 top1 model의 raw와 같고, 혼합 token logits의 argmax가 top2 model의 raw와 같다.
    - global slot은 두 model에서 같다.
  - D 관측: n, slot별 평균 w1, top-1 대비 바뀐 비율을 기록한다. w1은 유한하고 [.5, 1]이다. 이것은 보고값이다.
  - I / I2: harness와 SR 추출이 import한 모든 source가 PIN에 같은 sha로 있다. SR sidecar의 checkpoint가 이 e004이고 epoch 4, BIOG다.

## 4. 검증 결과 (CPU, 실데이터 forward 없음)
| 검증 | 결과 | 기록 |
|---|---|---|
| gate-1 테스트 | **46 passed**(보충 battery의 baseline, 최종 파일 74201bbb) | `mutants_gate1_supp.json` 0553e119 |
| 로컬 실행기 테스트 | **6 passed**(c9b7e78b). 같은 테스트로 v1에서는 2개 실패(결함 재현) | 같은 파일 |
| mutant run1 | 결과 없음. 15:11 시작, 디스크 사고로 끝났고 baseline이 디스크 가득 참 상태에서 실패했다. **pass로 세지 않는다** | `INCIDENT_disk_full_20261129.txt` 41441ce0 |
| mutant run2 | **23/25**(baseline 45 passed). 입력: check c5ad546c, harness 4bef5a1b, runner b6a9b710, battery 8602d37c, 테스트는 그 시점 45개 판 | `mutants_gate1_run2.json` 987d0fd1, status rc=1(16:04:52–17:06:08) |
| ↳ 미검출 1: "seed re-allowed" | seed는 두 겹으로 막혀 있다(공유 key 예외에서 제외, 값 검사). 기대값이 모두 42로 고정돼 있어 이 mutant는 등가다. 원래 결과를 보존한다 | 보충에서 두 겹 동시 끄기 → 검출 |
| ↳ 미검출 2: "runner ignores extraction rc" | 실제 빈틈이었다. 실패한 추출이 출력을 남기지 않으면 뒤의 존재 검사가 대신 멈추므로, 테스트가 rc 검사를 따로 시험하지 못했다 | 새 테스트(rc 1 + 출력 존재 → 16, harness 안 부름)로 보충에서 검출. 새 테스트는 그 mutant 사본에서 실제로 실패함을 확인 |
| mutant 보충 | **6/6**(seed 조건 전체, 추출 rc, 추출 guard 전체, 실행기 3개) | `mutants_gate1_supp.json`, status rc=0(17:08:05–17:18:06) |
| 생성기 | `gen_t2ct.py --check` 116/116 | |
| import closure(정적, model·data 없음) | **28개 import, 미pin 0, sha 불일치 0** | `IMPORT_CLOSURE_gate1_20261129.json` aca8a2ab |
| manifest | G-nest v2 bcaa8001(complete, 누락 0, 주석을 정리한 builder로 바이트 단위 재현), G-reuse 18f533c4(complete) | |
| mutant 실행 중 디스크 | run2 최저 104 GiB, 보충 최저 104 GiB(사본 밖 basetemp, 실행마다 삭제, 하한 검사) | |

## 5. 감독 지적 반영
- **ea 5개**(G1-TRAIN-POSITIVE / FINITE-HEAD / START-PIN / DF-STATUS / TIME-BOUND): 수용하고 반영했다.
  - 수정 전 판은 `pre_ea_review/`에 있다(check c57a6074, harness bbb5530c, runner 51c800fe, test 4e9c0fc4, builder v1 222a285f). diff도 함께 두었다.
  - 각각의 테스트와 mutant는 위 표와 같다.
- **68**
  - G1-LOCAL-CMD-WRITE: 수용하고 v2로 고쳤다. v1 a97b3b13은 보존했다.
  - AMEND2 문구: 수용하고 정정했다. 원문 37533baa는 보존했다.
  - builder 주석: 정리했고, 출력이 바이트 단위로 같음을 확인했다.
  - run1을 pass로 세지 않는다.
  - 다른 세션의 쓰기 무결성은 주장하지 않는다.
- **23**: run2의 미검출 결과를 보존한다(23/25이며, 25/25로 보고하지 않는다).
- **반론은 없다.** 한 가지만 덧붙인다. run2의 "seed re-allowed"는 실제 빈틈이 아니라 등가 mutant라고 판단한다. 근거: 기준 seed와 기대 seed가 같은 값(42)이라, seed가 다르면 언제나 값 검사가 먼저 걸린다.

## 6. 후속 G-nest / G-reuse 참조 (gate 1에서는 읽지 않음)
- G-nest: `manifests/GNEST_REF_MANIFEST_v2.json` bcaa8001
  - CUR-B 9개 × 과거 CURRENT 9개 기준, P까지 log·checkpoint와 sidecar sha
  - entry별 정확한 새 key와 값(COCO 25, NUS·Flickr 33)
  - seed 기대값
  - 기본값 key가 궤적에 영향이 없다는 것은 가설이다. 실제 판정은 N1–N5 비교가 한다.
- G-reuse: `manifests/GREUSE_MANIFEST.json` 18f533c4
  - TCX BASE N59 9개와 TCX 채점 SR code(새 top1 추출기가 비트 단위로 재현해야 할 출력)
- 참조가 없거나 맞지 않으면 그 비교를 멈춘다. 대체 baseline이나 추가 학습은 없다.
- 27 cell 명령은 생성기 검사를 통과했다. 실행은 별도 패키지에서 한다.

## 7. 보고 정정과 한계
- **APREG1–3**: `suite_applied_20261129/REGRESSION_SUMMARY_20261129_AMEND1.md` 3af3b24b. 원본 7683cf2d는 보존했다.
  - 사본에서만 실패한 22개의 테스트별 직접 원인을 적었다(e2e는 `.git` 부재로 `git archive HEAD`가 rc 128).
  - suite30_db는 역사적 비교라는 한계를 적었다.
  - 시작 시각은 14:21:51이다.
- **디스크 사고**(15:11–15:55)
  - 내 battery의 basetemp가 사본 안에 있었고, 생성기 테스트가 자기 디렉터리를 복사해 105 GB가 됐다. `/`가 100%였다.
  - scratch 사본만 지웠고, 원인을 고쳤다.
  - 그 시간 다른 세션의 쓰기가 실패했는지는 확인할 수 없었다.
- **`/data` I/O error**: §1과 같다. gate 도구와 PIN 원천은 `/data`를 참조하지 않는다.
- **harness의 첫 실제 검증은 이 gate 1이다.** 구성 요소는 가짜로만 시험했다.
- G-off의 범위는 한 경로의 동일성이다. 과학적 효과는 검증되지 않았다. scientific_goal_met=false.
