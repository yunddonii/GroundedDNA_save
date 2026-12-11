# T2CT CUR-B 9 + G-nest v2 실행 패키지 (2026-11-29 20:57:30 KST, 최종 제출, 실행 전)

**요청.** 이 패키지에 대한 감독 기술 확인과, **CUR-B 9 cell + G-nest v2 한 번**에 대한 소진형 허가를 요청한다.
- 범위 밖: CUR-T2 9, CPD-T2 9, G-reuse, T2·G-reuse 채점, e059(L) 읽기, 다른 seed·dataset·endpoint, 재시도, source 재적용. CUR-T2는 CUR-B/G-nest가 완전히 확인된 뒤 별도 패키지로만 낸다. 자동 실행은 없다.
- 이 패키지를 준비하며 학습·추출·채점·실데이터 forward는 하지 않았다. 실데이터 파일은 hash 계산(G-nest preflight 개발 실행 1회, PIN)과 test fixture 복사(읽기만)에만 썼다.

**근거**
- PREREGISTRATION_T2CT.md 74d5679a, AMEND1 05b334da(F2: seed = s, val split seed = 42), AMEND2 981f9ba3(G2: entry별 새 key 집합과 값)
- `manifests/GNEST_REF_MANIFEST_v2.json` **bcaa8001278cf67a55844028324625697b50ab55cf55c88275aab6a7f58c8734**
- gate 1 완료(`out/gate1/GATE1_OK.json` 77bfb059, 감독 b2 종료 검토), shared tree = 적용 source(POST_APPLY ad63f3eb)
- 감독 지시: b2(준비 지시, 18:20), 4e(CURB-ENTRY-ERROR-REPORT), 55(CURB-PIN-VERIFY-EXIT), 1b(PIN 수정 수용), a2(CURB-DF-STATUS-TEST), 0d(df 보강 종결, CURB-GPU-QUERY-TIMEOUT-EVIDENCE)

**PIN.** `stageT2CT/PINS_T2CT_CURB.txt` **65db5c15fbafc2f298b3e974a03b8b99a971dcf03b0d47153f616e4636367734**, 392줄. builder 2325f665(PINS_OK, 20:54:46)로 만들었고, 내가 따로 `sha256sum -c`를 돌려 rc 0을 확인했다(20:55:31).
- gate-1 PIN의 .py 전체(지금도 verify 됨, 다시 hash)
- gate-1 증거(GATE1_OK, 시작 PIN 사본, tmux 기록 3개, gate-1 PIN, POST_APPLY)
- 명령 21개(CURRENT 9, XB 9, CPD 3)와 stageT2CT/cmds 29개, manifest 3개
- manifest v2가 나열한 기준 파일 105개와 새 key 출처 9개: 105/105가 manifest sha와 같다
- COCO·NUS·Flickr cache(visual_tokens 배열 제외)와 CLIP snapshot
- 이 패키지의 도구·test·battery·보강 기록, 수정 전 보존 파일(pre_4e / pre_55 / pre_0d), battery·보강 검사의 tmux 기록
- 넣지 않은 것: visual_tokens 배열 0개, `/data` 경로 0개, `dataset/*/setting1` split 파일 0개

## 1. cell과 결속
| 조합 | tag | 명령 파일 sha256(앞 16자) | 기준(과거 CURRENT) | P |
|---|---|---|---|---|
| COCO s42 | td1_coco_V6c1fK64apG0PSLT10W15CURB_N59_s42 | 3f9e09b62a34afef | 261031+mscoco_…_N44_s42 | e044 |
| COCO s43 | td1_coco_V6c1fK64apG0PSLT10W15CURB_N59_s43 | c73b5a8704e1272e | 261031+mscoco_…_N44_s43 | e044 |
| COCO s44 | td1_coco_V6c1fK64apG0PSLT10W15CURB_N59_s44 | 9ecb0436f3c5c73e | 261031+mscoco_…_N44_s44 | e044 |
| NUS s42 | td1_nus_V6fK64apG0PSCURB_N59_s42 | 2ad734382d4fd15b | 261022+nuswide_…_N9_s42 | e009 |
| NUS s43 | td1_nus_V6fK64apG0PSCURB_N59_s43 | 79a8361109821d2c | 261022+nuswide_…_N9_s43 | e009 |
| NUS s44 | td1_nus_V6fK64apG0PSCURB_N59_s44 | 4244822ec5bdd192 | 261022+nuswide_…_N9_s44 | e009 |
| Flickr s42 | td1_flickr_V6fK64apG0PSCURB_N59_s42 | b92e3327c9593cd3 | 261022+flickr25k_…_N9_s42 | e009 |
| Flickr s43 | td1_flickr_V6fK64apG0PSCURB_N59_s43 | 0d2c3ee046f0d75d | 261022+flickr25k_…_N9_s43 | e009 |
| Flickr s44 | td1_flickr_V6fK64apG0PSCURB_N59_s44 | 666e566648b19f1b | 261022+flickr25k_…_N9_s44 | e009 |

- 명령: CURRENT recipe 그대로. tag와 stop만 다르다(`gen_t2ct.py --check` 116/116이 CURB = CURRENT except tag and stop을 검사).
  - top1 기본값(`--codon_input_mix` 토큰 없음), `--routing_plan_detach_pool` 없음.
  - `--stop_after_epoch 59`, `--epoch 60`, `--lr_schedule_horizon 60`, Sinkhorn horizon COCO 45 / NUS 10 / Flickr 10(위 9개 파일에서 확인).
- endpoint: P = COCO e044 / NUS e009 / Flickr e009, L = e059. best epoch 선택은 없다. 이 패키지는 P까지의 G-nest만 판정한다. L은 읽지 않는다.
- 결속
  - 9개 명령 파일, manifest v2, 9개 기준의 모든 파일(args.txt, log.csv, config.pt, e004..eP checkpoint와 sidecar = 105개)과 새 key 출처 XB args.txt 9개가 PIN에 있다.
  - runner는 manifest bytes를 bcaa8001로 고정하고(`MAN_SHA`), 첫 dispatch 전에 기준 전체를 다시 hash한다(§3 preflight).
  - runner의 9개 tag = manifest의 curb_tag 9개인지 preflight에서 검사한다.

## 2. 실행 명령과 launcher
- launcher는 검토된 로컬 wrapper v2(`stageT2CT/tmux_local_run.sh` ada5d874)다. `/data`로 자동 전환하지 않는다(runner에 `/data` 경로와 tmux_run.sh 호출이 없음을 test가 검사).
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh t2ct_curb_20261129 \
  timeout --kill-after=120 28800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/run_t2ct_curb.sh "<G0> <G1> <G2> <G3> <G4> <G5>"
```
- GPU: 실행 직전 `nvidia-smi`로 유휴 GPU 6개를 고른다. runner가 유효·서로 다름·유휴(조회 실패도 실패)를 다시 검사하고, index와 UUID를 `out/curb/gpu_map.tsv`에 남긴다.
- canonical 기록: `stageV8/r7_checks/tmux/t2ct_curb_20261129.{cmd,log,status}`(status는 소문자 rc=).

## 3. 단계와 시간 상한 (runner df02df0b와 같음)
| 단계 | 내용 | 시간 상한 |
|---|---|---|
| preflight 1 | out/curb 없음; PIN verify; `gen_t2ct.py --check` | PIN 1800 s, gen 600 s |
| preflight 2 (gate-1 증거, 적용 source) | GATE1_OK.json bytes = 77bfb059.., pass true, start PIN = PIN = 6bf31c6d..; gate-1 tmux status bytes = 4f33cbd8.., `rc=0`; POST_APPLY bytes = ad63f3eb.., 그 4줄이 shared tree에서 verify | 각 120 s |
| preflight 3 (G-nest 기준 전체) | out/curb 생성, PIN 시작 사본; `check_t2ct_gnest.py preflight`: manifest bytes = bcaa8001.., version 2, complete, 정확히 9 entry, P 44/9/9, seed 기대값, codon_input_mix top1 기대, **기준 파일 105개 + 새 key 출처 9개를 모두 다시 hash**. 하나라도 없거나 다르면 rc 9, cell 0개 | 1800 s |
| preflight 4 | runner 9 tag = manifest curb_tag; 9개 명령의 절대 경로 인자가 `/data`로 풀리지 않음; 9개 run dir 없음(main + worktree result/); /home ≥ 38432 MiB(= 20000 + 9 × 2048, df 종료 코드 직접 검사); GPU 6개 유효·서로 다름·유휴 | 120 s, df 60 s, nvidia-smi 각 60 s |
| cells | 6 queue 병렬, GPU당 하나: Q0–Q2 = COCO s42/43/44(G0–G2); Q3–Q5 = NUS s → Flickr s(s = 42/43/44, G3–G5). 각 cell의 rc, GPU index + UUID, 시작·끝·초를 `timings.tsv`에 기록 | COCO 7200 s, NUS 7200 s, Flickr 3600 s(각 +60 kill) |
| run dir | tag마다 정확히 하나 | — |
| G-nest gate | `check_t2ct_gnest.py gate`: 9 entry 모두 평가, entry별 PASS / NOT ESTABLISHED와 실패 항목 전부 보존 | 3600 s |
| caps | run dir 각 ≤ 2 GiB, out/curb ≤ 1 GiB(측정 실패도 실패) | du 각 300 s |
| PIN after | 정식 PIN = 시작 사본 = 시작 sha를 먼저 보고, 그다음 내용 verify | 1800 s |
| record | `CURB_OK.json`(아래 §8) | 300 s |

- **실패 정책(실제 동작).** 실패는 queue별로 멈춘다. 그 queue의 다음 cell은 시작하지 않고 `not_started.txt`에 남긴다. 다른 queue는 계속 간다(이미 시작한 cell을 죽이지 않는다). 자기 NUS가 성공한 queue는 그 Flickr를 시작한다. 모든 queue를 기다린 뒤 하나라도 rc ≠ 0이면 **rc 10, gate를 읽지 않고 완료 기록도 만들지 않는다**(log, timings, run dir은 그대로 둔다). 전역 강제 취소는 없다.
- G-nest가 실패하면(entry 하나라도 NOT ESTABLISHED) 크기와 PIN을 증거로 남긴 뒤 rc 15로 끝나고 `CURB_OK.json`은 없다.
- 한 번만 실행한다(out/curb가 있으면 거부). 재시도·덮어쓰기·삭제는 없다. preflight에서 멈춰도 out/curb는 남고, 다시 실행하려면 새 허가가 필요하다.
- rc: 2 usage, 3 pins, 4 출력이나 run dir 존재, 5 construction / tag·경로 검사, 6 disk, 7 GPU, 8 gate-1 증거 또는 적용 source, 9 G-nest preflight(기준 누락·변경), 10 cell, 11 run dir 수, 12 PIN 변경, 13 cap, 15 G-nest gate(NOT ESTABLISHED), 18 record

## 4. 시간·공간 추정과 근거
- 근거: 11-28 TCX BASE N59(같은 6-cell 동시 부하, GPU당 하나) 실측. COCO 3306 / 3392 / 3548 s, NUS 3568 / 3613 / 3614 s, Flickr 1730 / 1747 / 1786 s. run 크기 815,144,557–815,145,229 B(e004–e059 checkpoint 12개 포함).
  - CUR-B는 CPD flag 하나만 없는 같은 길이(stop 59)라 같은 규모로 본다. 측정이 아니라 환산이다.
- 예상 wall: max(COCO ≈ 3.5 ks, NUS + Flickr ≈ 3.6 + 1.8 = 5.4 ks) ≈ 1.5 h, preflight·gate·PIN 포함 약 1.6 h.
- cell timeout은 실측 최대의 약 2배다(COCO 7200 / 3548 = 2.03배, NUS 7200 / 3614 = 1.99배, Flickr 3600 / 1786 = 2.02배).
- 최악 합계 약 6.9 h(preflight ≈ 1.4 h, cells 10920 s, gate 3600 s, du 10 × 300 s, PIN 1800 s, record 300 s), 바깥 상한 28800 s(+120 kill).
- 디스크: 9 × 약 815 MB ≈ 7.3 GB 예상. 하한 38432 MiB는 run cap 2 GiB × 9 + 20000 MiB 여유다. 지금 /home 여유는 109 GB다(20:56). GPU 6개는 20:56에 모두 유휴(11 MiB)였고, 실행 직전에 다시 고른다.
- 동시성: GPU 6개, GPU당 학습 프로세스 하나. NUS와 Flickr는 같은 GPU에서 순차다(test가 시작 시각 ≥ 앞 cell의 끝 시각을 검사).

## 5. G-nest v2 판정 (entry별, AMEND1 F2 + AMEND2 G2)
- 기준 파일이 아직 manifest sha와 같다(gate 시점에 다시 hash).
- runner rc 0; main result/에 run dir 정확히 하나, worktree result/에는 없음; cell log에 round-7 route 줄, Traceback 없음.
- args
  - 기준 key가 빠지지 않는다.
  - 공유 key는 save_result_path / save_log_path / save_model_state_path / date / tag / stop_after_epoch 말고 모두 같다(seed 포함).
  - random_seed = s, val_split_seed = 42(두 파일 모두).
  - 새 key = **정확히 그 entry의 expected_new_keys 집합(COCO 25, NUS·Flickr 33)이고 값도 정확히 같다.** gate 1의 '6 + 1' 규칙은 쓰지 않는다(test `gate1_six_plus_one_rule`가 그 규칙으로 만든 args를 거부함을 확인).
  - stop_after_epoch = 59, tag 줄이 CUR-B tag.
- log: epoch 0..59가 순서대로 있고, 기준의 train_* 열이 모든 행에서 유한하다.
- TCX nest gate N1–N5(`stageTCX/nest_gate.gate` 그대로)를 P까지: header 같음, 기준 행 = 0..P, 새 run 0..P 행이 문자열로 같음, e004..eP checkpoint `check_equal`, 새 checkpoint = 자기 sidecar sha. **e059 동일성 조건은 넣지 않았다.**
- **예외 계약(감독 4e).** 단계(reference / runner rc / run dirs / cell log / args / log / nest) 안의 파일·판정 오류는 `<단계>: evaluated without an exception` 실패 항목이 되고, info.errors에 단계·예외 종류·메시지·파일을 남긴다. 그 entry는 NOT ESTABLISHED이고 다른 단계와 entry는 계속 평가한다. 단계 밖 오류는 entry 단위로 같은 방식으로 잡는다. 읽을 수 없는 manifest는 manifest 실패다. 오류는 무시하지 않으며, 하나라도 있으면 pass false·exit 1이다.
- 한 entry가 NOT ESTABLISHED이면 **그 CURRENT 비교의 P와 L을 모두 NOT ESTABLISHED**로 둔다. 대체 baseline, 추가 cell, 기준 수정, CUR-T2 자동 실행은 없다.

## 6. 검증 결과 (CPU, 실데이터 forward 없음)
| 검증 | 결과 | 기록 |
|---|---|---|
| CUR-B test(`tests/test_t2ct_curb.py` 701f930b) | **96 passed**(battery run 2의 baseline, 323.31 s) | `mutants_curb_run2.json` 1fb0735c |
| 수정 전 checker(01ea3238)에 새 오류 경로 test를 건 red | 10 failed / 1 passed(합성 양성) | `pre_4e_review/red_new_tests_on_01ea3238_20261129.txt` aa446d91 |
| battery run 1 | **결과 없음.** 18:47:40 시작, 수정 전 파일이 대상이라 내가 baseline 도중 멈췄다. status rc=1(18:49:10)과 "baseline must pass"는 내가 멈춘 결과이고(내 진술), mutant는 하나도 돌지 않았다 | tmux `t2ct_curb_mutants_run1_20261129`, `pre_4e_review/battery_run1_stopped_by_me_20261129.log` |
| battery run 2(battery 267cc39e, runner df02df0b, checker e678fc24, test 701f930b) | **60/62 검출.** status rc=1(18:58:13–20:50:39, 6746 s). 미검출이 하나라도 있으면 rc 1을 내도록 만든 설계대로 정상 종료했고, 실행 자체의 오류는 없다 | `mutants_curb_run2.json` 1fb0735c, tmux `t2ct_curb_mutants_run2_20261129` |
| ↳ 미검출 1: "df status ignored" | **검증 공백**이다(등가 아님). 본 rig의 df stub이 항상 rc 0이었다. runner는 바꾸지 않았다 | 아래 보강 df로 검출 |
| ↳ 미검출 2: "GPU query without timeout" | **검증 공백**이다(등가 아님). 정적 검사가 :63 UUID 조회의 timeout에 가려졌다. runner는 바꾸지 않았다 | 아래 보강 GPU로 검출 |
| 보강 df(감독 a2; `tests/test_t2ct_curb_supp_df.py` a9a9a9d4, `run_curb_supp_df.py` 7cd10c2b, 독립 복사본) | 충분한 숫자 + rc 9 → runner rc 6, 'df failed (rc 9)', 학습기 호출 0, CURB_OK 없음. 같은 숫자 + rc 0 → rc 0(양성). baseline 2 passed. df 상태 줄만 지운 mutant는 1 failed / 1 passed로 지정 test의 assertion 실패 → **검출** | `supp_df_curb_20261129.json` 6ef3aceb, tmux `t2ct_curb_supp_df_20261129` rc 0(20:19:04–20:19:48) |
| 보강 GPU v1(감독 0d; `tests/test_t2ct_curb_supp_gpu.py` db0be85b) | 가짜 timeout이 compute-apps 조회에만 124를 돌려준다 → 원본은 'timeout 60' trace, rc 7, 'GPU query failed', 학습기·run dir·CURB_OK 없음. 양성 대조는 rc 0. mutant(치환 1회)는 지정 assertion 'TRACE: …'로 실패했지만 양성 대조도 함께 실패해(2 failed), v1의 "정확히 1 failed" 조건 때문에 **detected false, rc 1**. 내 기대값 선언이 틀렸다 | `supp_gpu_curb_20261129.json` 2769043b, tmux `t2ct_curb_supp_gpu_20261129` rc 1, v1 판정기 `pre_0d_review/run_curb_supp_gpu_v1_09fc2129.py` |
| 보강 GPU v2(판정기 a83b436e) | v1에서 관측한 출력으로 기대 실패 집합 = {지정 test, 양성 대조}를 선언했다. baseline 2 passed. mutant는 FAILED 집합이 정확히 그 둘이고, 지정 assertion이 보이며, error나 timeout이 없다 → **검출, pass** | `supp_gpu_curb_20261129_v2.json` 1925829d, tmux `t2ct_curb_supp_gpu_v2_20261129` rc 0(20:52:56–20:53:43) |
| PIN builder(감독 55; 2325f665, test 33fb02c6) | 5 passed: 정상 발행, 해시 뒤 검증만 실패 → nonzero·PINS_OK 없음·PIN/tmp 없음, 기존 PIN 거부, gate-1 PIN 깨짐, 파일 누락. mutant 2/2. v1(87a3539a)은 같은 fixture에서 rc 0으로 PIN을 발행했다(red) | `pre_55_review/` (red 59ae0991, mutants_pin_builder_2325f665_20261129.txt) |
| G-nest preflight(실제 manifest) | PASS. 개발 실행 1회는 18:2x(5.3 s)이고, 현재 checker로는 test `test_preflight_real_manifest_passes`가 run 2 baseline 안에서 통과했다 | |
| 생성기 | `gen_t2ct.py --check` 116/116, rc 0(20:56) | |
| import closure(정적, model·data 없음) | **28개 import, 미pin 0, sha 불일치 0.** entry `storage_entry_r7.py`와 그것이 쓰는 `stageCK/compact_save.py`도 PIN에 있다 | `IMPORT_CLOSURE_curb_20261129.json` 1483ce2d |
| PIN 대조 | run 2·보강 df·보강 GPU v2가 시험한 runner·checker·test의 sha가 모두 PIN 값과 같다 | |

- fixture 범위
  - checker 직접 예외 test(`tests/test_t2ct_curb.py:341–391`)와 실제 기준 양성·음성 대조는 실제 기준 파일(NUS s43 등)의 tmp 복사본을 쓴다.
  - runner 흐름과 runner 예외 fixture(`:703–721`), 보강 df·GPU는 합성 기준 9개, 가짜 학습기, 가짜 nvidia-smi/df/timeout을 쓴다.
  - 실제 GPU, 실제 결과 root, 실제 `out/`는 test가 건드리지 않는다.
- 전체 suite는 다시 돌리지 않았다(지시대로).


## 7. 감독 지시 반영
- **b2 준비 지시**: cell 정의(§1), 결속과 첫 dispatch 전 기준 전체 검증(§3 preflight 3), AMEND1·AMEND2를 적힌 대로(§5), 9쌍 N1–N5(§5), 기준 누락·불일치 시 그 비교의 P·L NOT ESTABLISHED(§5), run 배관(새 session·출력, PIN 시작 사본, gate-1 증거와 적용 source identity, cell별 rc·시간, GPU 대응, PIN 전후, 단계·전체 timeout, disk·동시성·출력 상한, 오류 보존·실패 전파: §3), launcher(§2), 자원·시간 추정(§4), fixture와 음성 대조(§6)를 모두 반영했다. 전체 suite는 다시 돌리지 않았다.
- **4e CURB-ENTRY-ERROR-REPORT**: 수용하고 고쳤다. 수정 전 판은 `pre_4e_review/`에 있다(checker 01ea3238, runner df02df0b(변경 없음), test 6eea6617, battery 6df567f5, PIN builder d7df2998). 실패 정책 문구와 checkpoint 범위(P까지)도 4e 문구대로 썼다.
- **55 CURB-PIN-VERIFY-EXIT**: 수용하고 고쳤다(임시 목록 검증 → 배타적 ln 발행 → PINS_OK). v1은 `pre_55_review/`에 있다. 감독 1b가 수정을 수용했다.
- **a2 CURB-DF-STATUS-TEST**, **0d CURB-GPU-QUERY-TIMEOUT-EVIDENCE**: run 2와 그 대상 파일은 바꾸지 않았다. 별도 test 파일과 독립 복사본으로 보강했다(§6). 원래 미검출 2건과 run 2의 rc 1은 그대로 남기고, 보강 증거는 따로 연결했다. 보강 GPU v1의 실패(내 기대값 선언 오류)도 보존했다.
- 반론은 없다.

## 8. 출력 목록 (이 범위 밖으로는 쓰지 않음)
- `stageT2CT/out/curb/`: PINS_at_start.txt, gnest_preflight.{json,log}, path_check.log, gpu_map.tsv, cells.txt, not_started.txt, timings.tsv, `<tag>.log` 9개, gnest_gate.{json,log}, sizes.tsv, CURB_OK.{json,log}
- run dir 9개: `/home/yschoi/GroundedDNA/result/<date>+{mscoco,nuswide,flickr25k}_setting1_<tag>+bs+64+e+60+proj_lr+0.001`(각 ≤ 2 GiB)
- tmux 기록: `stageV8/r7_checks/tmux/t2ct_curb_20261129.{cmd,log,status}`
- CURB_OK.json 내용: pass, entry별 status, PIN sha(정식·시작·사본), runner sha, manifest 경로·sha, gate-1 증거 sha 2개, POST_APPLY sha, preflight·gate JSON sha, timings 9행, GPU 대응 6행, run dir 9개, 크기 10행.

## 9. 한계와 위험
- **COCO 이미지 폴더는 `/data`로 링크돼 있고 `/data`는 I/O error다.** 학습은 feature cache 모드라 이미지를 열지 않는다(`dataloaders.py:1066` `skip_image_decode`, 행 대응은 경로 문자열 기반이고 파일에 접근하지 않음). 이것은 정적 근거다. `/data` I/O error 상태에서 COCO 학습을 실제로 돌린 적은 없다. 틀렸다면 COCO cell이 실패하고 rc 10, gate는 읽지 않는다. 명령 인자 중 `/data`로 풀리는 경로는 없다(preflight 4가 검사).
- dataset split 파일(`dataset/*/setting1/*.txt`)은 PIN에 넣지 않았다. test.txt를 hash하면 공식 label을 읽게 되기 때문이다.
- runner의 첫 실제 실행이 이 run이다. test는 가짜 학습기·합성 기준으로만 흐름을 시험했다. checker의 실제 기준 양성 대조는 실제 기준 파일의 복사본으로 만든 run(재현 run을 흉내 냄)이며, 실제 학습 결과가 아니다.
- G-nest 통과는 CUR-B가 P까지 과거 CURRENT를 재현한다는 기술 조건일 뿐이다. 과학적 효과는 판정하지 않는다. scientific_goal_met=false.

