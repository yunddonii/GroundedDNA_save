# CPDT 공식 단계 패키지 (2026-11-30, 실행 전)

감독에게 보내는 실행 검토 자료다. raw official 파일·저장 test 수치·배열·checkpoint는 첨부하지 않는다.

## 1. 지시와 고정 범위

- **사용자 원문.** 세션 직접 메시지, 12:22 무렵 KST. 앞 문장은 내 직전 답변을 인용한 것이다.
  > "CPD는 COCO 해석성이 CURRENT보다 낮고 공식 test도 없어서 후보에서 뺐습니다." -> 공식 테스트를 보고 다시 비교해줘.
- **CPD의 정의.** CURRENT refit 명령에 `--routing_plan_detach_pool` 하나만 더한다.
  - 대상은 3 데이터셋 × seed 42/43/44.
  - endpoint는 COCO `epoch_ckpt/e044`, NUS·Flickr `epoch_ckpt/e009`다. CURRENT 공식 code와 같은 endpoint다.
- **결과를 본 뒤 하지 않는 것.**
  - 모델·seed·epoch·투영을 고르지 않는다.
  - CURRENT와 CPD 중 어느 쪽을 쓸지는 사용자가 정한다.
  - 두 결과를 모두 보고하고, test 기반 선택이라는 한계를 함께 적는다.

## 2. refit 9 (training only)

- 사용자 직접 지시로 시작했다(감독 사전 확인 없음). T2CT 허가를 재사용하지 않았다.
- **명령.** `gen_cpdrf.py`가 만든다.
  - `--check` PASS 10/10. 원본 CURRENT 명령과 다른 것은 tag, storage route 4 토큰, flag 1개뿐이다.
  - 음성 대조로 토큰 하나를 더 넣으면 검출된다.
- **smoke.** 12:29:17–12:31:10, rc 0.
- **cell.** tmux `cpdrf_cells_20261130`, 12:32:25–13:12:52 KST, runner rc 0 (2427 s), `check_cpdrf.py cells` 9/9 PASS → `out/cells/cells_ok.json` 792e32bf. Cell 시간: NUS 9.9–10.3분, Flickr 4.5–4.7분, COCO 38.4–40.4분. 각 cell 검사: run dir 1개, rc 0, OFFICIAL TEST ISOLATED 줄, args(plan detach True, Gumbel False, siglip_cos, 5 slot, val .0, refit, stop, seed), epoch 0..stop, train 값 finite, final weights, endpoint 폴더. 실행 뒤에도 CURB PIN 392 항목 일치(source 불변).
- **source identity.** 7개 core 파일(model, loss, train, config, dataloaders, extraction, evaluation)이 지금 `PINS_T2CT_CURB.txt`와 sha 단위로 같다. 392 항목 전부 일치한다.
  - 그 PIN은 11-29 CUR-B 9 + G-nest에서 검증됐다. 그 run은 역사적 CURRENT COCO 0..44행·e004…e044, NUS·Flickr 0..9행·e004/e009를 비트 단위로 재현했다.
  - CPD는 TCX nest gate(11-28)에서 CPD base s42가 11-24 CPD와 주 endpoint까지 비트 동일했다.

## 3. 입력 경로 변경 (/data EIO)

- **읽을 수 없는 것 (11-30 12:2x 관측).**
  - v6prov source cache 세 데이터셋
  - MSCOCO 이미지(/data)
  - baseline 공식 code(`gdna_p4baseline`)
  - CURRENT COCO 공식 code와 refit checkpoint
- **새 도구 `remote_test_codes.py`.** `stageT/dense_test_codes.py`와 다른 곳은 세 군데다.
  - item은 setting1 목록에서 만든다. `DL.ImgRtvDataset`, 즉 source-cache 경로가 쓰던 같은 class의 `img_paths`/`img_labels`이고, 이 class는 decode하지 않는다.
  - 이미지는 `/home/yschoi/remote_data_ailab/<DS>/images/<같은 상대경로>`에서 연다. 저장되는 image_path 문자열은 원래 값 그대로다.
  - encode_report에 실제로 load된 project 파일 목록을 기록한다.
  - token·global 계산(`packed_features`), model load, `encode_split`, npz layout은 기존 함수 그대로다.
- **training 행 PC (공식 데이터 없음, 3/3 통과).** `pc/`에 있다. 대상은 TCX CPD base s42 validation run이다.

  | | PC1 (training 64행 vs /home dense cache) | PC2 (val mAP@R / unique) |
  |---|---|---|
  | COCO e044 | 경로·label 동일, residual·dense max abs 0, global max abs 2.4e-4 | 도구 = 기록, 차이 0 / 0 |
  | NUS e009 | 같음, global 4.9e-4 | 차이 0 / 0 |
  | Flickr e009 | 같음, global 4.9e-4 | 차이 0 / 0 |

## 4. 공식 단계 (`run_cpdt_official.sh all "G1 G2 G3"`, 한 번)

- **진입 gate.** 모든 phase 앞에서 같은 확인을 한다.
  - `cpdt_verify.py entry`: manifest sha가 맞는지 보고, 목록의 파일을 전부 다시 hash한다.
  - `PINS_CPDT.txt` 93개 verify.
  - 바로 앞 phase의 `<phase>_ok.json`이 있어야 한다.
- 출력은 exclusive로 만든다. 재시도는 없다.

| phase | 내용 | 출력 / 판정 |
|---|---|---|
| ctrl (공식) | CURRENT NUS·Flickr s42 refit e009를 새 경로로 다시 추출한다. query와 DB 각각 앞 2,100 / 2,000행 | `ctrl_ok.json`: 저장된 10-29 code와 비교. image_paths·labels 완전 동일, base/codebook 행 일치 ≥ .999(정확한 수 보고), report limit·runs 일치, resolved = expect |
| encode (공식) | CPD 9개. 데이터셋당 프로세스 1개가 3 seed를 한 번에 처리한다. COCO·NUS·Flickr를 GPU 3개에 나눈다. timeout 4 / 5 / 2 h | `encode_ok.json`: query+DB 둘 다 N = 5000/107218, 2100/193734, 2000/23000. base_indices [N,15] 0..3, codebook [N,5], 경로 유일, report runs = manifest, limit 0, items = dataset_len. load된 파일 전부가 PIN과 일치. npz sha를 결속 |
| score | `stageT/score_test_codes_gf.py --i_have_the_users_go`. CPD 9개와 CURRENT NUS·Flickr 저장 code 6개(npz 2개만 새 폴더로 복사, sha 확인) | `score_ok.json`: 전부 채점, policy global-first, 투영 실패 0. CURRENT 재채점값 = 11-09 기록(≤ 1e-6 / 1e-9) |
| compare | `stageT/terminal_compare.py`. ours_on = CPD, ours_off = CURRENT 사본(NUS·Flickr), baselines = 빈 목록 | 같은 이미지·label 검사, raw → GF 15-nt, mAP@5000, U/N, pair, scorer 교차검사 |
| table | `cpdt_table.py` | `CPDT_TABLE.md/json` |

- **채점 규칙.** 11-09와 같다.
  - raw base_indices에 GF 투영(`gf_batch_project_to_valid`, GC .40–.60, 연속 ≤ 3)을 적용해 15 nt를 만든다.
  - nucleotide Hamming으로 `apply_bio_projection.map_at_r`을 계산한다. R 5000, stable DB 순서로 tie를 처리한다.
  - `score_test_codes_gf`(`evaluation_siglip2.evaluation`)와 교차검사한다.
- **baseline.** 9개 × 3 seed의 code를 읽을 수 없어서, 11-09 저장 기록 `stageT/out/terminal_compare_<ds>.json`의 값을 쓴다. 같은 함수, 같은 공식 split으로 낸 값이다.
  - NUS·Flickr는 compare가 CPD와 CURRENT의 id·label 일치를 직접 검사한다.
  - COCO는 같은 setting1 목록과 N으로만 확인된다. 저장된 CURRENT COCO code가 EIO라 직접 대조할 수 없다.
- **표 도구 검증.** 저장 기록의 CURRENT 행을 CPD 자리에 넣은 입력에서 표가 11-09 기록(평균·SD·순위·U/N·pair)을 그대로 재현했다. 값은 여기에 적지 않는다.
- **저장 기록 입력 계약 (감독 6e 지적 2).** `cpdt_table.contract`가 표를 만들기 전에 확인한다.
  - 저장 기록: status complete, floor judged, R 5000, policy global_first, canonical_rule. 고정 9 method 이름 집합과 정확히 같아야 하고, 각 method는 seed 42/43/44가 한 번씩, status ok, code_len 15다. CURRENT ON은 3행이고 seed가 한 번씩, crosscheck ok다.
  - 새 compare: R·policy가 같아야 하고, ours_on 3행(seed 한 번씩, crosscheck ok, 15 nt), ours_off는 COCO 0행 / NUS·Flickr 3행, baselines 비어 있음.
  - NUS·Flickr의 CURRENT 재채점 mAP·U/N은 저장값과 같아야 한다(≤ 1e-6 / 1e-9).
  - dict 변환 전에 seed 중복을 거부한다.
  - 실제 저장 기록 3개에 대해 실행한 결과: `stored_contract_check.json` 13a4fd2d, 3/3 통과(9 method, CURRENT 3행). 값은 기록하지 않았다.

## 4b. 추론 runtime 결속 (감독 6e 지적 1)

- `load_run` → `apply_inference_epoch`는 `model_state_dict.pth.runtime.json`(sidecar)에서 epoch와 Sinkhorn 설정을 읽는다.
- **manifest.** 대상 9개와 CTRL 6개 endpoint의 sidecar sha를 넣었다. 각 endpoint의 `expect`도 고정했다.
  - sidecar의 checkpoint sha가 실제 파일과 같고, epoch = 고정 stop(44 / 9)이다.
  - horizon·init·final이 run의 args.txt와 같다(COCO 45 / 1.0 / .1, NUS·Flickr 10 / .5 또는 1.0 / .1).
  - effective ε = final .1이고, stop ≥ horizon − 1이다.
  - legacy fallback은 허용하지 않는다. sidecar가 없으면 manifest를 만들 수 없다(15개 모두 있음).
- **실행 기록과 대조.** encode와 ctrl의 encode_report `resolved`에 run마다 다음을 기록한다.
  - load_run이 정한 epoch, model `_current_epoch`, model `_current_sinkhorn_epsilon()`
  - `resolve_inference_epoch` 재계산값: epoch, source, effective ε, horizon, checkpoint sha, annealing
  - gate는 이 값들을 manifest `expect`와 대조한다. epoch 3개가 모두 같아야 하고, source checkpoint_metadata, annealing True, horizon·sha 일치, ε 차이 ≤ 1e-12, endpoint 순서 일치다.
- 실행 전 CPU 확인(CPD NUS s42 e009, 공식 데이터 없음): load_run 9, model 9, ε .1, resolved 9 / checkpoint_metadata / .1 / 10 / True.

## 5. 검증

- `tests/test_cpdt_verify.py`와 `tests/test_cpdt_table.py`를 합쳐 77 passed. 각 조건마다 양성과 단독 음성이 있다.
- 1차 mutant(gate 조건): 19/19 검출. 처음에 2개를 놓쳐 단독 음성 2개를 추가했다.
- 2차 mutant(이번에 바뀐 부분만): resolution 8 + 결속 2 + expect 3 + 표 계약 9로 22/22 검출.
- 1차 mutant 이후 도구를 다시 바꿨으므로 PIN을 세 번째로 만들었다(v1 d1456024, v2 9b1f6074 보존; 차이는 cpdt_table, cpdt_verify, remote_test_codes 세 파일).
  - import 목록은 바뀌지 않았다. 새로 쓴 `dna_utils.runtime_state`는 closure_v3에 이미 있다. 그래서 closure를 다시 돌리지 않았다.
- PC 3개는 바뀌기 전의 remote_test_codes로 돌았다. 바뀐 곳은 `mode_encode`뿐(loaded_files, resolved 기록)이고, PC가 쓰는 ListDS·Loader·mode_pc는 그대로다.
- `cpdt_closure.py`:
  - 각 도구를 runner가 실행하는 방식대로 import한다. 함수 안 import를 고정점까지 따라간다.
  - 합집합은 93 파일이고 그대로 PIN이 된다.
  - 이 확장 과정에서 main 트리 파일 20개가 함께 load된다. 실제 경로는 core 4개 모듈이 worktree에서 오는지 assert한다. 보수적으로 PIN에 넣었다.
- 실행 시에는 encode_report의 실제 load 목록을 PIN과 다시 대조한다.
- closure의 failed_inner는 `accimage` 하나다(torchvision 선택 backend). 새 encoder는 이미지를 PIL `Image.open`으로 직접 열기 때문에 이 경로에서는 쓰이지 않는다.
- runner `plan` phase(read-only) 출력: 13:13:49 실행 rc 0 `[cpdt] plan OK`: ctrl 대상 NUS·Flickr CURRENT s42 e009, encode 데이터셋당 3 run(CPD s42/43/44, e044 / e009 / e009), score COCO 3·NUS 6·Flickr 6 run, compare `--ours_off` NUS·Flickr만(3 dir), 복사할 CURRENT 저장 npz 12개 모두 manifest sha 있음. plan은 gate를 거치므로 manifest에 있는 official 저장 code 파일의 바이트를 hash한다(공식 파일을 읽지 않았다고 쓰지 않는다; 값·metric은 읽지 않음).

## 6. 고정값

- `out/official_manifest.json` cea0a0f37f27
- `PINS_CPDT.txt` fd5b9a46dd0a
- `run_cpdt_official.sh` fe288adb549c
- `out/cells/cells_ok.json` 792e32bf111d
- `out/smoke/smoke_ok.json` c3b2fd96e446
- `stored_contract_check.json` 13a4fd2db48d
- `closure_v3.json` d4215525e7a1
- `remote_test_codes.py` 15c638bc5964
- `cpdt_verify.py` c1d81e8c9294
- `cpdt_table.py` 6a3f397409b4
- `cpdt_closure.py` aec55ad704f4
- `gen_cpdrf.py` 515ba54b9a22
- `run_cpdrf.sh` 15a4202ad7ff
- `check_cpdrf.py` 83aae6824f09
- `tests/test_cpdt_verify.py` 71e26cae3ec0
- `tests/test_cpdt_table.py` 5c35e3200618
- `pc/pc_coco_cpdxb_s42_e044.json` e99ee3fdd791
- `pc/pc_nus_cpdxb_s42_e009.json` 15e92f32d02b
- `pc/pc_flickr_cpdxb_s42_e009.json` 24a9bf2aefd7
- `../stageT2CT/tmux_local_run.sh` ada5d8749bb2
- `../stageT/dense_test_codes.py` c89b7e29a8d7
- `../stageT/score_test_codes_gf.py` 221b1eecec29
- `../stageT/score_test_codes.py` d996ad4a453b
- `../stageT/terminal_compare.py` a628d127166e
- 실행 명령(1회): `GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCPDT/tmux bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh cpdt_official_20261130 timeout --kill-after=120 50400 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCPDT/run_cpdt_official.sh all "0 1 2"`
  - GPU 0/1/2는 실행 직전 빈 것을 nvidia-smi로 확인(runner의 gpufree가 다시 확인)
- 출력: `/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCPDT/out/official/`(ctrl, codes, score, compare, logs, `*_ok.json`, `CPDT_TABLE.md/json`)
- manifest 내용: 대상 9 endpoint의 checkpoint·args.txt·runtime sidecar, CTRL 6 endpoint의 같은 3 파일과 저장 code npz 2개, PC 3개, 저장 비교 기록 3개, cells_ok, PINS_CPDT(65 파일)

## 7. 예산

- GPU: ctrl 2개 약 5분, encode 3개 약 1.5–2시간. 원격 읽기는 약 60장/s이고 33만 장이다.
- CPU 채점 약 1시간.
- /home 하한 22 GiB. 출력은 1 GB 미만으로 예상한다(추정).

## 8. 한계 (보고에 넣을 문구)

- 표는 서술용이다. n = 3 seed이고, 'no test'는 통계적 가설검정을 하지 않았다는 뜻이다. 표가 모델을 고르지 않는다.
- NUS·Flickr CTRL은 앞쪽 일부 행만 다시 추출한다. 행 일치 기준은 ≥ .999이고 정확한 수를 보고한다.

- 두 모델의 공식 test를 모두 본 뒤 고르는 것은 test 기반 선택이다.
- NUS·Flickr split은 개발 중에 노출됐다. COCO 공식 split은 두 번째 읽기다.
- baseline은 저장 기록과 비교한다. COCO CURRENT도 저장 기록이다.
- 원격 이미지 사본의 동일성은 training 행(PC1/PC2)과 NUS·Flickr 공식 ctrl로만 확인된다. COCO 공식 행은 PC1/PC2로 간접 확인된다.
- 12:27 incident: setting1 세 파일의 앞 3행씩, 9행을 출력했다. experiment_reply [2026-11-30 12:39:28 KST] 회신 항목 4에 따로 기록했다.
