# T2CT 사전 등록 amendment 2 (2026-11-29, 결과 전·학습 전·실데이터 실행 전)

**근거.** 감독 groundeddna-ea의 사전 검토 T2CT-PREP-GNEST-NEWKEYS와, 그 검토를 받고 내가 직접 확인한 사실.

**적용 방식.** 원본 `PREREGISTRATION_T2CT.md`(74d5679a)와 AMEND1(05b334da)은 바꾸지 않는다. 이 문서는 G-nest의 args.txt 비교 규칙 가운데 "새 key" 부분만 고친다. 결과와 실데이터 실행은 아직 하나도 없다.

## 확인한 사실 (args.txt 파일만 읽음, 11-29)
- 과거 CURRENT 기준 run(COCO 10-31 N44, NUS·Flickr 10-22 N9)의 args.txt에는, 지금 tree(11-28 TCX BASE run이 쓴 args.txt)에 있는 key가 COCO 24개, NUS·Flickr 32개 없다. 빠진 key는 그 뒤 parser에 추가된 기본값 key다. 예: caption_relation_*, clip_*_suffix*, ema_writer, routing_pool_mode, u2_*, codon_bihalf.
- 반대로 과거 기준에만 있는 key는 0개다. 공유 key 가운데 경로·날짜·tag·stop·seed·CPD flag를 빼고 값이 다른 것도 0개다.
- `routing_plan_detach_pool`은 COCO 기준(10-31)에는 `False`로 있고, NUS·Flickr 기준(10-22)에는 없다.
- [2026-11-29 감독 groundeddna-68 지적으로 정정, 원문은 `pre_68_review/PREREGISTRATION_T2CT_AMEND2.md.v1_37533baa.txt`에 보존]
  - AMEND1 F2와 원본 §3 G-nest가 새 key로 적은 것은 metadata key `codon_input_mix=top1` 하나뿐이다.
  - "새 key = D-a/D-b 기본값 6개 + codon_input_mix"(6 + 1)라는 허용은 AMEND1의 문구가 아니다. v1 manifest(`GNEST_REF_MANIFEST.json`의 `args_allowed_new_keys`)와 gate 1 checker(`check_t2ct.py`)가 선언한 것이다.
  - G-nest에는 두 선언 모두 맞지 않는다. 원본·AMEND1의 "codon_input_mix 하나"로도, v1 manifest의 6 + 1로도, 모든 CUR-B가 args 검사에서 실패한다.
  - gate 1(G-off/G-mech)은 11-24 CPD 기준과 비교하므로 6 + 1이 맞다. gate 1은 이 amendment의 영향을 받지 않는다.

## G2. G-nest의 새 key 규칙 (원본 §3 G-nest와 AMEND1 F2의 새 key 부분, 그리고 v1 manifest의 6 + 1 선언을 대신함)
- 각 (데이터셋, seed)마다, CUR-B(ds, s)의 args.txt에서 과거 CURRENT(ds, s) 기준에 없는 key는 정확히 다음 집합이어야 한다. 값도 정확히 같아야 한다.
  - 같은 tree에서 학습한 TCX BASE run XB(ds, s)의 args.txt가 쓴 key 가운데 기준에 없는 것. 값은 XB가 쓴 문자열이다.
  - 예외 1: `routing_plan_detach_pool`이 그 집합에 들어 있으면 값은 `False`다. CUR-B에는 CPD flag가 없다.
  - 예외 2: `codon_input_mix`는 `top1`이다.
- 데이터셋·seed별 정확한 key와 값: `manifests/GNEST_REF_MANIFEST_v2.json`의 `expected_new_keys`(bcaa8001). COCO는 25개, NUS·Flickr는 33개다. 근거 파일(XB args.txt)의 sha도 함께 기록했다.
- 그 밖의 새 key, 빠진 기준 key, 다른 값, seed 차이(random_seed = s, val_split_seed = 42)는 모두 G-nest 실패다. 실패하면 원본 §3 G-nest의 처리를 따른다: 그 데이터셋·seed의 CURRENT 비교는 P와 L 모두 NOT ESTABLISHED이고, 자동 진행·대체·추가 cell은 없다.
- 이 key들은 과거 run에서 쓰지 않던 기능의 기본값이라 학습 궤적을 바꾸지 않을 것으로 본다. 다만 이것은 가정이다. 궤적 동일성은 G-nest의 log와 tensor 비교(N1–N5)가 따로 판정한다. 새 key 검사는 그 비교를 대신하지 않는다.
- v1 manifest(`GNEST_REF_MANIFEST.json` aab42bcc)는 기록으로 보존한다. 실제 G-nest checker는 v2만 읽는다.

## 범위
- 나머지 판정, endpoint, gate, gate 1은 그대로다. 실행 허가가 아니다. scientific_goal_met=false.
