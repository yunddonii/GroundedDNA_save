# MAQ 패키지 v1 (2026-11-28 20:4x KST, 텍스트 경로 owner) — 감독 기술 확인 요청

**근거.**
- 사용자 지시(11-28 19:2x): 제안서 v2.1 기반 착수.
- 감독 v13 검토: "MAQ는 선택된 범위의 CPU package 준비를 이어가고 별도 기술 검토 뒤 실행".

**실행한 것.** 실제 checkpoint로 추출하거나 채점한 것은 없다. 합성 fixture 테스트와, 합성 후보로 채점 경로를 재생한 것만 했다(아래 §3).

**요청.** `run_maq.sh` 1회. CPU에서 데이터셋 3개를 Flickr → NUS → COCO 순서로 돈다.

## 1. 고정본

| 파일 | sha256 앞 8자리 |
|---|---|
| `stageMAQ/PREREGISTRATION_MAQ.md` (§5 MAQ [미정] 고정, 주 비교, 결론 문장) | ceddc287 |
| `stageMAQ/maq_extract.py` | f7f78629 |
| `stageMAQ/maq_score.py` | 7c9d518b |
| `stageMAQ/run_maq.sh` | 7d5fc899 |
| `stageMAQ/make_maq_pins.py` | 46311025 |
| `stageMAQ/run_maq_mutants.py` | 9da32727 |
| `stageMAQ/tests/test_maq.py` | 215de38d |
| `stageMAQ/maq_manifest.json` (데이터셋별 checkpoint, sha, SR code·score 파일) | 94bee1d7 |
| **`stageMAQ/PINS_MAQ.txt` (153항목, `sha256sum -c` OK)** | **02a4a4ac** |

**PIN 내용.**
- SR attempt-2의 추출·채점 closure 130항목을 지금 다시 hash했다. 다만 core source 4개(config, dataloaders, model_siglip2, train_siglip2)는 11-25 stage BB / D-b 적용으로 바뀌었다. 이 4개는 현재 바이트가 stageBB VTB2 PIN과 같을 때만 받는다. manifest에 그 목록을 적었다. data 항목은 하나도 바뀌지 않았다.
- CPD s42 주 endpoint checkpoint 3개와 sidecar, args.txt.
  - 바이트 sha가 attempt-2 sidecar와 같다: COCO e044 00b59de1, NUS e009 ba7081d9, Flickr e009 d409cd8b.
- attempt-2 CPD code npz / json, score json 3개.
- 자체 파일 8개(+ manifest).
- 테스트 보강 전 PIN `PINS_MAQ_pre_b8a5111d_unused.txt`와 manifest(내용 동일)는 쓰지 않은 채 보존했다.

## 2. 실행 내용 (사전 등록 §2–4)

**추출 (`maq_extract.py`, BIOG wrapper 아래).**
- 환경: CPU 강제(`CUDA_VISIBLE_DEVICES=`, CUDA가 보이면 거부), `HF_HUB_OFFLINE=1`, OMP 8, eval, caption 없는 `encode_split`.
- 런타임 assert 9개를 실제 model에서 확인한다: G0, γ 0, text anchor off, codon 입력 ≠ routed, euclidean, sphere off, bypass off, eval, head 5개.
- hook은 관측만 한다: quantizer forward, codon head pre(kwargs 포함) / forward.
- 표: T[q, m, k] = head_m(z_m + (C_mk − z_m))이다. STE와 같은 연산이다.
- gate(모두 통과해야 저장한다):
  - R1: head 입력 = STE 출력(비트 단위).
  - R2: residual None, γ 0, text None.
  - R3: 원래 index의 표 codon = hook의 raw codon이고, STE 입력도 비트 단위로 같다.
  - R4: BIOG(raw) = wrapper의 최종 code = attempt-2 `q_dna`이고, 경로와 행 순서도 같다.
  - R5: 거리 정렬의 1위 = argmin.
  - 추가: model state digest가 실행 전후로 같다.

**채점 (`maq_score.py`).**
- 규칙: k1(K = 1 회귀용), k2, k3, a105, a110, a120(slot당 최대 3개). 각 규칙에 맞춘 random 대조 3 draw.
- 조합은 데카르트 곱으로 만들고, 실행된 raw 서열에만 BIOG를 적용한다. 중복 제거와 cache를 쓰고 8 process로 돈다.
- B층: 확장 hit의 E / U / precision / lift를 pooled count로 계산한다. query 행 bootstrap 1,000회, seed 0.
- A층: 최소 Hamming AP@R.
- K = 1 회귀 gate: count와 A층 AP가 SR attempt-2와 같아야 한다.
- 주 비교: COCO slot 1 / O, k2에서 ΔE와 Δprecision의 구간이 둘 다 0보다 클 때만 양성으로 본다. 나머지는 탐색적이다.

**runner (`run_maq.sh`).**
- 인자는 없다. `out/run1`이 있으면 거부한다. PIN을 확인한다.
- 데이터셋마다 추출 timeout 3,600 s, 채점 timeout 3,600 s, kill-after 60 s다.
- 첫 실패에서 멈추고, 재시도하지 않는다. 사후 PIN을 확인한다.
- rc: 2 usage, 3 pins, 4 출력 있음, 5 manifest, 10 추출, 11 채점, 12 사후 pin.

**실행 명령.** `GDNA_TMUX_STATE_DIR=<stageV8/r7_checks/tmux> tmux_run.sh maq_run1_20261128 bash <stageMAQ>/run_maq.sh`
- GPU는 쓰지 않는다. TCX 학습과 같이 돌면 CPU·RAM·I/O를 두고 경쟁할 수 있다.
  - 이 머신은 128 core이고, MAQ는 OMP 8 + worker 8을 쓴다.
  - 동시 실행 여부는 감독 판단에 맡긴다.

**비용 (미측정 추정).**
- 추출: TCRTSR 기준 entry당 약 2분 × 3.
- 채점: 합성 후보로 잰 Flickr 전체 규칙 58 s(무작위 표라 서로 다른 서열이 많은 최악 조건). COCO는 약 4–6분.
- 출력: 데이터셋당 npz 약 0.1–0.3 GB(표 [N, 4, 64, 3] int8 + 거리 float32).

## 3. 검증 증거

`tests/test_maq.py` **17 passed**(21 s). 내용:
- 규칙 4개: 동점 처리, inactive 제외, α의 d / d² 적용, d0 = 0, slot당 최대 3, random 개수 맞춤·결정성·draw 차이.
- packing / slot codon(= `sr_score.codon_id`), 조합 수와 inactive 거부, NA, BIOG cache = 직접 투영.
- toy model 3개:
  - 표 = 강제 index forward.
  - 양성 대조: index가 바뀌면 codon이 바뀜(합성 head).
  - hook: head 입력 = STE, 원 codon 일치, hook 해제.
  - 런타임 assert가 G0 / γ 위반을 거부.
- - 추가 테스트: random이 원래 index를 다시 뽑지 않음(300 query × 3 draw). K = 1 count gate와 AP gate는 기준값을 바꾸면 실패. 활성 codeword가 k보다 적을 때 inactive를 고르지 않음.
- **실제 SR code로 채점 경로를 끝까지 재생**(Flickr CPD s42 attempt-2 code·score·축, 합성 후보): K = 1 회귀 gate가 모두 통과한다.
  - 음성: query code 한 칸을 바꾸면 rc 1이고 해당 gate가 실패한다.

**아직 검증하지 않은 것.**
- 실제 checkpoint 위의 추출 경로. 이번 1회가 처음이다. R1–R5가 그 자체로 검증이다.
- 변형 묶음 `run_maq_mutants.py`(규칙 / gate 조건 하나를 통째로 끈 복사본):
  - run 2 **11/11 검출, baseline 17 passed**(`mutants_maq_run2.json` cb06380b).
  - run 1은 9/11이었다(`mutants_maq_run1.json` 02f61b25, 보존). 놓친 2개(inactive 제외, precision 분모)는 코드 결함이 아니었다. 테스트가 그 경우를 만들지 못한 탓이라 테스트를 보강했다.
  - 추출 gate R1–R5는 실제 checkpoint에서만 돌아서 이 묶음에 들어 있지 않다.

## 4. 해석 범위
- 사전 등록 §5의 문장만 쓴다.
- 이 진단은 다중 객체 해법이나 baseline 우열 비교가 아니다. 원래 E1 / U1은 바뀌지 않는다.
- 결과로 P1을 확정하거나 기각하지 않는다.
