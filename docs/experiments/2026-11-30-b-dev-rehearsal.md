# Colab T4 `dev` 리허설 및 검증 모드 확인 (PR B-5)

- 날짜: 2026-11-30
- 담당: B (이현성)
- 관련 부품 / 설정 키: `notebooks/run_all.ipynb`, `notebooks/verify.ipynb`, `configs/default.yaml` (`retrieval.k=5`, `compress.m=7`, `judge.format="json"`)
- 실행 로그:
  - 검증 모드(`--verify 3`, `eval`): Colab T4 `results/runs/_scratch/r1/` (git 제외, 4개 파이프라인 각 3문항)
  - `dev` 리허설(`r9`): `results/runs/dev/r9/{p0,p0_raw,p1,m}.jsonl`, `results/runs/dev/r9/RUN_META.json`
- git 커밋:
  - `verify.ipynb` (`--verify 3`): `HyunSeong` @ `11a151d`
  - `run_all.ipynb` (`dev/r9`): `HyunSeong` @ `1d76b47` *(이후 `main`에 머지된 PR #29 `1d49292`는 `configs/default.yaml`·`p1` 기본 동작·기본 `m`을 변경하지 않아 동작상 동일)*

## 목적

1. `notebooks/verify.ipynb`로 Colab T4 환경에서 단위 테스트(`pytest`), 동결 해시, 소수 문항(`--verify 3`) 실행 및 `scorer.score_item` 재채점 일치를 확인한다.
2. `notebooks/run_all.ipynb`로 **같은 설정 스냅샷**에서 4개 파이프라인(`p0`, `p0_raw`, `p1`, `m`)의 개발 세트 60문항 전체(`dev/r9`)를 완주하고, **세션 중단 후 이어 돌기(resume)** 동작과 **본 비교 1라운드(120문항) 예상 소요 시간**을 실측한다.

## 1. `verify.ipynb` 소수 문항 검증 (`--verify 3 --set eval`)

- 오프라인 단위 테스트(`python3 -B -m pytest -q tests`): **408 passed** (8.87s)
- 동결 해시(`data/frozen/{eval,dev,corpus}.jsonl`): `data/README.md` 표와 3건 모두 일치
- 실행: `python3 -B -m scripts.run_eval --verify 3 --set eval --round r1 --pipelines p0,p0_raw,p1,m`
  - 최대 VRAM(MiB): `p0` `5,043`, `p0_raw` `5,043`, `p1` `5,059`, `m` `5,059`
  - 4개 파이프라인 각 3문항 로그 필수 필드 누락 없음, `src.eval.scorer.score_item`·`is_abstained` 재채점 차이 **0건**

## 2. `run_all.ipynb` `dev` 리허설 (`dev/r9`, 4개 파이프라인 × 60문항)

모든 조건(`model.tag=qwen2.5:7b-instruct-q4_K_M`, `temperature=0`, `num_ctx=8192`, `retrieval.k=5`, `compress.m=7`, `judge.format=json`, 동결 해시 3건)이 동일함을 `RUN_META.json`에서 확인했다: `[x]`

### 2.1 실행 및 이어 돌기(resume) 확인

| 세션 | 시작 (UTC) | 종료 (UTC) | `git_commit` | `git_dirty` | 실행 구간 |
|---|---|---|---|---|---|
| `session 0` | `2026-11-30T01:13:21+00:00` | `None` (중단) | `1d76b472…` | `false` | `p0` 60/60, `p0_raw` 60/60, `p1` 25/60 (`hotpotqa-0040`~`squad2-0044`) |
| `session 1` | `2026-11-30T01:26:03+00:00` | `2026-11-30T01:36:08+00:00` | `1d76b472…` | `true` *(session 0에서 생성된 미추적 `dev/r9/` 파일)* | `p1` 잔여 35/60 (`squad2-0045`~`gsm8k-0059`), `m` 60/60 (소요 `608.0s = 10.1분`) |

- 세션이 끊긴 뒤 같은 `run_all.ipynb` 셀을 다시 실행했을 때 `RunMeta` 설정·해시 검증을 통과하고 `p1`의 26번째 문항(`squad2-0045`)부터 정확히 이어 돌아 4개 파이프라인 240건이 중복·누락 없이 완주됨을 확인했다.
- `INTERFACES.md §7.3`(`session_idx >= 1` 첫 문항 점검): `session 1`에서 `p1` 첫 문항(`squad2-0045`, 120.0s timeout)은 `r1`·`r5`·`r6`에서도 반복된 기존 타임아웃으로 재개 직후 콜드 로드가 아니며, `m` 첫 문항(`hotpotqa-0040`, 6.45s)은 `is_warmup=true`로 비용·시간 집계에서 이미 제외됨을 확인했다.
- `src.eval.scorer.score_item` / `is_abstained` 재채점 결과 4개 파이프라인 × 60문항 모두 **차이 0건** 확인.
- 최대 VRAM(MiB): `p0` `5,045`, `p0_raw` `5,045`, `p1` `5,065`, `m` `5,065` (라운드 최대 **`5,065 MiB`**).

### 2.2 파이프라인별 결과 요약 (`dev/r9`)

정확도·텍스트 F1(`answer_kind="text"` 30문항)·부작용은 60문항 전체, 호출 수·토큰·문항당 시간은 워밍업 1문항 제외 59문항 평균 기준이다.

| 파이프라인 | 전체 정확도 | HotpotQA (20) | SQuAD 2.0 (20: 답있음/없음) | GSM8K (20) | 텍스트 F1 | 호출/문항 | 출력 토큰/문항 | 문항당 평균 시간(중앙값) | 파이프라인 총 시간 | 오류 / 타임아웃 |
|---|---|---|---|---|---|---|---|---|---|---|
| `p0` | 12/60 (20.0%) | 1 | 9 (0 / 9) | 2 | 0.067 | 1.00 | 7.6 | 0.29s (0.26s) | 17.4s (0.3분) | 0 / 0 |
| `p0_raw` | 18/60 (30.0%) | 0 | 0 (0 / 0) | 18 | 0.026 | 1.00 | 244.4 | 7.11s (6.84s) | 422.0s (7.0분) | 0 / 0 |
| `p1` | 23/60 (38.3%) | 5 | 7 (3 / 4) | 11 | 0.390 | 1.78 | 60.1 | 10.47s (2.45s, 정상 55문항 2.50s) | 620.4s (10.3분) | 4 / 4 |
| `m` | 29/60 (48.3%) | 4 | 9 (5 / 4) | 16 | 0.420 | 1.88 | 149.6 | 4.83s (2.95s) | 291.2s (4.9분) | 0 / 0 |

- P1 타임아웃 4건: `hotpotqa-0044`, `hotpotqa-0049`, `squad2-0045`, `squad2-0051` (각 120.0s).
- M 주요 부작용 지표: 과잉 기권 `9/50 (0.180)`, 출력 잘림 3회(재시도 2회), 파싱 실패 0건, 예산 소진 0건, 루프 끊기 발동 34회, HotpotQA 근거 문장 보존율 `18/20 (0.90)`.
- M vs P1 양측 McNemar 정확 검정(60문항): `m_only=11`, `p1_only=5`, `p = 0.210` (GSM8K `m_only=6, p1_only=1, p = 0.125`).

## 3. 본 비교 1라운드(120문항) 소요 시간 추정 및 결론

- 개발 세트 60문항(4개 파이프라인) 총 실행 시간 합계: `17.4s + 422.0s + 620.4s + 291.2s ≈ 1,351.0s` (**약 22.5분**).
- 평가 세트 120문항은 문항 수가 2배이므로, **본 비교 1라운드(`main r1~r3`)는 라운드당 약 45분 내외**로 예상된다 (`P0` ~0.6분, `P0-raw` ~14분, `P1` ~20분[타임아웃 포함], `M` ~10분).
- Colab T4 무료 세션 안에서 1라운드 단위 완주가 가능하며, 유휴·타임아웃으로 끊기더라도 `run_all.ipynb` 같은 셀 재실행으로 이어 돌 수 있음을 실전 확인했다.
