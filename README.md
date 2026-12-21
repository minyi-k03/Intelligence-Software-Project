# M(EBA): 같은 7B 모델로 정확도를 15.8%p 올린 질의응답 에이전트

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5--7B-000000)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/minyi-k03/Intelligence-Software-Project/blob/main/notebooks/run_all.ipynb)

> **문제** 모델(Qwen2.5-7B, 4-bit)은 바꿀 수 없고 에이전트 코드만 고칠 수 있었습니다.<br>
> **방법** 기준 에이전트(ReAct)의 로그를 분석해 낭비를 찾고 질문 분류 · 근거 확인 · 호출 예산으로 다시 설계했습니다.<br>
> **결과** 정확도가 <b>50.8% → 66.7%</b>로 올랐고(통계적으로 유의, p < 0.001) 모델 호출은 **6%**, 입력 토큰은 **30%** 줄었습니다.

📄 [최종 보고서 (PDF)](docs/reports/3조_지능형소프트웨어_최종보고서.pdf) · 🎞️ [발표 자료 (PDF)](docs/reports/3조_지능형소프트웨어_발표자료.pdf)

**내 역할 (고용민)** 4인 팀의 팀장으로 실험 설계 · 측정 체계 · 전체 통합을 맡았습니다. → [내가 한 일](#내가-한-일)

| | **M(EBA)** (우리) | ReAct (기준) | 차이 |
|---|---|---|---|
| 정확도 | **66.7%** (80/120) | 50.8% (61/120) | **+15.8%p** |
| 문항당 모델 호출 | **1.86회** | 1.97회 | 6% 감소 |
| 문항당 토큰 (입력 / 출력) | **985** / 125 | 1,404 / 63 | 입력 30% 감소 · 출력 2배 |
| 문항당 추론 시간 | 4.74초 | 2.87초 | 1.65배 느림 ([한계](#한계)) |

<sub>Colab T4 · 혼합 질의응답 120문항(HotpotQA · SQuAD 2.0 · GSM8K 각 40) · 3라운드 반복 측정</sub>

![파이프라인별 정확도](docs/reports/figures/fig2_accuracy.png)

<sub>P0 · P0-raw는 도구 없이 모델을 한 번만 부르는 기준선(P0는 최소 지시문, P0-raw는 질문만), P1은 표준 ReAct 에이전트입니다.</sub>

---

## 문제: 로그에서 찾은 낭비

모델이 고정되어 있으니 고칠 수 있는 건 에이전트 코드뿐이었습니다. 팀에서 기준 에이전트를 개발 세트 60문항으로 돌려 로그를 분석해 보니 세 가지가 보였습니다.

- **토큰의 95% 이상이 입력**이었습니다. 출력보다 프롬프트에 들어가는 양을 줄이는 게 먼저였습니다.
- **57문항 중 9문항이 같은 도구 호출(검색 · 계산기)을 되풀이**했습니다.
- **HotpotQA 오답 15개 중 10개는 정답 문단을 이미 찾아 놓고도** 답을 못 냈습니다.

## 해결: 어떻게 동작하나

![M(EBA) 흐름도](docs/reports/figures/fig1_flow.png)

1. **라우터**가 질문 문장만 보고 계산 문제인지, 문서를 찾아야 하는 문제인지 가릅니다.
2. 계산 문제는 검색 없이 수학 경로에서 풀고 필요하면 계산기를 씁니다.
3. 문서 문제는 BM25로 문단 5개를 찾은 뒤 **관련 문장 창(앞뒤 문장 포함) 7개만** 남깁니다.
4. 모델이 그 문장을 보고 `ANSWER`(답한다) · `RETRIEVE`(더 찾는다, 최대 2번) · `ABSTAIN`(문서에 답이 없다) 중 하나를 고릅니다.
5. 문항당 모델 호출은 최대 4번이고 같은 검색이 반복되면 중간에 끊습니다.

이름의 EBA는 근거(Evidence)와 예산(Budget)을 따진다는 뜻입니다.

## 내가 한 일

**1. 측정 결과를 믿을 수 있게 만드는 체계**
- 평가 세트와 검색 문서를 11/14에 고정하고 파일 해시를 기록했습니다. 러너는 실행할 때마다 해시부터 비교해서 데이터가 바뀌었으면 시작하지 않습니다.
- 3라운드를 모두 같은 데이터, 같은 커밋(`eeaa83a`, 미커밋 변경 없음)으로 측정했습니다.

**2. Colab이 끊겨도 이어서 도는 측정 러너**
- 문항마다 결과를 바로 저장하고 다시 실행하면 끝난 문항은 건너뜁니다.
- 문항별 타임아웃, GPU 메모리 측정, 순서 편향을 줄이려고 라운드마다 파이프라인 실행 순서를 바꾸는 기능을 넣었습니다.
- 무료 Colab의 세션 시간 제한 안에서 본 비교(4개 파이프라인 × 3라운드)와 절제 실험(ablation: 부품을 하나씩 빼 보는 실험) 변형 6개를 모두 측정했습니다.

**3. 기준선의 버그를 찾아 비교를 공정하게**
- 측정기를 점검하다가 기준 에이전트(ReAct)가 개발 세트 사실 질문 40개에서 **검색을 한 번도 하지 않는다**는 걸 발견했습니다.
- 지시문 구성을 블록 단위로 바꿔 가며 실험해 원인을 공통 지시문 한 블록으로 좁혔고([기록](docs/experiments/2026-11-20-a-p1-search-probe.md)) 담당 팀원이 이를 고쳤습니다. 이걸 놓쳤다면 기준선이 실제보다 약하게 측정돼 비교 결과가 부풀려졌을 겁니다.

**4. 라우터: 성능 향상의 대부분을 낸 부품**
- 질문 문장만 보고 경로를 고르는 라우터를 만들었습니다. 개발 세트에서 경로를 60개 중 59개 맞게 골랐습니다([기록](docs/experiments/2026-11-21-a-router-dev.md)).
- 절제 실험에서 부품을 하나씩 뺐을 때, 정확도가 유의하게 떨어진 건 라우터를 뺐을 때뿐이었습니다(**−27.5%p**, p = 2.3e-10).
- 라우터가 없으면 수학 문제까지 검색 경로로 들어가 GSM8K 정답률이 77.5%에서 0%가 됩니다. 라우터의 효과는 수학 문제를 검색 루프에 태우지 않아 모델 자체의 풀이 능력을 지킨 데서 나왔습니다. 도구 없이 질문만 넣은 P0-raw도 GSM8K에서 같은 77.5%였습니다.

**5. LangGraph로 전체 통합**
- 팀원 4명의 부품을 하나의 그래프로 이었습니다. 부품마다 켜고 끌 수 있게 만들어서 코드를 복사하지 않고 설정만으로 절제 실험 변형 6개를 만들었습니다.

## 설계하면서 내린 판단

팀 전체가 지킨 원칙이고 그중 첫 번째 원칙의 운영(데이터 고정과 해시 검증)을 제가 맡았습니다.

- **평가 세트로는 튜닝하지 않았습니다.** 프롬프트 수정과 부품 선택은 개발 세트 60문항에서만 했고 근거는 개발 세트 실험 기록 12건으로 남겼습니다([docs/experiments/](docs/experiments/)). 제가 만든 라우터의 수학 경로가 개발 세트 GSM8K 20문항 중 3문항을 틀렸을 때도 프롬프트를 고치지 않았습니다. 3문항에 맞추면 과적합이 될 위험이 더 컸기 때문입니다.
- **정확도 차이는 통계 검정으로 확인했습니다.** 두 에이전트가 같은 120문항을 풀었으므로 문항별 정오를 짝지어 비교하는 McNemar 검정을 썼습니다. 그래서 "+15.8%p"가 우연이 아니라고 말할 수 있습니다.
- **좋아 보이는 부품도 근거가 없으면 뺐습니다.** 팀원들이 후보로 시험한 조건부 부품 3개는 개발 세트에서 효과가 확인되지 않아 모두 기각했습니다.

## 한계

- **추론 시간 목표(기준선 이하)는 못 맞췄습니다.** 평균은 1.65배 느리지만 중앙값으로 보면 1.16배입니다. 입력 토큰은 줄었지만 출력 토큰이 문항당 63에서 125로 2배가 됐고 특히 수학 문제에서 풀이를 길게 쓰는 경로가 평균을 끌어올렸습니다(GSM8K만 보면 2.82배).
- **유형마다 효과가 달랐습니다.** GSM8K(+20%p, p = 0.021)는 유의했지만 SQuAD 2.0(+20%p, p = 0.057)은 기준에 살짝 못 미쳤고 HotpotQA(p = 0.45)는 차이가 있다고 말하기 어렵습니다.
- 절제 실험은 시간 제약으로 1라운드만 돌렸습니다.
- 라우터를 키워드 규칙 같은 더 단순한 분류 방식과는 비교하지 않았습니다. 모델이 경로를 고르는 방식이 꼭 필요했는지는 확인하지 못했습니다.

## 기술 스택

| 분야 | 사용 기술 |
|---|---|
| 에이전트 | LangGraph, LangChain (`ChatOllama`) |
| 모델 서빙 | Ollama, Qwen2.5-7B-Instruct 4-bit, temperature 0 |
| 검색 · 도구 | BM25, 계산기 |
| 측정 · 분석 | pytest, McNemar 검정, GPU 메모리 측정 |
| 실행 환경 | Google Colab (T4) |

---

<details>
<summary><b>직접 돌려보기</b></summary>

**결과표만 다시 만들기 (GPU 필요 없음).** 측정 로그가 레포에 들어 있습니다.

```bash
git clone https://github.com/minyi-k03/Intelligence-Software-Project.git
cd Intelligence-Software-Project
pip install -r requirements.txt          # Python 3.10 이상
python -m scripts.build_tables           # results/tables/에 결과표가 다시 만들어집니다
```

**모델까지 돌려 보기.** Ollama를 설치하고 서버를 띄워 둬야 합니다.

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M   # 모델 태그는 configs/default.yaml에 있습니다
python -m scripts.run_eval --verify 3    # 앞 3문항만 4개 파이프라인으로 돌려 봅니다
pytest -q tests                          # 단위 테스트, GPU 없이 돌아갑니다
```

**Colab.** 위의 `Open In Colab` 배지로 노트북을 열고 셀을 위에서부터 실행하면 됩니다. 의존성, Ollama, 모델 설치와 데이터 해시 확인까지 노트북이 처리합니다.

외부 API 키는 필요 없습니다. 환경변수는 선택이며 [.env.example](.env.example)에 설명이 있습니다.

</details>

<details>
<summary><b>실험 조건과 상세 결과</b></summary>

| 항목 | 값 |
|---|---|
| 모델 | Qwen2.5-7B-Instruct 4-bit (모든 파이프라인 동일) |
| 서빙 | Ollama, temperature 0, num_ctx 8192 |
| 평가 | HotpotQA · SQuAD 2.0 · GSM8K 각 40문항 = 120문항 (11/14 고정) |
| 비교 대상 | P0(최소 지시문) · P0-raw(질문만) · P1(LangChain ReAct) · M(EBA) |
| 측정 | 3라운드, `main` @ `eeaa83a`, `git_dirty=false` |
| 최대 VRAM | 5,065 MiB (모든 파이프라인 같음) |

- 정확도 차이 McNemar p = 0.0009
- 호출 수는 출력이 잘려 다시 부른 재시도까지 포함한 값입니다. 호출 예산(문항당 4회) 기준으로 세면 1.84회입니다.
- 전체 표: [results/tables/main.md](results/tables/main.md) · 절제: [results/tables/ablation.md](results/tables/ablation.md) · 측정 기록: [docs/experiments/2026-12-03-a-main-comparison.md](docs/experiments/2026-12-03-a-main-comparison.md)

</details>

<details>
<summary><b>팀 구성과 역할</b></summary>

| 이름 | 담당 |
|---|---|
| **고용민** (팀장) | 데이터 고정, 채점기, 측정 러너, 라우터, 전체 통합, 레포 운영 |
| 이현성 | Ollama 설정, BM25 검색과 계산기, 기준선(P0 · P0-raw · P1), Colab 노트북 |
| 조환호 | 근거 판정 프롬프트, 재검색, 검색 결과 압축 |
| 심동섭 | 출력 상한과 잘림 처리, 루프 끊기, 결과표와 McNemar 검정 |

</details>

<details>
<summary><b>레포 구조</b></summary>

```
.
├── configs/             ← 실행 설정 (모델 태그 · 상한 · 예산을 한 곳에서 관리)
├── data/frozen/         ← 고정된 평가 · 개발 세트와 검색 문서 (수정 금지)
├── src/
│   ├── config/          ← 설정 로더, ChatOllama 생성
│   ├── tools/           ← BM25 검색, 계산기
│   ├── baselines/       ← P0 · P0-raw · P1
│   ├── meba/            ← M(EBA) 부품과 LangGraph 그래프
│   └── eval/            ← 채점기, 로거, 러너, 통계
├── scripts/             ← 데이터 고정, 일괄 실행, 결과표 생성
├── notebooks/           ← Colab 원클릭 노트북
├── results/             ← 문항별 로그(runs/)와 결과표(tables/)
├── docs/                ← 명세, 설계 결정 기록(adr/), 실험 기록(experiments/), 최종 보고서
└── tests/
```

</details>

<details>
<summary><b>더 읽을 문서</b></summary>

| 궁금한 것 | 문서 |
|---|---|
| 전체 과정, 해석, 한계 | [최종 보고서 (PDF)](docs/reports/3조_지능형소프트웨어_최종보고서.pdf) |
| 발표 요약 | [발표 자료 (PDF)](docs/reports/3조_지능형소프트웨어_발표자료.pdf) |
| 왜 이렇게 설계했나 | [설계 결정 기록 (ADR)](docs/adr/) · [개발 세트 실험 기록](docs/experiments/) |
| 구현 명세와 모듈 규격 | [docs/SPEC.md](docs/SPEC.md) · [docs/INTERFACES.md](docs/INTERFACES.md) |
| 협업 규칙 | [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md) (AI 코딩 에이전트용) |

</details>
