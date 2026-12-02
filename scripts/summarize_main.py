"""본 비교 3라운드(`results/runs/main/r1~r3`) 로그를 요약해 측정 기록 수치를 다시 낸다.

실행: python -m scripts.summarize_main
      python -m scripts.summarize_main --runs-dir results/runs

`docs/experiments/2026-12-03-a-main-comparison.md` §1~§6의 수치를 같은 순서로 출력한다.
결과표(`scripts/build_tables`)는 절제 로그가 있어야 돌므로, 그 전에 본 비교만 확인할 때 쓴다.
집계는 `src.eval.tables`의 함수를 그대로 불러 쓰고(대표값 = 문항별 3라운드 다수결,
비용·시간 = 워밍업 제외), 그 모듈은 고치지 않는다. 파일을 쓰지 않고 표준 출력만 한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.eval.stats import mcnemar_exact
from src.eval.tables import (
    MAIN,
    TYPES,
    Row,
    Run,
    _load_run,
    _scores,
    _side_effects,
    _summarize,
    _vram,
    read_jsonl,
)

ROUNDS = ("r1", "r2", "r3")
# 라운드 사이에 같아야 하는 문항별 필드 (시간은 제외)
IDENTITY_FIELDS = ("answer", "route", "n_calls", "correct")
# 시간 미달 원인 분석에서 비교하는 구간: 검색 문항과 GSM8K
SEGMENTS = {"search": ("hotpotqa", "squad2"), "gsm8k": ("gsm8k",)}


def _fmt(value: Any, digits: int = 3) -> str:
    """Format a number for console output; None becomes an em dash."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _cost_rows(runs: list[Run], types: tuple[str, ...] = TYPES) -> list[Row]:
    """Return non-warmup executions of the given question types across all rounds."""
    return [
        row for run in runs for row in run.values()
        if not row["is_warmup"] and row["type"] in types
    ]


def _output_tokens(row: Row) -> int:
    """Sum output tokens over all recorded calls of one execution."""
    return sum(call["output_tokens"] for call in row["calls"])


def _p90(values: list[float]) -> float:
    """Return the 90th percentile with the statistics module's default method."""
    return quantiles(values, n=10)[8]


def section_meta(rounds: list[Path]) -> None:
    """§1: print per-round run metadata and check that settings and hashes match."""
    print("## §1 실행 조건")
    metas = [json.loads((folder / "RUN_META.json").read_text(encoding="utf-8")) for folder in rounds]
    for folder, meta in zip(rounds, metas):
        print(
            f"{folder.name}: {meta['started_at']} → {meta['finished_at']}, "
            f"order={'→'.join(meta['pipeline_order'])}, sessions={len(meta['sessions'])}, "
            f"git={meta['git_commit'][:7]} dirty={meta['git_dirty']}, "
            f"gpu={meta['gpu']['name']}, ollama={meta['ollama_version']}, "
            f"max_vram={meta['max_vram_mib']} MiB"
        )
    for key in ("settings", "data_hashes", "model_tag", "git_commit"):
        same = all(meta[key] == metas[0][key] for meta in metas)
        print(f"  {key} 3라운드 동일: {same}")
    print()


def section_identity(main: dict[str, list[Run]]) -> None:
    """§2: count questions whose answer, route, call count or correctness differ across rounds."""
    print("## §2 라운드 간 동일성")
    for name, runs in main.items():
        differing = [
            qid for qid in runs[0]
            if any(runs[0][qid][field] != run[qid][field] for run in runs[1:] for field in IDENTITY_FIELDS)
        ]
        correct = [sum(row["correct"] for row in run.values()) for run in runs]
        print(f"{name}: 라운드별 정답 {correct}, 달라진 문항 {len(differing)} {differing[:5]}")
    print()


def section_summary(main: dict[str, list[Run]], questions: Run, rounds: list[Path]) -> None:
    """§3·§3.1: print majority-vote accuracy, costs, per-round latency and side effects."""
    print("## §3 파이프라인별 결과 (대표값 = 문항별 다수결, 비용 = 워밍업 제외)")
    for name, runs in main.items():
        summary = {**_summarize(runs, questions), **_vram(rounds, name)}
        scores = _scores(runs)
        squad = [questions[qid] for qid in scores if questions[qid]["type"] == "squad2"]
        answerable = sum(scores[q["qid"]] for q in squad if q["answer_kind"] != "unanswerable")
        unanswerable = sum(scores[q["qid"]] for q in squad if q["answer_kind"] == "unanswerable")
        per_type = {kind: sum(scores[qid] for qid in scores if questions[qid]["type"] == kind) for kind in TYPES}
        errors = [sum(bool(row["error"]) for row in run.values()) for run in runs]
        timeouts = [sum(row["timeout"] for row in run.values()) for run in runs]
        print(
            f"{name}: 정답 {sum(scores.values())}/{len(scores)} ({_fmt(summary['accuracy'])}), "
            f"HotpotQA {per_type['hotpotqa']}, SQuAD {per_type['squad2']} "
            f"({answerable}/{unanswerable}), GSM8K {per_type['gsm8k']}, "
            f"F1 {_fmt(summary['text_f1'])}, 호출 {_fmt(summary['budget_calls_per_question'], 2)} "
            f"({_fmt(summary['total_calls_per_question'], 2)}), "
            f"입력 {_fmt(summary['input_tokens_per_question'], 1)}, "
            f"출력 {_fmt(summary['output_tokens_per_question'], 1)}, "
            f"시간 {_fmt(summary['mean_latency_s'], 2)}s ({_fmt(summary['median_latency_s'], 2)}s), "
            f"VRAM {summary['max_vram_mib']} MiB, 라운드별 오류 {errors} 시간 초과 {timeouts}"
        )
    print("\n라운드별 평균 시간 (워밍업 제외):")
    for name, runs in main.items():
        per_round = [mean(row["latency_s"] for row in run.values() if not row["is_warmup"]) for run in runs]
        print(f"  {name}: " + ", ".join(f"{r} {t:.2f}s" for r, t in zip(ROUNDS, per_round)))
    print("\n## §3.1 부작용 지표 (3라운드 합계)")
    for name in ("p1", "m"):
        effects = _side_effects(main[name])
        print(f"{name}: " + ", ".join(f"{key}={_fmt(value)}" for key, value in effects.items()))
    truncated = Counter(
        (row["qid"], call["step"]) for run in main["m"] for row in run.values()
        for call in row["calls"] if call["truncated"]
    )
    print(f"m 잘림 (qid, step): {dict(truncated)}")
    # 3라운드 답이 같으므로 판정 결정 분포는 r1 기준으로 본다.
    decisions = Counter(tuple(row["decisions"] or ()) for row in main["m"][0].values())
    routes = Counter((row["type"], row["route"]) for row in main["m"][0].values())
    print(f"m 판정 결정 분포 (r1): {dict(decisions)}")
    print(f"m 경로 분포 (r1): {dict(routes)}")
    print()


def section_targets(main: dict[str, list[Run]], questions: Run) -> None:
    """§4·§4.1: print M/P1 ratios for the SPEC targets and McNemar tests by type."""
    print("## §4 SPEC 목표 (M / P1)")
    m, p1 = _summarize(main["m"], questions), _summarize(main["p1"], questions)
    print(f"정확도 Δ: {m['accuracy'] - p1['accuracy']:+.4f}")
    for key in (
        "budget_calls_per_question", "total_calls_per_question", "input_tokens_per_question",
        "output_tokens_per_question", "mean_latency_s", "median_latency_s",
    ):
        print(f"{key}: M {_fmt(m[key])} / P1 {_fmt(p1[key])} = ×{m[key] / p1[key]:.3f}")
    print("\n## §4.1 M 대 P1 양측 McNemar 정확 검정 (문항별 다수결)")
    m_scores, p1_scores = _scores(main["m"]), _scores(main["p1"])
    for kind in ("overall", *TYPES):
        result = mcnemar_exact(
            (m_scores[qid], p1_scores[qid])
            for qid in m_scores if kind == "overall" or questions[qid]["type"] == kind
        )
        print(f"{kind}: " + ", ".join(f"{key}={_fmt(value, 4)}" for key, value in result.items()))
    print()


def section_latency(main: dict[str, list[Run]], slow_n: int) -> None:
    """§5: break M/P1 latency down by segment and type, tail percentiles and slowest questions."""
    print("## §5 시간 미달 원인")
    for segment, types in SEGMENTS.items():
        parts = []
        for name in ("m", "p1"):
            rows = _cost_rows(main[name], types)
            times = [row["latency_s"] for row in rows]
            tokens = {
                kind: mean(_output_tokens(row) for row in rows if row["type"] == kind) for kind in types
            }
            parts.append(
                f"{name} {mean(times):.2f}s ({median(times):.2f}s), 출력 "
                + " · ".join(f"{kind} {value:.1f}" for kind, value in tokens.items())
            )
        ratio = mean(r["latency_s"] for r in _cost_rows(main["m"], types)) / mean(
            r["latency_s"] for r in _cost_rows(main["p1"], types)
        )
        print(f"{segment}: " + " | ".join(parts) + f" | 시간 ×{ratio:.2f}")

    print("\np90 (워밍업 제외):")
    for name in ("m", "p1"):
        pooled = _p90([row["latency_s"] for row in _cost_rows(main[name])])
        per_round = [
            _p90([row["latency_s"] for row in run.values() if not row["is_warmup"]]) for run in main[name]
        ]
        print(
            f"  {name}: 3라운드 합산 {pooled:.2f}s, "
            + ", ".join(f"{r} {value:.2f}s" for r, value in zip(ROUNDS, per_round))
        )

    # 가장 느린 문항을 latency 최댓값 기준으로 고르고, 그 문항들을 뺀 평균을 비교한다.
    slowest: dict[str, float] = {}
    for run in main["m"]:
        for row in run.values():
            slowest[row["qid"]] = max(slowest.get(row["qid"], 0.0), row["latency_s"])
    slow_qids = sorted(slowest, key=slowest.get, reverse=True)[:slow_n]
    print(f"\nm 가장 느린 {slow_n}문항:")
    for qid in slow_qids:
        rows = [run[qid] for run in main["m"]]
        print(
            f"  {qid}: " + " / ".join(f"{row['latency_s']:.1f}s" for row in rows)
            + f", route={rows[0]['route']}, n_calls={rows[0]['n_calls']}, "
            f"n_retries={rows[0]['n_retries']}, answer={rows[0]['answer']}, gold={rows[0]['gold']}, "
            f"correct={rows[0]['correct']}"
        )
    excluded = {
        name: mean(row["latency_s"] for row in _cost_rows(main[name]) if row["qid"] not in slow_qids)
        for name in ("m", "p1")
    }
    print(
        f"이 {slow_n}문항을 뺀 평균: m {excluded['m']:.2f}s, p1 {excluded['p1']:.2f}s "
        f"(×{excluded['m'] / excluded['p1']:.2f})"
    )
    print()


def section_errors(main: dict[str, list[Run]]) -> None:
    """§6: list every execution that ended in an error or timeout."""
    print("## §6 오류 · 시간 초과")
    for name, runs in main.items():
        failures = [
            (r, row["qid"], row["error"], row["timeout"], row["latency_s"], row["n_calls"], len(row["calls"]))
            for r, run in zip(ROUNDS, runs) for row in run.values() if row["error"] or row["timeout"]
        ]
        print(f"{name}: {len(failures)}건")
        for r, qid, error, timeout, latency, n_calls, n_recorded in failures:
            print(
                f"  {r} {qid}: timeout={timeout}, {latency:.2f}s, "
                f"n_calls={n_calls}, 기록된 호출={n_recorded}, error={error}"
            )
    print()


def main() -> None:
    """Load the three main rounds with the table loader's checks and print §1~§6."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--slow-n", type=int, default=2, help="§5에서 따로 볼 M의 가장 느린 문항 수")
    args = parser.parse_args()

    # Windows 콘솔(cp949)에서도 한글·기호가 깨지지 않게 한다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    questions = {row["qid"]: row for row in read_jsonl(ROOT / "data/frozen/eval.jsonl")}
    rounds = [args.runs_dir / "main" / r for r in ROUNDS]
    try:
        main_runs = {name: [_load_run(folder / f"{name}.jsonl", questions) for folder in rounds] for name in MAIN}
        for name, runs in main_runs.items():
            for r, run in zip(ROUNDS, runs):
                if run.keys() != questions.keys():
                    raise ValueError(f"main/{r}/{name}: expected all {len(questions)} questions")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"summarize_main: {exc}\n")

    section_meta(rounds)
    section_identity(main_runs)
    section_summary(main_runs, questions, rounds)
    section_targets(main_runs, questions)
    section_latency(main_runs, args.slow_n)
    section_errors(main_runs)


if __name__ == "__main__":
    main()
