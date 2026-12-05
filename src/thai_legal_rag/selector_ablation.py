"""Run a paired ablation of the LLM evidence-selection stage."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Any

from dotenv import load_dotenv

from .benchmark_generation import evaluate_case
from .config import DEFAULT_TYPHOON_API_CONFIG, RunConfig
from .typhoon_api import TyphoonAPIGenerator

logger = logging.getLogger(__name__)
QUESTION_ID_RE = re.compile(r"^test-(\d+)$")


@dataclass(frozen=True)
class RetrievalCase:
    question_id: str
    question: str
    gold_ids: tuple[str, ...]
    retrieved_by_method: dict[str, tuple[str, ...]]


def load_paired_cases(run_dir: Path, limit: int) -> list[RetrievalCase]:
    """Load deterministic question cases that have results for every method."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    rows_path = run_dir / "retrieval_rows.jsonl"
    if not manifest_path.is_file() or not rows_path.is_file():
        raise FileNotFoundError(f"Expected manifest.json and retrieval_rows.jsonl in {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("mode") != "test" or not isinstance(manifest.get("dataset_revisions", {}).get("test"), str):
        raise ValueError("retrieval run must include a test mode and pinned test dataset revision")

    rows_by_question: dict[str, dict[str, dict[str, Any]]] = {}
    with rows_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid retrieval JSON at line {line_number}") from exc
            question_id, method = row.get("question_id"), row.get("method")
            if not isinstance(question_id, str) or not QUESTION_ID_RE.fullmatch(question_id):
                raise ValueError(f"Invalid test question_id at line {line_number}")
            if not isinstance(method, str) or not method:
                raise ValueError(f"Missing retrieval method at line {line_number}")
            if not isinstance(row.get("question"), str) or not isinstance(row.get("gold_ids"), list) or not isinstance(row.get("retrieved_ids"), list):
                raise ValueError(f"Malformed retrieval row at line {line_number}")
            methods = rows_by_question.setdefault(question_id, {})
            if method in methods:
                raise ValueError(f"duplicate question/method row: {question_id} / {method}")
            methods[method] = row

    if not rows_by_question:
        raise ValueError("retrieval_rows.jsonl contains no rows")
    method_set = set().union(*(set(rows) for rows in rows_by_question.values()))
    paired_ids = []
    for question_id, methods in rows_by_question.items():
        if set(methods) != method_set:
            raise ValueError(f"incomplete question/method pair: {question_id}")
        ordered = list(methods.values())
        first = ordered[0]
        if any(row["question"] != first["question"] or row["gold_ids"] != first["gold_ids"] for row in ordered[1:]):
            raise ValueError(f"question/gold mismatch across methods for {question_id}")
        paired_ids.append(question_id)
    paired_ids.sort(key=lambda item: int(QUESTION_ID_RE.fullmatch(item).group(1)))
    if not paired_ids:
        raise ValueError("no question IDs have complete retrieval results for every method")

    count = min(limit, len(paired_ids))
    positions = [int((i + 0.5) * len(paired_ids) / count) for i in range(count)]
    selected_ids = [paired_ids[position] for position in positions]
    cases = []
    for question_id in selected_ids:
        methods = rows_by_question[question_id]
        first = next(iter(methods.values()))
        cases.append(RetrievalCase(
            question_id=question_id,
            question=first["question"],
            gold_ids=tuple(first["gold_ids"]),
            retrieved_by_method={method: tuple(row["retrieved_ids"]) for method, row in methods.items()},
        ))
    return cases


def _load_reference_answers(cases: list[RetrievalCase], revision: str) -> dict[str, str]:
    from datasets import load_dataset

    dataset = load_dataset("VISAI-AI/nitibench", split="ccl", revision=revision)
    references = {}
    for case in cases:
        match = QUESTION_ID_RE.fullmatch(case.question_id)
        assert match is not None
        row_number = int(match.group(1)) - 1
        if row_number >= len(dataset):
            raise ValueError(f"Question ID is outside the pinned dataset: {case.question_id}")
        row = dataset[row_number]
        if str(row.get("question", "")).strip() != case.question.strip():
            raise ValueError(f"Question text does not match pinned dataset for {case.question_id}")
        references[case.question_id] = str(row.get("reference_answer") or "")
    return references


def _run_conditions(evaluate, conditions: tuple[str, ...]):
    """Run every condition, retaining successes and collecting per-condition errors."""
    completed = {}
    failures = []
    for condition in conditions:
        try:
            completed[condition] = evaluate(condition)
        except Exception as exc:
            failures.append((condition, exc))
    return completed, failures


def _condition_order(question_index: int, method_index: int) -> tuple[str, str]:
    """Alternate which condition starts across questions within each retriever."""
    return ("select", "direct") if (question_index + method_index) % 2 == 0 else ("direct", "select")


def _evaluate_with_retries(evaluate, *, max_attempts: int = 2, retry_delay_seconds: float = 1.0):
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    if retry_delay_seconds < 0:
        raise ValueError("retry_delay_seconds must not be negative")
    last_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            return evaluate(), attempt, None
        except RuntimeError as exc:
            last_error = exc
            if attempt < max_attempts and retry_delay_seconds:
                time.sleep(retry_delay_seconds)
    return None, max_attempts, last_error


def run_ablation(run_dir: Path, output_dir: Path, *, limit: int = 2) -> Path:
    """Run selector and direct-answer conditions over paired saved retrievals."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    cases = load_paired_cases(run_dir, limit)
    references = _load_reference_answers(cases, manifest["dataset_revisions"]["test"])
    corpus_path = run_dir / "corpus.json"
    if not corpus_path.is_file():
        candidates = [Path(manifest.get("index_source", "inference_index")) / "corpus.json", Path("inference_index/corpus.json")]
        corpus_path = next((candidate for candidate in candidates if candidate.is_file()), candidates[-1])
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Could not find corpus.json in run or index: {corpus_path}")
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    generator = TyphoonAPIGenerator.load(
        DEFAULT_TYPHOON_API_CONFIG.default_max_new_tokens,
        evidence_selection=True,
    )
    if generator is None:
        raise ValueError("Set TYPHOON_API_KEY to run the selector ablation")
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    arms: dict[str, list[dict[str, Any]]] = {"select": [], "direct": []}
    calls_by_arm: dict[str, int] = {}
    attempts_by_arm: dict[str, int] = {}
    failed_cases = []
    condition_order_counts = {"select_first": 0, "direct_first": 0}
    methods = tuple(sorted(cases[0].retrieved_by_method))
    try:
        for question_index, case in enumerate(cases):
            for method_index, method in enumerate(methods):
                retrieved_ids = case.retrieved_by_method[method]
                order = _condition_order(question_index, method_index)
                order_name = "select_first" if order[0] == "select" else "direct_first"
                condition_order_counts[order_name] += 1
                attempts_for_pair = {}
                def evaluate_arm(arm):
                    calls_before = generator.api_calls
                    generator.evidence_selection = arm == "select"
                    condition_started = time.perf_counter()
                    try:
                        result, attempts, error = _evaluate_with_retries(
                            lambda: evaluate_case(
                                generator, case.question_id, case.question, references[case.question_id],
                                method, list(retrieved_ids), list(case.gold_ids), corpus, RunConfig(),
                                run_label=f"selector-ablation-{arm}",
                            ),
                            max_attempts=2,
                        )
                        attempts_for_pair[arm] = attempts
                        attempts_by_arm[arm] = attempts_by_arm.get(arm, 0) + attempts
                        if error is not None:
                            raise error
                        result["experiment_attempts"] = attempts
                        result["condition_elapsed_seconds"] = time.perf_counter() - condition_started
                        result["condition_order"] = list(order)
                        return result
                    finally:
                        calls_by_arm[arm] = calls_by_arm.get(arm, 0) + generator.api_calls - calls_before

                completed, failures = _run_conditions(evaluate_arm, order)
                for arm, result in completed.items():
                    arms[arm].append(result)
                for arm, error in failures:
                    failed_cases.append({
                        "question_id": case.question_id,
                        "method": method,
                        "condition": arm,
                        "condition_order": list(order),
                        "attempts": attempts_for_pair.get(arm, 0),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    })
                logger.info(
                    "%s / %s finished: select=%s, direct=%s",
                    case.question_id,
                    method,
                    "ok" if "select" in completed else "failed",
                    "ok" if "direct" in completed else "failed",
                )
    finally:
        generator.close()

    for arm, rows in arms.items():
        path = output_dir / f"{arm}_answers.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    select_by_case = {(row["question_id"], row["method"]): row for row in arms["select"]}
    direct_by_case = {(row["question_id"], row["method"]): row for row in arms["direct"]}
    paired_keys = select_by_case.keys() & direct_by_case.keys()
    paired_select = [row for key, row in select_by_case.items() if key in paired_keys]
    paired_direct = [row for key, row in direct_by_case.items() if key in paired_keys]
    summary = {
        "retrieval_run": str(run_dir),
        "dataset_revisions": manifest.get("dataset_revisions"),
        "corpus_revision": manifest.get("dataset_revisions", {}).get("corpus"),
        "bge_revision": manifest.get("bge_revision"),
        "question_ids": [case.question_id for case in cases],
        "requested_paired_cases": len(cases) * len(cases[0].retrieved_by_method),
        "paired_cases_completed": len(paired_keys),
        "successful_answers_by_condition": {arm: len(rows) for arm, rows in arms.items()},
        "retrievers": list(cases[0].retrieved_by_method),
        "api_calls": sum(calls_by_arm.values()),
        "api_calls_by_condition": calls_by_arm,
        "attempts_by_condition": attempts_by_arm,
        "condition_order_counts": condition_order_counts,
        "failures": len(failed_cases),
        "failed_cases": failed_cases,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "model": generator.model_id,
        "conditions": {"select": _summarize(paired_select), "direct": _summarize(paired_direct)},
        "direct_minus_select": _paired_deltas(paired_select, paired_direct),
        "human_review": "Score paired answers blind to condition using the generated review template.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_review_template(output_dir, arms, corpus)
    return output_dir


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def metrics(group: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(group)
        return {
            "answers": count,
            "abstention_rate": sum(row["abstained"] for row in group) / count if count else None,
            "mean_prompt_gold_recall": sum(row["context_recall"] for row in group) / count if count else None,
            "gold_citation_rate": sum(row["gold_cited"] for row in group) / count if count else None,
            "mean_generation_seconds": sum(row["generation_seconds"] or 0 for row in group) / count if count else None,
            "mean_end_to_end_seconds": sum(
                row.get("condition_elapsed_seconds", row["end_to_end_seconds"]) for row in group
            ) / count if count else None,
        }

    methods = dict.fromkeys(row["method"] for row in rows)
    return {
        "overall": metrics(rows),
        "by_method": {
            method: metrics([row for row in rows if row["method"] == method])
            for method in methods
        },
    }


def _paired_deltas(selected_rows: list[dict[str, Any]], direct_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return direct-minus-selection deltas over matching question/method pairs."""
    metrics = ("abstained", "context_recall", "gold_cited", "end_to_end_seconds")
    selected = {(row["question_id"], row["method"]): row for row in selected_rows}
    direct = {(row["question_id"], row["method"]): row for row in direct_rows}
    if selected.keys() != direct.keys():
        raise ValueError("selector conditions do not contain identical question/method pairs")
    keys = list(selected)

    def value(row, name):
        if name == "end_to_end_seconds":
            return row.get("condition_elapsed_seconds", row[name])
        return row[name]

    by_method = {}
    for method in dict.fromkeys(method for _, method in keys):
        method_keys = [key for key in keys if key[1] == method]
        by_method[method] = {
            name: sum(value(direct[key], name) - value(selected[key], name) for key in method_keys) / len(method_keys)
            for name in metrics
        }
    return {
        "overall": {
            name: sum(value(direct[key], name) - value(selected[key], name) for key in keys) / len(keys)
            for name in metrics
        } if keys else {},
        "by_method": by_method,
    }


def _write_review_template(output_dir: Path, arms: dict[str, list[dict[str, Any]]], corpus) -> None:
    import csv

    rows = []
    for arm, cases in arms.items():
        for row in cases:
            import hashlib
            rows.append({
                "review_id": hashlib.sha256(f"{arm}|{row['question_id']}|{row['method']}".encode()).hexdigest()[:16],
                "question_id": row["question_id"], "method": row["method"],
                "question": row["question"], "reference_answer": row["reference_answer"],
                "answer": row["answer"], "cited_ids": ",".join(row["cited_ids"]),
                "context_text": "\n\n".join(
                    f"[{sid}] {corpus[sid]['section_content']}" for sid in row["prompt_ids"]
                ),
                "coverage": "", "contradiction": "", "citation_support": "", "note": "",
            })
    rows.sort(key=lambda row: row["review_id"])
    keys = list(rows[0]) if rows else []
    import random

    random.Random(42).shuffle(rows)
    with (output_dir / "review_template.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "review_guide.md").write_text(
        "# แนวทางให้คะแนนคำตอบแบบ blind\n\n"
        "ให้คะแนนแต่ละแถวโดยยังไม่พยายามเดาว่าเป็นเงื่อนไขใด แล้วกรอกตัวเลข 0–2 ในคอลัมน์ `coverage`, `contradiction` และ `citation_support`\n\n"
        "- `coverage`: 0 = ขาดประเด็นหลัก, 1 = ตอบได้บางส่วน, 2 = ครอบคลุมประเด็นที่คำถามถาม\n"
        "- `contradiction`: 0 = ไม่พบข้อความขัดแย้ง, 1 = มีจุดน่าสงสัยหรือขัดกันบางส่วน, 2 = มีข้อความสำคัญขัดกับบทกฎหมายหรือคำตอบอ้างอิง\n"
        "- `citation_support`: 0 = ไม่มีบทอ้างหรือบทอ้างไม่รองรับ, 1 = รองรับบางข้อ, 2 = บทที่อ้างรองรับข้อสรุปสำคัญทั้งหมด\n\n"
        "ใช้ `note` ระบุเหตุผลสั้น ๆ โดยดูทั้งคำถาม คำตอบ บทอ้างอิง และข้อความตัวบทใน `context_text` หากไม่แน่ใจให้เขียนข้อสงสัยไว้แทนการเดา\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    parser = argparse.ArgumentParser(description="Run a paired selector ablation from a saved retrieval run.")
    parser.add_argument("run_dir", type=Path, help="directory with manifest.json and retrieval_rows.jsonl")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int, default=2, help="number of paired questions; default: 2")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or Path("rag_results") / "selector_ablation" / datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        result = run_ablation(args.run_dir, output_dir, limit=args.limit)
    except Exception as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        return 1
    print(f"Completed selector ablation: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
