import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

from thai_legal_rag.config import DEFAULT_TYPHOON_API_CONFIG
from thai_legal_rag.typhoon_api import Completion, TyphoonAPIGenerator
from thai_legal_rag.selector_ablation import (
    _condition_order, _evaluate_with_retries, _paired_deltas, _run_conditions, _summarize,
    load_paired_cases,
)


class SelectorAblationInputTests(unittest.TestCase):
    def write_run(self, directory: Path, rows: list[dict]) -> None:
        (directory / "manifest.json").write_text(
            json.dumps({"mode": "test", "dataset_revisions": {"test": "a" * 40}}), encoding="utf-8",
        )
        (directory / "retrieval_rows.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
        )

    def test_selects_deterministic_paired_questions_across_all_methods(self):
        rows = [
            {"question_id": f"test-{i:05}", "method": method, "question": f"Q{i}",
             "gold_ids": ["S00001"], "retrieved_ids": ["S00001"]}
            for i in range(1, 7)
            for method in ("R1", "R2")
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self.write_run(run_dir, rows)
            first = load_paired_cases(run_dir, limit=2)
            second = load_paired_cases(run_dir, limit=2)

        self.assertEqual([case.question_id for case in first], [case.question_id for case in second])
        self.assertEqual(len(first), 2)
        self.assertTrue(all(set(case.retrieved_by_method) == {"R1", "R2"} for case in first))

    def test_rejects_incomplete_or_duplicate_method_pairs(self):
        rows = [
            {"question_id": "test-00001", "method": "R1", "question": "Q", "gold_ids": ["S00001"],
             "retrieved_ids": ["S00001"]},
            {"question_id": "test-00001", "method": "R1", "question": "Q", "gold_ids": ["S00001"],
             "retrieved_ids": ["S00001"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self.write_run(run_dir, rows)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_paired_cases(run_dir, limit=1)

    def test_rejects_incomplete_method_pairs(self):
        rows = [
            {"question_id": "test-00001", "method": "R1", "question": "Q", "gold_ids": ["S00001"],
             "retrieved_ids": ["S00001"]},
            {"question_id": "test-00002", "method": "R1", "question": "Q2", "gold_ids": ["S00001"],
             "retrieved_ids": ["S00001"]},
            {"question_id": "test-00002", "method": "R2", "question": "Q2", "gold_ids": ["S00001"],
             "retrieved_ids": ["S00001"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self.write_run(run_dir, rows)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_paired_cases(run_dir, limit=1)

    def test_rejects_missing_retrieval_artifacts_and_nonpositive_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_paired_cases(run_dir, limit=1)
            self.write_run(run_dir, [])
            with self.assertRaises(ValueError):
                load_paired_cases(run_dir, limit=0)


class SelectorModeTests(unittest.TestCase):
    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return range(sum(len(message["content"]) for message in messages))

    def test_direct_mode_skips_only_selector_and_keeps_all_candidates(self):
        config = replace(DEFAULT_TYPHOON_API_CONFIG, min_request_interval_seconds=0)
        corpus = {
            "S00001": {"law_name": "กฎหมาย", "section_num": "1", "section_content": "ตัวบทหนึ่ง"},
            "S00002": {"law_name": "กฎหมาย", "section_num": "2", "section_content": "ตัวบทสอง"},
        }
        calls = []

        def complete(messages, max_tokens):
            calls.append((messages, max_tokens))
            content = "[S00001]" if max_tokens == config.selection_max_tokens else '{"answer":"ตอบได้","sources":[1]}'
            return Completion(content, "stop", 10, 5)

        outputs = {}
        for enabled in (True, False):
            generator = TyphoonAPIGenerator(
                object(), self.Tokenizer(), 1024, config, evidence_selection=enabled,
            )
            with patch.object(generator, "_complete", side_effect=complete):
                outputs[enabled] = list(generator.events(
                    "คำถาม", ["S00001", "S00002"], corpus, Event(),
                ))

        selected_calls = calls[:2]
        direct_call = calls[2][0]
        self.assertEqual([call[1] for call in calls], [config.selection_max_tokens, 1024, 1024])
        self.assertEqual(len(calls), 3)
        self.assertIn("ตัวบทหนึ่ง", selected_calls[0][0][1]["content"])
        self.assertIn("ตัวบทสอง", selected_calls[0][0][1]["content"])
        self.assertIn("ตัวบทหนึ่ง", direct_call[1]["content"])
        self.assertIn("ตัวบทสอง", direct_call[1]["content"])
        self.assertEqual(outputs[False][-1]["candidate_ids"], ["S00001", "S00002"])
        self.assertEqual(outputs[False][-1]["selected_ids"], ["S00001", "S00002"])
        self.assertIsNone(outputs[False][-1]["raw_selection"])

    def test_summary_reports_overall_and_per_retriever_results(self):
        rows = [
            {"method": "R1", "abstained": 0, "context_recall": 1.0, "gold_cited": 1,
             "generation_seconds": 2.0, "end_to_end_seconds": 3.0},
            {"method": "R2", "abstained": 1, "context_recall": 0.0, "gold_cited": 0,
             "generation_seconds": 1.0, "end_to_end_seconds": 1.5},
        ]
        summary = _summarize(rows)
        self.assertEqual(summary["overall"]["answers"], 2)
        self.assertEqual(summary["overall"]["abstention_rate"], 0.5)
        self.assertEqual(summary["by_method"]["R1"]["mean_prompt_gold_recall"], 1.0)
        self.assertEqual(summary["by_method"]["R2"]["gold_citation_rate"], 0.0)

    def test_paired_delta_requires_same_cases_and_is_direct_minus_select(self):
        select = [{"question_id": "q1", "method": "R1", "abstained": 1,
                   "context_recall": 0.0, "gold_cited": 0, "end_to_end_seconds": 4.0,
                   "condition_elapsed_seconds": 5.0}]
        direct = [{"question_id": "q1", "method": "R1", "abstained": 0,
                   "context_recall": 1.0, "gold_cited": 1, "end_to_end_seconds": 2.0,
                   "condition_elapsed_seconds": 3.5}]
        delta = _paired_deltas(select, direct)
        self.assertEqual(delta["overall"]["context_recall"], 1.0)
        self.assertEqual(delta["overall"]["abstained"], -1.0)
        self.assertEqual(delta["overall"]["end_to_end_seconds"], -1.5)
        with self.assertRaisesRegex(ValueError, "identical"):
            _paired_deltas(select, [])

    def test_condition_failure_is_recorded_and_next_condition_still_runs(self):
        attempted = []

        def evaluate(condition):
            attempted.append(condition)
            if condition == "select":
                raise RuntimeError("selection response exceeded token limit")
            return {"answer": "direct answer"}

        completed, failures = _run_conditions(evaluate, ("select", "direct"))

        self.assertEqual(attempted, ["select", "direct"])
        self.assertEqual(completed, {"direct": {"answer": "direct answer"}})
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0][0], "select")
        self.assertIn("token limit", str(failures[0][1]))

    def test_transient_runtime_failure_gets_one_retry_and_preserves_attempt_count(self):
        calls = 0

        def evaluate():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("temporary API timeout")
            return {"answer": "ok"}

        result, attempts, error = _evaluate_with_retries(
            evaluate, max_attempts=2, retry_delay_seconds=0,
        )

        self.assertEqual(result, {"answer": "ok"})
        self.assertEqual(attempts, 2)
        self.assertIsNone(error)
        self.assertEqual(calls, 2)

    def test_condition_order_is_counterbalanced(self):
        for method_index in range(4):
            first_arms = [_condition_order(question_index, method_index)[0] for question_index in range(40)]
            self.assertEqual(first_arms.count("select"), 20)
            self.assertEqual(first_arms.count("direct"), 20)


if __name__ == "__main__":
    unittest.main()
