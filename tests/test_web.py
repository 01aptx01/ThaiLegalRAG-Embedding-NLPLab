"""Verify the workspace API and the browser's NDJSON contract without loading models."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None
else:
    from thai_legal_rag.config import RetrievalConfig, WebConfig
    from thai_legal_rag.web import create_app


class Index:
    methods = {"r1": "R1 Binary BoW", "r2": "R2 TF-IDF"}
    corpus_revision = "fixture"
    corpus = {"S00001": {"law_name": "กฎหมาย", "section_num": "1", "section_content": "ตัวบท"}}

    def search(self, question, method, limit):
        return ["S00001"]


class Generator:
    model_id = "test-generator"

    def verify_answer(self, question, answer, citations):
        return True

    def events(self, question, retrieved_ids, corpus, cancelled):
        yield {"type": "delta", "text": "คำตอบ"}
        yield {
            "type": "result", "answer": "คำตอบ [S00001]", "cited_ids": ["S00001"],
            "prompt_ids": list(retrieved_ids), "omitted_ids": [],
        }


@unittest.skipUnless(TestClient is not None, "install the web extra to test the HTTP API")
class WorkspaceTests(unittest.TestCase):
    def test_custom_retrieval_config_controls_rank_and_generation_depth_and_status(self):
        class ExpandedIndex(Index):
            corpus = {
                "S00001": dict(Index.corpus["S00001"]),
                "S00002": {"law_name": "กฎหมาย", "section_num": "2", "section_content": "มาตราสอง"},
            }

            def __init__(self):
                self.limits = []

            def search(self, question, method, limit):
                self.limits.append(limit)
                return list(self.corpus)[:limit]

        class CaptureGenerator(Generator):
            def events(self, question, retrieved_ids, corpus, cancelled):
                self.retrieved_ids = list(retrieved_ids)
                yield from super().events(question, retrieved_ids, corpus, cancelled)

        index = ExpandedIndex()
        generator = CaptureGenerator()
        with tempfile.TemporaryDirectory() as tmp:
            frontend_dir = Path(tmp) / "frontend"
            (frontend_dir / "assets").mkdir(parents=True)
            config = WebConfig(
                index_dir=Path(tmp) / "unused-index",
                frontend_dir=frontend_dir,
                retrieval=RetrievalConfig(top_k=1, rank_k=2),
            )
            with TestClient(create_app(index=index, generator=generator, web_config=config)) as client:
                status = client.get("/api/status").json()
                response = client.post("/api/infer", json={
                    "question": "คำถาม", "methods": ["r1"], "generate": True,
                })

        self.assertEqual((status["top_k"], status["rank_k"]), (1, 2))
        self.assertEqual(index.limits, [2])
        self.assertEqual(generator.retrieved_ids, ["S00001"])
        self.assertEqual(response.status_code, 200)

    def test_rejected_answer_is_not_published(self):
        class RejectingGenerator(Generator):
            def verify_answer(self, question, answer, citations):
                return False

        with TestClient(create_app(index=Index(), generator=RejectingGenerator())) as client:
            response = client.post("/api/infer", json={
                "question": "เจตนาฆ่าโทษกี่ปี", "methods": ["r1"], "generate": True,
            })
        result = next(json.loads(line) for line in response.iter_lines() if '"type": "result"' in line)
        self.assertTrue(result["insufficient_data"])
        self.assertEqual(result["answer"], "หลักฐานไม่เพียงพอ")
        self.assertEqual(result["legal_citations"], [])
        self.assertEqual(result["answer_issue"], "unsupported_answer")
        self.assertNotIn("grounded_excerpt", result)

    def test_literal_statute_is_available_separately_from_generated_answer(self):
        class CopyingGenerator(Generator):
            def events(self, question, retrieved_ids, corpus, cancelled):
                yield {
                    "type": "result",
                    "raw_answer": "[S00001] ตัวบท",
                    "prompt_ids": list(retrieved_ids),
                }

        with TestClient(create_app(index=Index(), generator=CopyingGenerator())) as client:
            response = client.post("/api/infer", json={"question": "คำถาม", "methods": ["r1"]})
        result = next(event for line in response.iter_lines() if (event := json.loads(line))["type"] == "result")
        self.assertTrue(result["insufficient_data"])
        self.assertEqual(result["legal_citations"], [])
        self.assertEqual(result["grounded_excerpt"], {
            "id": "S00001", "law_name": "กฎหมาย", "section_num": "1", "text": "ตัวบท",
        })

    def test_rejected_summary_can_display_only_an_exact_source_paragraph(self):
        class TwoParagraphIndex(Index):
            corpus = {
                "S00001": dict(Index.corpus["S00001"], section_content="ข้อความแรก\nข้อความที่สอง"),
                "S00002": {"law_name": "กฎหมาย", "section_num": "2", "section_content": "ข้อความจากอีกมาตรา"},
            }

            def search(self, question, method, limit):
                return list(self.corpus)

        class RejectingGenerator(Generator):
            def events(self, question, retrieved_ids, corpus, cancelled):
                yield {
                    "type": "result",
                    "raw_answer": '{"answer": "ข้อความที่สอง", "sources": [1, 2]}',
                    "draft_answer": "ข้อความที่สอง [S00001] [S00002]",
                    "prompt_ids": list(retrieved_ids),
                }

            def verify_answer(self, *_):
                return False

        with TestClient(create_app(index=TwoParagraphIndex(), generator=RejectingGenerator())) as client:
            response = client.post("/api/infer", json={"question": "คำถาม", "methods": ["r1"]})
        result = next(event for line in response.iter_lines() if (event := json.loads(line))["type"] == "result")
        self.assertEqual(result["answer_issue"], "unsupported_answer")
        self.assertEqual(result["legal_citations"], [])
        self.assertEqual(result["grounded_excerpt"], {
            "id": "S00001", "law_name": "กฎหมาย", "section_num": "1", "text": "ข้อความที่สอง",
        })

    def test_invalid_and_missing_citations_have_distinct_reasons(self):
        class DraftGenerator(Generator):
            def verify_answer(self, *args):
                raise AssertionError("Rejection must happen before semantic verification")

            def events(self, question, retrieved_ids, corpus, cancelled):
                yield {"type": "result", "raw_answer": question + " คำตอบ", "prompt_ids": ["S00001"]}

        with TestClient(create_app(index=Index(), generator=DraftGenerator())) as client:
            for question, issue in [("ทดสอบ", "missing_citations"), ("ทดสอบ [S99999]", "invalid_citations")]:
                with self.subTest(issue=issue):
                    response = client.post("/api/infer", json={"question": question, "methods": ["r1"]})
                    events = [json.loads(line) for line in response.iter_lines()]
                    self.assertEqual(events[1]["answer_issue"], issue)
                    self.assertEqual(events[1]["legal_citations"], [])

    def test_streams_retrieval_before_generation_for_each_selected_method(self):
        with TestClient(create_app(index=Index(), generator=Generator())) as client:
            self.assertEqual(client.get("/api/status").json()["corpus_size"], 1)
            response = client.post("/api/infer", json={
                "question": " คำถาม ", "methods": ["r2", "r1"], "generate": True,
            })
        self.assertEqual(response.status_code, 200)
        self.assertIn("application/x-ndjson", response.headers["content-type"])
        events = [json.loads(line) for line in response.iter_lines()]
        self.assertEqual([event["type"] for event in events], [
            "retrieval", "delta", "result", "retrieval", "delta", "result", "done",
        ])
        self.assertEqual(events[0]["method"], "r2")
        self.assertEqual(events[0]["evidence"][0]["text"], "ตัวบท")
        self.assertEqual(events[2]["question"], "คำถาม")
        self.assertEqual(events[2]["answer"], "คำตอบ [S00001]")
        self.assertEqual(events[2]["raw_answer"], "คำตอบ [S00001]")
        self.assertFalse(events[2]["insufficient_data"])
        self.assertEqual(events[2]["legal_citations"], [{
            "id": "S00001", "law_name": "กฎหมาย", "section_num": "1", "text": "ตัวบท",
        }])
        self.assertEqual(events[5]["cited_ids"], ["S00001"])

    def test_validates_unavailable_methods_and_generation(self):
        with TestClient(create_app(index=Index())) as client:
            self.assertEqual(client.post("/api/infer", json={
                "question": "คำถาม", "methods": ["r3"], "generate": False,
            }).status_code, 422)
            self.assertEqual(client.post("/api/infer", json={
                "question": "คำถาม", "methods": ["r1"], "generate": True,
            }).status_code, 409)
            response = client.post("/api/infer", json={
                "question": "คำถาม", "methods": ["r1"], "generate": False,
            })
        events = [json.loads(line) for line in response.iter_lines()]
        self.assertEqual(events[1]["question"], "คำถาม")
        self.assertIsNone(events[1]["answer"])
        self.assertIsNone(events[1]["raw_answer"])
        self.assertIsNone(events[1]["insufficient_data"])
        self.assertEqual(events[1]["legal_citations"], [])

    def test_scaffold_only_failure_is_canonical_abstention_but_raw_is_retained(self):
        class BrokenGenerator:
            model_id = "test-generator"

            def events(self, question, retrieved_ids, corpus, cancelled):
                yield {
                    "type": "result",
                    "raw_answer": f"คำถาม\n{question}\nตัวบท\n[S00001] ตัวบท",
                    "prompt_ids": ["S00001"],
                    "omitted_ids": [],
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "generation_ms": 10.0,
                    "ttft_ms": 2.0,
                }

        with TestClient(create_app(index=Index(), generator=BrokenGenerator())) as client:
            response = client.post("/api/infer", json={
                "question": "คำถาม", "methods": ["r1"], "generate": True,
            })
        events = [json.loads(line) for line in response.iter_lines()]
        result = events[1]
        self.assertEqual(result["question"], "คำถาม")
        self.assertEqual(result["answer"], "หลักฐานไม่เพียงพอ")
        self.assertEqual(result["raw_answer"], "คำถาม\nคำถาม\nตัวบท\n[S00001] ตัวบท")
        self.assertTrue(result["insufficient_data"])
        self.assertEqual(result["legal_citations"], [])
        self.assertEqual(result["cited_ids"], ["S00001"])

    def test_evaluation_uses_an_existing_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "retrieval_summary.csv").write_text("method,recall_at_5\nR1,0.8\n")
            (run / "manifest.json").write_text('{"mode":"pilot"}')
            with TestClient(create_app(evaluation_dir=run)) as client:
                self.assertEqual(client.get("/api/evaluate").json(), {
                    "mode": "pilot", "rows": [{"method": "R1", "recall_at_5": "0.8"}],
                })
