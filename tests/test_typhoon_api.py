"""Exercise hosted generation through the workspace API without using a live key."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

try:
    import httpx
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None
else:
    from thai_legal_rag.config import DEFAULT_TYPHOON_API_CONFIG
    from thai_legal_rag import typhoon_api
    from thai_legal_rag.web import create_app


class Index:
    methods = {method: method.upper() for method in ("r1", "r2", "r3", "r4")}
    corpus_revision = "fixture"
    corpus = {
        f"S{i:05}": {"law_name": "กฎหมาย", "section_num": str(i), "section_content": f"ตัวบทมาตรา {i}"}
        for i in range(1, 7)
    }

    def search(self, question, method, limit):
        ids = list(self.corpus)
        offset = int(method[1]) - 1
        return (ids[offset:] + ids[:offset])[:limit]


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return range(sum(len(message["content"]) for message in messages))


def completion(content, reason="stop"):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 71, "completion_tokens": 12},
    })


@unittest.skipIf(TestClient is None, "web dependencies are not installed")
class TyphoonAPIWebTests(unittest.TestCase):
    def infer(self, index, respond):
        config = replace(DEFAULT_TYPHOON_API_CONFIG, min_request_interval_seconds=0)
        with httpx.Client(transport=httpx.MockTransport(respond)) as api:
            generator = typhoon_api.TyphoonAPIGenerator(api, Tokenizer(), 1024, config)
            with TestClient(create_app(index=index, generator=generator)) as client:
                response = client.post("/api/infer", json={"question": "คำถาม", "methods": ["r1"]})
        self.assertEqual(response.status_code, 200)
        return [json.loads(line) for line in response.iter_lines()]

    def test_selector_accepts_spaced_numeric_json_and_maps_to_statute(self):
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return completion(("[ 1 ]", '{"answer":"คำตอบจากหลักฐาน","sources":[1]}', "YES")[len(requests) - 1])

        events = self.infer(Index(), respond)
        self.assertEqual([event["type"] for event in events], ["retrieval", "result", "done"])
        result = events[1]
        self.assertEqual(result["selected_ids"], ["S00001"])
        self.assertEqual(result["prompt_ids"], ["S00001"])
        self.assertEqual([row["id"] for row in result["legal_citations"]], ["S00001"])
        self.assertEqual(result["raw_selection"], "[ 1 ]")
        self.assertEqual(result["candidate_source_ids"]["1"], "S00001")
        prompt = requests[0]["messages"][1]["content"]
        self.assertIn("[1] ตัวบทมาตรา 1", prompt)
        self.assertIn("[5] ตัวบทมาตรา 5", prompt)
        self.assertNotIn("[S00001]", prompt)
        answer_prompt = requests[1]["messages"][0]["content"]
        self.assertIn('[1] ... มาตรา 824', answer_prompt)
        self.assertIn('"sources": [1]', answer_prompt)

    def test_verifier_accepts_yes_with_a_terminal_period_only(self):
        config = replace(DEFAULT_TYPHOON_API_CONFIG, min_request_interval_seconds=0)

        for response, expected in (("YES", True), ("YES.", True), ("YES. รองรับ", False), ("NO", False)):
            with self.subTest(response=response):
                with httpx.Client(transport=httpx.MockTransport(lambda request: completion(response))) as api:
                    generator = typhoon_api.TyphoonAPIGenerator(api, Tokenizer(), 1024, config)
                    self.assertEqual(generator.verify_answer("คำถาม", "คำตอบ [S00001]", [
                        {"id": "S00001", "text": "ตัวบท"},
                    ]), expected)

    def test_selector_distinguishes_abstention_malformed_and_unshown_sources(self):
        cases = (
            ("[]", "no_relevant_evidence"),
            ("[true]", "invalid_selection"),
            ('["1"]', "invalid_selection"),
            ("[1.0]", "invalid_selection"),
            ("[1", "invalid_selection"),
            ('{"sources":[1]}', "invalid_selection"),
            ("[1, 99]", "invalid_selection_source"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                requests = []

                def respond(request):
                    requests.append(request)
                    return completion(raw)

                events = self.infer(Index(), respond)
                self.assertEqual([event["type"] for event in events], ["retrieval", "result", "done"])
                result = events[1]
                self.assertEqual(result["answer_issue"], expected)
                self.assertEqual(result["selected_ids"], [])
                self.assertEqual(result["prompt_ids"], [])
                self.assertIsNone(result["raw_answer"])
                self.assertEqual(len(requests), 1)

    def test_selector_preserves_rank_and_rejects_a_number_skipped_by_packing(self):
        index = Index()
        large = {**index.corpus["S00002"], "section_content": "ก" * typhoon_api.MAX_INPUT_TOKENS}
        index.corpus = {**index.corpus, "S00002": large}
        for raw, expected_ids, issue in (
            ("[3, 1, 3]", ["S00001", "S00003"], None),
            ("[2]", [], "invalid_selection_source"),
        ):
            with self.subTest(raw=raw):
                requests = []

                def respond(request):
                    requests.append(json.loads(request.content))
                    replies = (raw, '{"answer":"คำตอบจากหลักฐาน","sources":[2]}', "YES")
                    return completion(replies[len(requests) - 1])

                events = self.infer(index, respond)
                self.assertEqual([event["type"] for event in events], ["retrieval", "result", "done"])
                result = events[1]
                self.assertEqual(result["selected_ids"], expected_ids)
                self.assertEqual(result["prompt_ids"], expected_ids)
                self.assertEqual(result["answer_issue"], issue)
                self.assertEqual(result["candidate_source_ids"], {
                    "1": "S00001", "3": "S00003", "4": "S00004", "5": "S00005",
                })
                self.assertIn("S00002", result["omitted_ids"])
                self.assertNotIn("[2]", requests[0]["messages"][1]["content"])
                if expected_ids:
                    self.assertIn("[2] ตัวบทมาตรา 3", requests[1]["messages"][1]["content"])
                    self.assertEqual([row["id"] for row in result["legal_citations"]], ["S00003"])
                else:
                    self.assertEqual(len(requests), 1)

    def test_selector_skips_api_when_no_statute_fits(self):
        index = Index()
        index.corpus = {
            sid: {**row, "section_content": "ก" * typhoon_api.MAX_INPUT_TOKENS}
            for sid, row in index.corpus.items()
        }

        def respond(request):
            self.fail("Typhoon was called with no evidence")

        events = self.infer(index, respond)
        self.assertEqual([event["type"] for event in events], ["retrieval", "result", "done"])
        self.assertEqual(events[1]["answer_issue"], "no_evidence")
        self.assertEqual(events[1].get("candidate_source_ids"), {})
        self.assertIsNone(events[1]["raw_selection"])

    def test_custom_api_config_drives_request_endpoint_model_phase_cap_and_temperature(self):
        seen = []
        config = replace(
            DEFAULT_TYPHOON_API_CONFIG,
            model_id="fixture-model",
            endpoint="https://fixture.invalid/chat/completions",
            selection_max_tokens=17,
            temperature=0.4,
            min_request_interval_seconds=0,
        )

        def respond(request):
            seen.append(request)
            return completion("[]")

        with httpx.Client(transport=httpx.MockTransport(respond)) as api:
            generator = typhoon_api.TyphoonAPIGenerator(api, Tokenizer(), 1024, config)
            generator._complete([{"role": "user", "content": "fixture"}], config.selection_max_tokens)

        self.assertEqual(str(seen[0].url), config.endpoint)
        body = json.loads(seen[0].content)
        self.assertEqual(body["model"], config.model_id)
        self.assertEqual(body["max_tokens"], config.selection_max_tokens)
        self.assertEqual(body["temperature"], config.temperature)

    def test_comparison_uses_each_methods_top_five_and_retries_a_truncated_answer(self):
        requests = []
        index = Index()

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            self.assertEqual((str(request.url), request.headers["Authorization"]),
                             (typhoon_api.API_URL, "Bearer fixture-key"))
            self.assertEqual((body["model"], body["temperature"]), (typhoon_api.MODEL_ID, 0))
            limit = body["max_tokens"]
            if limit == 128:
                content = body["messages"][1]["content"].split("ตัวบท\n", 1)[1]
                for number in range(1, 6):
                    self.assertIn(f"[{number}] ตัวบทมาตรา", content)
                return completion("[1]")
            if limit == 32:
                return completion("YES")
            if len(requests) == 2:
                return completion('{"answer":"ตอบ', "length")
            return completion('{"answer":"คำตอบจากหลักฐาน","sources":[1]}')

        with httpx.Client(transport=httpx.MockTransport(respond), headers={"Authorization": "Bearer fixture-key"}) as api:
            generator = typhoon_api.TyphoonAPIGenerator(api, Tokenizer(), typhoon_api.DEFAULT_MAX_NEW_TOKENS)
            with TestClient(create_app(index=index, generator=generator)) as client, patch.object(typhoon_api, "sleep"):
                response = client.post("/api/infer", json={"question": "คำถาม", "methods": list(index.methods)})
        events = [json.loads(line) for line in response.iter_lines()]
        results = [event for event in events if event["type"] == "result"]
        self.assertEqual([event["cited_ids"] for event in results], [[f"S{i:05}"] for i in range(1, 5)])
        self.assertEqual([event["input_tokens"] for event in results], [71] * 4)
        self.assertEqual([body["max_tokens"] for body in requests[:4]], [128, 1024, 1536, 32])

    def test_skips_a_whole_oversized_statute_and_reports_rate_limit_as_error(self):
        index = Index()
        large = {**index.corpus["S00001"], "section_content": "ก" * typhoon_api.MAX_INPUT_TOKENS}
        index.corpus = {**index.corpus, "S00001": large}

        def respond(request):
            messages = json.loads(request.content)["messages"]
            self.assertNotIn("[1] ", messages[1]["content"])
            self.assertIn("[2] ตัวบทมาตรา 2", messages[1]["content"])
            return httpx.Response(429)

        with httpx.Client(transport=httpx.MockTransport(respond)) as api:
            generator = typhoon_api.TyphoonAPIGenerator(api, Tokenizer(), 1024)
            with TestClient(create_app(index=index, generator=generator)) as client:
                response = client.post("/api/infer", json={"question": "คำถาม", "methods": ["r1"]})
        events = [json.loads(line) for line in response.iter_lines()]
        self.assertEqual([event["type"] for event in events], ["retrieval", "error", "done"])
        self.assertIn("โควตา", events[1]["message"])

    def test_missing_key_keeps_retrieval_available(self):
        with (
            patch.dict(os.environ, {typhoon_api.API_KEY_ENV: ""}),
            patch("thai_legal_rag.inference_index.InferenceIndex.load", return_value=Index()),
            TestClient(create_app(index_dir=Path("unused"))) as client,
        ):
            status = client.get("/api/status").json()
            self.assertTrue(status["ready"])
            self.assertIsNone(status["generator"])
            self.assertIn(typhoon_api.API_KEY_ENV, status["generator_hint"])
            response = client.post("/api/infer", json={"question": "คำถาม", "methods": ["r1"], "generate": False})
        self.assertEqual(response.status_code, 200)
