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
                self.assertEqual(content.count("[S"), 5)
                return completion(content.split()[0])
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
            self.assertNotIn("[S00001]", messages[1]["content"])
            self.assertIn("[S00002]", messages[1]["content"])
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
