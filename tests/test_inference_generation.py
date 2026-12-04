import contextlib
import queue
import sys
import threading
import types
import unittest

from thai_legal_rag import generation
from thai_legal_rag.inference_generation import (
    LIVE_SYSTEM_PROMPT,
    LiveGenerator,
    canonicalize_answer,
    citation_audit,
    extract_answer_body,
    grounded_excerpt,
    resolve_draft,
)


class FakeTensor:
    def __init__(self, length, device=None):
        self.shape = (1, length) if isinstance(length, int) else (1, len(length))
        self.device = device
        self.values = None if isinstance(length, int) else length

    def to(self, device):
        return FakeTensor(self.shape[-1], device)

    def __getitem__(self, index):
        return FakeTensor(self.values or [0])

    def tolist(self):
        return self.values or [0]


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, **kwargs):
        self.prompts.append(messages)
        text = " ".join(message["content"] for message in messages)
        return FakeTensor(len(text.split()))

    def decode(self, tokens, **kwargs):
        if tokens.tolist() == [1]:
            return "[S00001]"
        return "ตอบตาม [S00001] และ [S99999]"


class InferenceGenerationTests(unittest.TestCase):
    def test_grounded_excerpt_requires_an_exact_passage_with_an_allowed_source(self):
        row = {"law_name": "กฎหมาย", "section_num": "1", "section_content": "กฎหมาย มาตรา 1\nใช้สิบห้าปี"}
        corpus = {"S00001": row}
        self.assertEqual(
            grounded_excerpt("[S00001] กฎหมาย มาตรา 1 ใช้สิบห้าปี", ["S00001"], corpus)["text"],
            row["section_content"],
        )
        self.assertIsNone(grounded_excerpt("[S00001] ใช้สิบหกปี", ["S00001"], corpus))
        self.assertIsNone(grounded_excerpt("[S00001] ใช้สิบห้าปี", [], corpus))
        self.assertIsNone(grounded_excerpt("[S00001] กฎหมาย มาตรา 1", ["S00001"], corpus))

    def setUp(self):
        self.previous = {name: sys.modules.get(name) for name in ("torch", "transformers")}
        torch = types.ModuleType("torch")
        torch.is_tensor = lambda value: isinstance(value, FakeTensor)
        torch.ones_like = lambda value: value
        torch.inference_mode = contextlib.nullcontext
        sys.modules["torch"] = torch

        class StoppingCriteria:
            pass

        class StoppingCriteriaList(list):
            pass

        class TextIteratorStreamer:
            def __init__(self, tokenizer, **kwargs):
                self.items = queue.Queue()
                self.timeout = kwargs["timeout"]
                self.tokenizer = tokenizer
                self.skip_prompt = kwargs["skip_prompt"]
                self.skip_special_tokens = kwargs["skip_special_tokens"]
                self.decode_kwargs = {"skip_special_tokens": self.skip_special_tokens}
                self.next_tokens_are_prompt = True
                self.token_cache = []

            def __iter__(self):
                return self

            def __next__(self):
                item = self.items.get(timeout=self.timeout)
                if item is None:
                    raise StopIteration
                return item

            def end(self):
                self.items.put(None)

            def on_finalized_text(self, text, stream_end=False):
                if text:
                    self.items.put(text)
                if stream_end:
                    self.items.put(None)

        transformers = types.ModuleType("transformers")
        transformers.StoppingCriteria = StoppingCriteria
        transformers.StoppingCriteriaList = StoppingCriteriaList
        transformers.TextIteratorStreamer = TextIteratorStreamer
        sys.modules["transformers"] = transformers

    def tearDown(self):
        for name, previous in self.previous.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    def test_streams_deltas_and_preserves_invalid_citation_ids(self):
        class Model:
            def generate(self, input_ids, **kwargs):
                if "streamer" not in kwargs:
                    return FakeTensor([1])
                self.kwargs = kwargs
                kwargs["streamer"].items.put("ตอบตาม ")
                kwargs["streamer"].items.put("[S00001] และ [S99999]")
                kwargs["streamer"].end()
                return FakeTensor(input_ids.shape[-1] + 4)

        model = Model()
        live = LiveGenerator(model, FakeTokenizer(), max_new_tokens=12)
        corpus = {
            "S00001": {"section_content": "เนื้อหากฎหมาย"},
            "S99999": {"section_content": "ตัวบทที่ไม่ได้เลือก"},
        }
        events = list(live.events("คำถาม", list(corpus), corpus, threading.Event()))

        self.assertEqual([event["type"] for event in events], ["delta", "delta", "result"])
        result = events[-1]
        self.assertEqual(result["raw_answer"], "ตอบตาม [S00001] และ [S99999]")
        self.assertEqual(result["prompt_ids"], ["S00001"])
        self.assertEqual(result["candidate_ids"], ["S00001", "S99999"])
        self.assertEqual(result["selected_ids"], ["S00001"])
        self.assertEqual(result["cited_ids"], ["S00001", "S99999"])
        self.assertEqual(result["invalid_ids"], ["S99999"])
        self.assertEqual(result["output_tokens"], 4)
        self.assertEqual(model.kwargs["max_new_tokens"], 12)
        self.assertTrue(model.kwargs["do_sample"] is False)

    def test_no_evidence_abstains_without_running_model(self):
        class Model:
            def generate(self, *args, **kwargs):
                raise AssertionError("generation should not run")

        live = LiveGenerator(Model(), FakeTokenizer())
        events = list(live.events("คำถาม", [], {}, threading.Event()))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["answer_issue"], "no_evidence")
        self.assertEqual(events[0]["prompt_ids"], [])
        self.assertIsNone(events[0]["raw_answer"])

    def test_abstention_and_invalid_selection_skip_answer_generation(self):
        class Model:
            def generate(self, input_ids, **kwargs):
                if "streamer" in kwargs:
                    raise AssertionError("generation should not run")
                return FakeTensor([1])

        class Tokenizer(FakeTokenizer):
            def decode(self, tokens, **kwargs):
                return selection

        for selection, issue in [
            ("หลักฐานไม่เพียงพอ", "no_relevant_evidence"),
            ("[S00001] [S99999]", "invalid_selection"),
        ]:
            with self.subTest(selection=selection):
                live = LiveGenerator(Model(), Tokenizer())
                events = list(live.events(
                    "คำถาม", ["S00001"], {"S00001": {"section_content": "ตัวบท"}},
                    threading.Event(),
                ))
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["answer_issue"], issue)
                self.assertEqual(events[0]["raw_selection"], selection)
                self.assertEqual(events[0]["selected_ids"], [])

    def test_live_prompt_is_tighter_without_changing_benchmark_prompt(self):
        tokenizer = FakeTokenizer()
        generation._prompt_ids("คำถาม", [], tokenizer)
        self.assertEqual(tokenizer.prompts[-1][0]["content"], generation.SYSTEM_PROMPT)

        class Model:
            def generate(self, input_ids, **kwargs):
                if "streamer" not in kwargs:
                    return FakeTensor([1])
                kwargs["streamer"].end()
                return FakeTensor(input_ids.shape[-1])

        list(LiveGenerator(Model(), tokenizer).events(
            "คำถาม", ["S00001"], {"S00001": {"section_content": "ตัวบท"}},
            threading.Event(),
        ))
        self.assertEqual(tokenizer.prompts[-1][0]["content"], LIVE_SYSTEM_PROMPT)
        self.assertIn("ห้ามเดาหรือสร้างรหัส", LIVE_SYSTEM_PROMPT)
        self.assertTrue(tokenizer.prompts[-1][1]["content"].endswith("JSON:"))
        self.assertIn("[1] ตัวบท", tokenizer.prompts[-1][1]["content"])

    def test_numbered_draft_only_maps_sources_shown_to_the_model(self):
        source_ids = {"2": "S00002"}
        self.assertEqual(
            resolve_draft('{"answer": "ครบ 15 ปี", "sources": [2]}', source_ids),
            ("ครบ 15 ปี [S00002]", False),
        )
        self.assertEqual(resolve_draft("ครบ 15 ปี\nSources: [2]", source_ids), ("ครบ 15 ปี\n[S00002]", False))
        self.assertEqual(
            resolve_draft('[1] ตัวบทอื่น\n{"answer": "ครบ 15 ปี", "sources": [2]}', source_ids),
            ("ครบ 15 ปี [S00002]", False),
        )
        for raw in (
            '{"answer": "ครบ 15 ปี", "sources": [1, 2]}',
            '{"answer": "ครบ 15 ปี", "sources": [true]}',
            '{"answer": "ครบ 15 ปี", "sources": [-2]}',
            "ครบ 15 ปี [1, 2]",
        ):
            with self.subTest(raw=raw):
                self.assertTrue(resolve_draft(raw, source_ids)[1])

    def test_numbered_source_recovery_preserves_the_original_draft(self):
        class Tokenizer(FakeTokenizer):
            def decode(self, tokens, **kwargs):
                return {1: "[S00001]", 2: "ครบ 15 ปี", 3: "[1]"}[tokens.tolist()[0]]

        class Model:
            def generate(self, input_ids, **kwargs):
                if "streamer" in kwargs:
                    kwargs["streamer"].end()
                    return FakeTensor([2])
                return FakeTensor([1 if kwargs["max_new_tokens"] == 64 else 3])

        corpus = {"S00001": {"section_content": "ครบสิบห้าปีบริบูรณ์"}}
        events = list(LiveGenerator(Model(), Tokenizer()).events("ครบกี่ปี", list(corpus), corpus, threading.Event()))
        self.assertEqual(events[-1]["raw_answer"], "ครบ 15 ปี")
        self.assertEqual(events[-1]["draft_answer"], "ครบ 15 ปี [S00001]")
        self.assertEqual(events[-1]["cited_ids"], ["S00001"])

    def test_repeated_cited_answer_is_collapsed_without_adding_citations(self):
        corpus = {"S00001": {"law_name": "กฎหมาย", "section_num": "1", "section_content": "ตัวบท"}}
        answer, citations = canonicalize_answer(
            "คำตอบตามตัวบท [S00001] คำตอบตามตัวบท [S00001] คำตอบตาม",
            "คำถาม", ["S00001"], corpus,
        )
        self.assertEqual(answer, "คำตอบตามตัวบท [S00001]")
        self.assertEqual([row["id"] for row in citations], ["S00001"])

    def test_scaffold_echo_and_refusal_are_canonical_abstentions(self):
        corpus = {
            "S00001": {
                "law_name": "กฎหมาย",
                "section_num": "1",
                "section_content": "ตัวบทฉบับเต็ม",
            },
        }
        question = "ผู้ใดทำสัญญาได้?"
        echoed_prompt = f"คำถาม\n{question}\nตัวบท\n[S00001] ตัวบทฉบับเต็ม"
        self.assertEqual(extract_answer_body(echoed_prompt, question), "")
        self.assertEqual(
            canonicalize_answer(echoed_prompt, question, ["S00001"], corpus),
            (generation.ABSTAIN_TEXT, []),
        )

        refusal = (
            f"คำตอบ\n{question}\nหลักฐานไม่เพียงพอ\n"
            "เหตุผล: ข้อความที่ไม่รองรับ [S00001]"
        )
        self.assertEqual(
            canonicalize_answer(refusal, question, ["S00001"], corpus),
            (generation.ABSTAIN_TEXT, []),
        )
        self.assertEqual(citation_audit(refusal, ["S00001"], corpus), (["S00001"], []))

    def test_salvages_answer_prose_before_evidence_scaffolding(self):
        corpus = {
            "S00001": {
                "law_name": "กฎหมาย",
                "section_num": "1",
                "section_content": "ตัวบทฉบับเต็ม",
            },
        }
        body = "ผู้เยาว์ต้องได้รับความยินยอม [S00001]\nข้อยกเว้นนี้ใช้กับกรณีดังกล่าวด้วย [S00001]"
        raw = f"คำตอบ\n{body}\nตัวบทอ้างอิง\n[S00001] ตัวบทฉบับเต็ม"
        self.assertEqual(extract_answer_body(raw, "ผู้เยาว์ทำอะไรได้?"), body)
        self.assertEqual(
            canonicalize_answer(raw, "ผู้เยาว์ทำอะไรได้?", ["S00001"], corpus),
            (body, [{
                "id": "S00001", "law_name": "กฎหมาย", "section_num": "1",
                "text": "ตัวบทฉบับเต็ม",
            }]),
        )

        plain = f"ผู้เยาว์ต้องได้รับความยินยอม [S00001]\nตัวบทอ้างอิง\n[S00001] ตัวบทฉบับเต็ม"
        self.assertEqual(extract_answer_body(plain, "ผู้เยาว์ทำอะไรได้?"), "ผู้เยาว์ต้องได้รับความยินยอม [S00001]")

    def test_missing_invalid_or_copied_statute_citations_abstain(self):
        corpus = {
            "S00001": {
                "law_name": "กฎหมาย",
                "section_num": "1",
                "section_content": "ตัวบทฉบับเต็ม",
            },
        }
        question = "ถามอะไร?"
        for raw, prompt_ids in (
            ("คำตอบที่ไม่มี citation", ["S00001"]),
            ("คำตอบ [S99999]", ["S00001"]),
            ("[S00001]", ["S00001"]),
            ("[S00001] [S00002]", ["S00001", "S00002"]),
            ("[S00001] ตัวบทฉบับเต็ม", ["S00001"]),
            ("ไม่ทราบคำตอบ [S00001]", ["S00001"]),
            ("ข้อมูลไม่เพียงพอ [S00001]", ["S00001"]),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    canonicalize_answer(raw, question, prompt_ids, corpus),
                    (generation.ABSTAIN_TEXT, []),
                )

    def test_pre_cancelled_request_returns_without_events_or_model_call(self):
        class Model:
            def generate(self, *args, **kwargs):
                raise AssertionError("generation should not run")

        cancelled = threading.Event()
        cancelled.set()
        events = list(LiveGenerator(Model(), FakeTokenizer()).events(
            "คำถาม", ["S00001"], {"S00001": {"section_content": "ตัวบท"}}, cancelled,
        ))
        self.assertEqual(events, [])

    def test_thai_without_spaces_streams_and_holds_incomplete_byte_fallback(self):
        class ThaiTokenizer(FakeTokenizer):
            def decode(self, tokens, **kwargs):
                if isinstance(tokens, FakeTensor) and tokens.tolist() == [9]:
                    return "[S00001]"
                if tokens == [1]:
                    return "\ufffd"
                if tokens == [1, 2]:
                    return "กฎหมาย"
                return "กฎหมาย [S00001]"

        class Model:
            def generate(self, input_ids, **kwargs):
                if "streamer" not in kwargs:
                    return FakeTensor([9])
                streamer = kwargs["streamer"]
                streamer.put(FakeTensor([9]))  # prompt tokens are skipped
                streamer.put(FakeTensor([1]))  # incomplete UTF-8 fallback
                streamer.put(FakeTensor([2]))
                streamer.put(FakeTensor([3]))
                streamer.end()
                return FakeTensor(input_ids.shape[-1] + 3)

        events = list(LiveGenerator(Model(), ThaiTokenizer()).events(
            "คำถาม", ["S00001"], {"S00001": {"section_content": "ตัวบท"}},
            threading.Event(),
        ))
        deltas = [event["text"] for event in events if event["type"] == "delta"]
        result = events[-1]
        self.assertEqual("".join(deltas), result["raw_answer"])
        self.assertEqual(result["raw_answer"], "กฎหมาย [S00001]")
        self.assertGreater(len(deltas), 1)

    def test_worker_errors_propagate_to_consumer(self):
        class Model:
            def generate(self, input_ids, **kwargs):
                if "streamer" not in kwargs:
                    return FakeTensor([1])
                raise RuntimeError("model failed")

        live = LiveGenerator(Model(), FakeTokenizer())
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            list(live.events(
                "คำถาม", ["S00001"], {"S00001": {"section_content": "มาตรา"}},
                threading.Event(),
            ))


if __name__ == "__main__":
    unittest.main()
