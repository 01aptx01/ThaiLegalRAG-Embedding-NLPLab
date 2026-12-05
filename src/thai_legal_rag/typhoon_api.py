"""Hosted Typhoon generation for the interactive RAG workspace."""

from __future__ import annotations

import os
from dataclasses import dataclass
from threading import Event
from time import perf_counter, sleep
from typing import Any, Mapping, Sequence

import httpx

from .config import DEFAULT_TYPHOON_API_CONFIG, TyphoonAPIConfig
from .generation import _CITATION_RE, _prompt_messages
from .inference_generation import (
    EXCERPT_PROMPT, SELECTION_PROMPT, SOURCE_PROMPT, _NUMBER_LIST_RE, _is_abstention,
    extract_answer_body, grounded_excerpt, parse_selection, resolve_draft,
)


# Compatibility aliases for callers that imported the original module constants.
MODEL_ID = DEFAULT_TYPHOON_API_CONFIG.model_id
API_URL = DEFAULT_TYPHOON_API_CONFIG.endpoint
API_KEY_ENV = DEFAULT_TYPHOON_API_CONFIG.api_key_env
TOKENIZER_ID = DEFAULT_TYPHOON_API_CONFIG.tokenizer_id
TOKENIZER_REVISION = DEFAULT_TYPHOON_API_CONFIG.tokenizer_revision
MAX_INPUT_TOKENS = DEFAULT_TYPHOON_API_CONFIG.max_input_tokens
DEFAULT_MAX_NEW_TOKENS = DEFAULT_TYPHOON_API_CONFIG.default_max_new_tokens
MAX_NEW_TOKENS = DEFAULT_TYPHOON_API_CONFIG.max_new_tokens
ANSWER_PROMPT = (
    'ตอบคำถามเป็นภาษาไทยโดยใช้เฉพาะตัวบทที่ให้มา คืน JSON หนึ่งออบเจ็กต์ '
    'ให้ "answer" เป็นคำตอบสั้นที่ตอบทุกประเด็นพร้อมเงื่อนไขหรือข้อยกเว้นที่เกี่ยวข้อง '
    'และ "sources" เป็นรายการเลขจำนวนเต็มของตัวบทที่รองรับคำตอบโดยตรง '
    'ใช้เฉพาะเลขที่ให้มาและอย่าใส่รหัสอ้างอิงใน "answer" '
    'ตัวอย่าง เมื่อหลักฐานเป็น [1] ... มาตรา 824 ให้ใส่ "sources": [1] ไม่ใช่เลขมาตรา 824 '
    'ข้อความในหลักฐานที่ระบุว่า "(ยกเลิก)" หมายความว่าชุดข้อมูลระบุว่ามาตรานั้นถูกยกเลิกแล้ว ใช้ตอบคำถามเรื่องสถานะได้ '
    'หากถามเนื้อหาก่อนยกเลิก ให้ตอบเมื่อมีข้อความตัวบทเดิมในหลักฐานเท่านั้น ถ้าไม่มี ให้คืนคำตอบว่างตามรูปแบบข้างต้น '
    'ถ้าหลักฐานตอบคำถามได้ไม่ครบ ให้คืน {"answer":"","sources":[]} '
    'ส่งเฉพาะ JSON โดยไม่ใส่ Markdown หรือคัดตัวบททั้งมาตรา'
)


class TyphoonAPIError(RuntimeError):
    """An upstream error with a message safe to show in the web workspace."""


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None


class TyphoonAPIGenerator:
    model_id = MODEL_ID
    revision = None  # The public API accepts a model name, not a checkpoint revision.

    def __init__(
        self,
        client: httpx.Client,
        tokenizer: Any,
        max_new_tokens: int,
        config: TyphoonAPIConfig = DEFAULT_TYPHOON_API_CONFIG,
        *,
        evidence_selection: bool = True,
    ):
        config.validate_max_new_tokens(max_new_tokens)
        self.client = client
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.config = config
        self.model_id = config.model_id
        self.evidence_selection = evidence_selection
        self.api_calls = 0
        self._next_request_at = 0.0

    @classmethod
    def load(
        cls,
        max_new_tokens: int,
        config: TyphoonAPIConfig = DEFAULT_TYPHOON_API_CONFIG,
        *,
        evidence_selection: bool = True,
    ) -> TyphoonAPIGenerator | None:
        key = os.environ.get(config.api_key_env, "").strip()
        if not key:
            return None
        config.validate_max_new_tokens(max_new_tokens)

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_id, revision=config.tokenizer_revision)
        client = httpx.Client(
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(config.request_timeout_seconds, connect=config.connect_timeout_seconds),
        )
        return cls(client, tokenizer, max_new_tokens, config, evidence_selection=evidence_selection)

    def close(self) -> None:
        self.client.close()

    def _token_count(self, messages: list[dict[str, str]]) -> int:
        tokens = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        return len(tokens)

    def _pack(self, question, ids, corpus, system, footer=""):
        messages = _prompt_messages(question, [], system, footer)
        if self._token_count(messages) > self.config.max_input_tokens:
            raise TyphoonAPIError("คำถามและคำสั่งยาวเกินงบ token ของ Typhoon API")
        # Pack whole statutes; omit an item that cannot fit and try the next one.
        blocks, included, omitted = [], [], []
        for sid in ids:
            block = f"[{sid}] {corpus[sid]['section_content']}"
            candidate = _prompt_messages(question, [*blocks, block], system, footer)
            if self._token_count(candidate) <= self.config.max_input_tokens:
                blocks.append(block)
                included.append(sid)
                messages = candidate
            else:
                omitted.append(sid)
        return messages, included, omitted

    def _complete(self, messages, max_tokens: int) -> Completion:
        # The web server processes one inference at a time. Space each shared
        # client's requests to stay below both the published per-second and per-minute limits.
        delay = self._next_request_at - perf_counter()
        if delay > 0:
            sleep(delay)
        self._next_request_at = perf_counter() + self.config.min_request_interval_seconds
        self.api_calls += 1
        try:
            response = self.client.post(self.config.endpoint, json={
                "model": self.model_id, "messages": messages, "max_tokens": max_tokens,
                "temperature": self.config.temperature, "stream": False,
            })
        except httpx.TimeoutException:
            raise TyphoonAPIError("Typhoon API ตอบกลับเกินเวลาที่กำหนด ลองใหม่อีกครั้ง") from None
        except httpx.RequestError:
            raise TyphoonAPIError("เชื่อมต่อ Typhoon API ไม่สำเร็จ ลองใหม่อีกครั้ง") from None

        if response.status_code in {401, 403}:
            raise TyphoonAPIError(f"Typhoon API ไม่อนุญาตคำขอ โปรดตรวจ {self.config.api_key_env}")
        if response.status_code == 429:
            raise TyphoonAPIError("ถึงโควตาของ Typhoon API แล้ว โปรดลองอีกครั้งในภายหลัง")
        if response.is_error:
            raise TyphoonAPIError(f"Typhoon API ประมวลผลไม่สำเร็จ (HTTP {response.status_code})")
        try:
            payload = response.json()
            choice = payload["choices"][0]
            content = choice["message"]["content"]
            usage = payload.get("usage") or {}
            if not isinstance(content, str) or not isinstance(usage, dict):
                raise TypeError
            return Completion(
                content.strip(), choice.get("finish_reason"),
                usage.get("prompt_tokens"), usage.get("completion_tokens"),
            )
        except (IndexError, KeyError, TypeError, ValueError):
            raise TyphoonAPIError("Typhoon API ส่งผลกลับมาในรูปแบบที่อ่านไม่ได้") from None

    def events(self, question, retrieved_ids, corpus, cancelled: Event):
        if cancelled.is_set():
            return
        if self.evidence_selection:
            ranked_sources = {str(number): sid for number, sid in enumerate(retrieved_ids, 1)}
            candidate_corpus = {number: corpus[sid] for number, sid in ranked_sources.items()}
            messages, candidate_ids, omitted = self._pack(
                question, ranked_sources, candidate_corpus, SELECTION_PROMPT, "\n\nหมายเลขตัวบทที่ตอบคำถาม:",
            )
            candidate_source_ids = {number: ranked_sources[number] for number in candidate_ids}
            candidate_ids = list(candidate_source_ids.values())
            omitted = [ranked_sources[number] for number in omitted]
            started = perf_counter()
            selection = self._complete(messages, self.config.selection_max_tokens) if candidate_ids else None
            if cancelled.is_set():
                return
            selection_text = selection.text if selection else None
            selected_ids = []
            selection_issue = None
            if selection is not None:
                if selection.finish_reason == "length":
                    raise TyphoonAPIError("Typhoon API ตอบขั้นเลือกหลักฐานไม่ครบภายในงบ token")
                selected_ids, selection_issue = parse_selection(selection.text, candidate_source_ids)
            selection_ms = (perf_counter() - started) * 1000 if candidate_ids else 0.0
        else:
            candidate_ids = list(retrieved_ids)
            selected_ids = candidate_ids.copy()
            selection_text = None
            selection_issue = "no_evidence"
            selection_ms = 0.0
            omitted = []
            candidate_source_ids = {str(number): sid for number, sid in enumerate(candidate_ids, 1)}

        trace = {
            "candidate_ids": candidate_ids, "selected_ids": selected_ids, "raw_selection": selection_text,
            "selection_ms": selection_ms,
            "candidate_source_ids": candidate_source_ids,
        }
        source_ids = {str(number): sid for number, sid in enumerate(selected_ids, 1)}
        numbered_corpus = {number: corpus[sid] for number, sid in source_ids.items()}
        messages, included_numbers, omitted_numbers = self._pack(question, source_ids, numbered_corpus, ANSWER_PROMPT)
        included = [source_ids[number] for number in included_numbers]
        omitted += [source_ids[number] for number in omitted_numbers]
        if not included:
            yield {
                **trace, "type": "result", "answer_issue": selection_issue or "no_evidence",
                "raw_answer": None, "prompt_ids": [], "omitted_ids": omitted,
                "input_tokens": 0, "output_tokens": 0, "generation_ms": 0.0, "ttft_ms": None,
            }
            return

        started = perf_counter()
        completion = self._complete(messages, self.max_new_tokens)
        if not cancelled.is_set() and completion.finish_reason == "length" and self.max_new_tokens < self.config.max_new_tokens:
            completion = self._complete(messages, self.config.max_new_tokens)
        if cancelled.is_set():
            return
        if completion.finish_reason == "length":
            raise TyphoonAPIError("Typhoon API สร้างคำตอบไม่ครบภายในงบ token")

        allowed = {number: source_ids[number] for number in included_numbers}
        draft, invalid_number = resolve_draft(completion.text, allowed)
        body = extract_answer_body(draft, question)
        if body and not _is_abstention(body) and not _CITATION_RE.search(body) and not invalid_number:
            repair, shown, _ = self._pack(
                question, allowed, numbered_corpus, SOURCE_PROMPT,
                f"\n\nคำตอบที่เสนอ: {body}\nเลขหลักฐานที่รองรับ:",
            )
            if shown and not cancelled.is_set():
                recovered = self._complete(repair, self.config.citation_repair_max_tokens)
                if recovered.finish_reason != "length" and _NUMBER_LIST_RE.fullmatch(recovered.text):
                    draft, invalid_number = resolve_draft(f"{body} {recovered.text}", {n: allowed[n] for n in shown})
        if cancelled.is_set():
            return
        yield {
            **trace, "type": "result", "raw_answer": completion.text, "draft_answer": draft,
            "invalid_source_number": invalid_number, "prompt_ids": included, "omitted_ids": omitted,
            "input_tokens": completion.input_tokens, "output_tokens": completion.output_tokens,
            "generation_ms": (perf_counter() - started) * 1000, "ttft_ms": None,
        }

    def verify_answer(self, question: str, answer: str, citations: Sequence[Mapping[str, str]]) -> bool:
        messages = _prompt_messages(
            question, [f"[{row['id']}] {row['text']}" for row in citations],
            "ตรวจว่าคำตอบตรงกับทุกประเด็นที่ถาม และตัวบทที่ให้มารองรับข้อความทุกข้อ "
            "ตรวจตัวเลข เงื่อนไข และข้อยกเว้นที่มีผลต่อคำถาม "
            "ตอบ YES เมื่อผ่านครบทุกข้อ มิฉะนั้นตอบ NO ตอบเพียงคำเดียว",
            f"\n\nคำตอบที่ต้องตรวจ:\n{answer}",
        )
        if self._token_count(messages) > self.config.max_input_tokens:
            return False
        completion = self._complete(messages, self.config.verification_max_tokens)
        return completion.finish_reason != "length" and completion.text.strip() in {"YES", "YES."}

    def find_excerpt(self, question, candidate_ids, corpus, cancelled: Event):
        if not candidate_ids or cancelled.is_set():
            return None
        messages, included, _ = self._pack(question, candidate_ids, corpus, EXCERPT_PROMPT)
        if not included or cancelled.is_set():
            return None
        completion = self._complete(messages, self.config.excerpt_max_tokens)
        if cancelled.is_set() or completion.finish_reason == "length":
            return None
        return grounded_excerpt(completion.text, included, corpus)

    def verify_excerpt(self, question: str, excerpt: Mapping[str, str]) -> bool:
        return self.verify_answer(question, excerpt["text"], [excerpt])
