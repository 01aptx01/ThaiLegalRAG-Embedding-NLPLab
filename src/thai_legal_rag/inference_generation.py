"""Warm, token-streaming inference for the Thai legal RAG demo.

Transformers and torch are imported only when a model is loaded, so the
inference API remains importable in lightweight environments.
"""

from __future__ import annotations

import json
import queue
import re
import threading
from time import perf_counter
from typing import Any, Mapping, Sequence

from .config import RunConfig
from .generation import ABSTAIN_TEXT, _CITATION_RE, _make_prompt


DEFAULT_MODEL_ID = RunConfig.generator_id
DEFAULT_MAX_INPUT_TOKENS = RunConfig.max_input_tokens
LIVE_SYSTEM_PROMPT = (
    'Answer the question in Thai using only the numbered passages. Return a JSON object with '
    'keys "answer" and "sources". Write one short, direct sentence in "answer" and list only '
    'the numbers of the passages that directly support it in "sources". '
    'ห้ามเดาหรือสร้างรหัส และห้ามคัดตัวบททั้งมาตรา '
    'If no passage supports the answer, return {"answer": "", "sources": []}.'
)
SELECTION_PROMPT = (
    "เลือกเฉพาะตัวบทที่ตอบคำถามโดยตรง "
    "ตอบเป็นรหัสในวงเล็บเหลี่ยมตามที่ปรากฏในตัวบทเท่านั้น "
    "เลือกได้หลายรหัสหากต้องใช้ร่วมกัน ถ้าไม่มีตัวบทที่ตอบได้ ให้ตอบว่า หลักฐานไม่เพียงพอ"
)
EXCERPT_PROMPT = (
    "Answer the question using the supplied evidence. First write the citation ID in brackets "
    "and then give a short answer copied word for word from only that source. "
    "Do not include the law title or section number. "
    "If the text does not answer the question, output หลักฐานไม่เพียงพอ."
)
SOURCE_PROMPT = (
    "Check which numbered passages directly support the proposed answer to the question. "
    "Return only a JSON array of the numbers of the supporting passages. "
    "If the passages do not support the answer, return an empty array. Do not rewrite the answer."
)

_NUMBER_LIST_RE = re.compile(r"\[\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*\]")
_SOURCE_LINE_RE = re.compile(
    r"^[ \t]*(?:sources?|source_ids|หลักฐาน|อ้างอิง)[ \t]*[:：][ \t]*(?P<numbers>\[[^\n]*\])[ \t]*$",
    flags=re.IGNORECASE | re.MULTILINE,
)


def resolve_draft(raw: str, source_ids: Mapping[str, str]) -> tuple[str, bool]:
    """Translate answer-local source numbers, preserving unstructured legacy drafts."""
    body = raw.strip()
    if body.startswith("```") and body.endswith("```") and "\n" in body:
        body = body.split("\n", 1)[1][:-3].strip()
    try:
        structured = json.loads(body)
    except ValueError:
        structured = None
        # Typhoon can echo the evidence before returning its final JSON object.
        start = re.search(r'\{\s*"answer"\s*:', body)
        if start:
            try:
                structured = json.loads(body[start.start():])
            except ValueError:
                pass

    if isinstance(structured, dict) and isinstance(structured.get("answer"), str):
        answer = structured["answer"].strip()
        if not answer:
            return ABSTAIN_TEXT, False
        sources = structured.get("sources", [])
        if not isinstance(sources, list) or any(
            type(number) is not int or str(number) not in source_ids for number in sources
        ):
            return answer, True
        body = answer + (" " + json.dumps(sources) if sources else "")

    def replace_numbers(match: re.Match[str]) -> str:
        nonlocal invalid
        numbers = re.findall(r"[0-9]+", match.group())
        if any(number not in source_ids for number in numbers):
            invalid = True
            return match.group()
        return " ".join(f"[{source_ids[number]}]" for number in numbers)

    invalid = False
    # Models sometimes emit the sources on their own line or as inline [1].
    body = _SOURCE_LINE_RE.sub(lambda match: match["numbers"], body)
    return _NUMBER_LIST_RE.sub(replace_numbers, body), invalid

_ANSWER_HEADINGS = {"คำตอบ", "answer"}
_SCAFFOLD_HEADINGS = {
    "คำถาม", "question", "ตัวบท", "หลักฐาน", "evidence", "เหตุผล", "reason",
    "อ้างอิง", "ตัวบทอ้างอิง", "เอกสารอ้างอิง", "references", "reference",
    "หมายเหตุ", "คำชี้แจง", "สรุป", "context", "sources",
}
_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?"
    r"(?P<name>คำตอบ|คำถาม|ตัวบทอ้างอิง|เอกสารอ้างอิง|ตัวบท|หลักฐาน|เหตุผล|อ้างอิง|หมายเหตุ|คำชี้แจง|สรุป|"
    r"answer|question|evidence|reason|references?|context|sources)"
    r"(?:\*\*)?\s*(?::|：\s*)(?P<inline>.*)$|"
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?"
    r"(?P<bare>คำตอบ|คำถาม|ตัวบทอ้างอิง|เอกสารอ้างอิง|ตัวบท|หลักฐาน|เหตุผล|อ้างอิง|หมายเหตุ|คำชี้แจง|สรุป|"
    r"answer|question|evidence|reason|references?|context|sources)(?:\*\*)?\s*$",
    flags=re.IGNORECASE,
)


def _heading(line: str) -> tuple[str, str | None] | None:
    match = _HEADING_RE.match(line)
    if not match:
        return None
    name = (match.group("name") or match.group("bare") or "").casefold()
    return name, match.group("inline")


def _normalize_echo(value: str) -> str:
    return " ".join(value.strip().strip("\"'“”‘’「」『』").split()).casefold()


def _is_abstention(body: str) -> bool:
    normalized = body.lstrip()
    return normalized.startswith((ABSTAIN_TEXT, "ข้อมูลไม่เพียงพอ", "ไม่ทราบ"))


def _remove_echoed_question(body: str, question: str) -> str:
    lines = body.splitlines()
    first = next((index for index, line in enumerate(lines) if line.strip()), None)
    if first is not None and _normalize_echo(lines[first]) == _normalize_echo(question):
        del lines[first]
    return "\n".join(lines).strip()


def extract_answer_body(raw_answer: str, question: str) -> str:
    """Remove echoed prompt scaffolding while keeping the generated answer prose."""
    raw = raw_answer.replace("\r\n", "\n").replace("\r", "\n")
    lines = raw.splitlines()
    headings = [(index, _heading(line)) for index, line in enumerate(lines)]
    answer_indexes = [
        index for index, header in headings
        if header is not None and header[0] in _ANSWER_HEADINGS
    ]

    if answer_indexes:
        for answer_index in answer_indexes:
            header = _heading(lines[answer_index])
            assert header is not None
            body_lines = [header[1]] if header[1] else []
            for line in lines[answer_index + 1:]:
                next_header = _heading(line)
                if next_header is not None and next_header[0] in _SCAFFOLD_HEADINGS | _ANSWER_HEADINGS:
                    break
                body_lines.append(line)
            body = _remove_echoed_question("\n".join(body_lines), question)
            if not body:
                continue
            if _is_abstention(body):
                return ABSTAIN_TEXT
            return body
        return ""

    first_scaffold = next(
        ((index, header) for index, header in headings
         if header is not None and header[0] in _SCAFFOLD_HEADINGS),
        None,
    )
    if first_scaffold is not None:
        scaffold_index, _ = first_scaffold
        prefix = "\n".join(lines[:scaffold_index]).strip()
        if not prefix:
            return ""
        body = prefix
    else:
        body = raw.strip()
    body = _remove_echoed_question(body, question)
    if _normalize_echo(body) == _normalize_echo(question):
        return ""
    return ABSTAIN_TEXT if _is_abstention(body) else body


def _is_copied_statute(body: str, cited_ids: Sequence[str], corpus: Mapping[str, Mapping[str, Any]]) -> bool:
    citation_only = re.fullmatch(r"\s*(?:\[S\d{5}\]\s*)+", body, flags=re.ASCII)
    if citation_only:
        return True
    if len(cited_ids) != 1:
        return False
    text_without_citations = _CITATION_RE.sub("", body).strip()
    section = corpus.get(cited_ids[0], {}).get("section_content")
    return bool(section) and _normalize_echo(text_without_citations) == _normalize_echo(str(section))


def citation_audit(
    raw_answer: str | None,
    prompt_ids: Sequence[str],
    corpus: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    """Return raw citation IDs and those absent from prompt or corpus."""
    cited_ids = list(dict.fromkeys(_CITATION_RE.findall(raw_answer or "")))
    allowed = set(prompt_ids).intersection(corpus)
    invalid_ids = [statute_id for statute_id in cited_ids if statute_id not in allowed]
    return cited_ids, invalid_ids


def grounded_excerpt(
    raw_text: str | None,
    prompt_ids: Sequence[str],
    corpus: Mapping[str, Mapping[str, Any]],
) -> dict[str, str] | None:
    """Return source text when the entire excerpt matches one cited statute."""
    if not raw_text:
        return None
    cited, invalid = citation_audit(raw_text, prompt_ids, corpus)
    if not cited or invalid:
        return None
    body = _CITATION_RE.sub("", raw_text).strip()
    body = re.sub(r"^(?:Citation ID|คำตอบ|Answer)\s*[:：]\s*", "", body, flags=re.IGNORECASE)
    normalized_body = _normalize_echo(body)
    matches = []
    for sid in cited:
        row = corpus[sid]
        text = str(row["section_content"]).strip()
        heading = f"{row['law_name']} มาตรา {row['section_num']}"
        normalized_heading = _normalize_echo(heading)
        # A full section or paragraph can be shown. A heading alone cannot.
        candidates = [text, *(line.strip() for line in text.splitlines())]
        for excerpt in candidates:
            normalized_excerpt = _normalize_echo(excerpt)
            if not normalized_excerpt or normalized_excerpt == normalized_heading:
                continue
            if normalized_body in {normalized_excerpt, _normalize_echo(f"{heading} {excerpt}")}:
                matches.append({
                    "id": sid, "law_name": str(row["law_name"]),
                    "section_num": str(row["section_num"]), "text": excerpt,
                })
                break
    return matches[0] if len(matches) == 1 else None


def _remove_repeated_answer(body: str) -> str:
    """Collapse repeated, citation-terminated text without changing other answers."""
    match = _CITATION_RE.search(body)
    if not match:
        return body
    first = body[:match.end()].strip()
    rest = body[match.end():].strip()
    if not rest.startswith(first):
        return body
    while rest.startswith(first):
        rest = rest[len(first):].strip()
    return first if not rest or first.startswith(rest) else body


def canonicalize_answer(
    raw_answer: str | None,
    question: str,
    prompt_ids: Sequence[str],
    corpus: Mapping[str, Mapping[str, Any]],
) -> tuple[str, list[dict[str, str]]]:
    """Return a citation-validated answer and its cited corpus rows."""
    answer, citations, _ = assess_answer(raw_answer, question, prompt_ids, corpus)
    return answer, citations


def assess_answer(
    raw_answer: str | None,
    question: str,
    prompt_ids: Sequence[str],
    corpus: Mapping[str, Mapping[str, Any]],
) -> tuple[str, list[dict[str, str]], str | None]:
    """Validate the displayed answer body and explain any rejection."""
    body = _remove_repeated_answer(extract_answer_body(raw_answer or "", question))
    if not body:
        return ABSTAIN_TEXT, [], "no_answer"
    if _is_abstention(body):
        return ABSTAIN_TEXT, [], "model_abstained"
    cited_ids = list(dict.fromkeys(_CITATION_RE.findall(body)))
    allowed = set(prompt_ids).intersection(corpus)
    if not cited_ids:
        return ABSTAIN_TEXT, [], "missing_citations"
    if any(statute_id not in allowed for statute_id in cited_ids):
        return ABSTAIN_TEXT, [], "invalid_citations"
    if _is_copied_statute(body, cited_ids, corpus):
        return ABSTAIN_TEXT, [], "no_answer"

    legal_citations = [
        {
            "id": statute_id,
            "law_name": str(corpus[statute_id]["law_name"]),
            "section_num": str(corpus[statute_id]["section_num"]),
            "text": str(corpus[statute_id]["section_content"]),
        }
        for statute_id in cited_ids
    ]
    return body, legal_citations, None


class LiveGenerator:
    """A loaded causal language model that streams decoded answer chunks."""

    def find_excerpt(
        self, question: str, candidate_ids: Sequence[str],
        corpus: Mapping[str, Mapping[str, Any]], cancelled: threading.Event,
    ) -> dict[str, str] | None:
        """Make one recovery attempt using evidence from this retrieval."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        if not candidate_ids or cancelled.is_set():
            return None
        tokens, included, _ = _make_prompt(
            question, candidate_ids, corpus, self.tokenizer, self.max_input_tokens,
            self.device, system_prompt=EXCERPT_PROMPT,
            prompt_footer="\n\nคำตอบสั้นพร้อมรหัสตัวบท:",
        )
        if not included or cancelled.is_set():
            return None

        class CancelOnEvent(StoppingCriteria):
            def __call__(self, _input_ids, _scores, **_kwargs):
                return cancelled.is_set()

        with torch.inference_mode():
            output = self.model.generate(
                tokens, attention_mask=torch.ones_like(tokens), do_sample=False,
                max_new_tokens=min(160, self.max_new_tokens),
                pad_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=StoppingCriteriaList([CancelOnEvent()]),
            )
        if cancelled.is_set():
            return None
        raw = self.tokenizer.decode(output[0, tokens.shape[-1]:], skip_special_tokens=True)
        return grounded_excerpt(raw, included, corpus)

    def verify_answer(self, question: str, answer: str, citations: Sequence[Mapping[str, str]]) -> bool:
        """Ask the model to check relevance, support and completeness of a draft."""
        import torch

        evidence = "\n\n".join(f"[{row['id']}] {row['text']}" for row in citations)
        messages = [
            {"role": "system", "content": (
                "ตรวจคำตอบกฎหมายอย่างเข้มงวด ตอบ YES หรือ NO เพียงคำเดียว "
                "ตอบ YES เฉพาะเมื่อหลักฐานเกี่ยวข้องกับคำถามโดยตรง และรองรับคำตอบทุกข้อ "
                "รวมทั้งเงื่อนไขและทางเลือกโทษทั้งหมดที่เกี่ยวข้อง หากไม่แน่ใจตอบ NO"
            )},
            {"role": "user", "content": f"คำถาม: {question}\nคำตอบ: {answer}\nหลักฐาน: {evidence}"},
        ]
        tokens = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
        ).to(self.device)
        if tokens.shape[-1] > self.max_input_tokens:
            return False
        with torch.inference_mode():
            output = self.model.generate(
                tokens, attention_mask=torch.ones_like(tokens), do_sample=False,
                max_new_tokens=8, pad_token_id=self.tokenizer.eos_token_id,
            )
        verdict = self.tokenizer.decode(output[0, tokens.shape[-1]:], skip_special_tokens=True)
        return verdict.strip() == "YES"

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        model_id: str = DEFAULT_MODEL_ID,
        device: Any = "cpu",
        max_new_tokens: int = RunConfig.max_new_tokens,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        revision: str | None = None,
    ) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if max_input_tokens < 1:
            raise ValueError("max_input_tokens must be at least 1")
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = str(model_id)
        self.revision = revision
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens

    @classmethod
    def load(
        cls,
        device: Any = "auto",
        revision: str | None = None,
        max_new_tokens: int = RunConfig.max_new_tokens,
    ) -> "LiveGenerator":
        """Load the default Typhoon instruct checkpoint onto the selected device."""
        import torch
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from .pipeline import _resolve_model_revision

        from .device import resolve_device
        device = resolve_device(device)
        model_id = DEFAULT_MODEL_ID
        resolved_revision = _resolve_model_revision(HfApi(), model_id, revision)
        kwargs = {"revision": resolved_revision}
        tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            **kwargs,
        ).to(device).eval()
        return cls(model, tokenizer, model_id, device, max_new_tokens, revision=resolved_revision)

    def events(
        self,
        question: str,
        retrieved_ids: Sequence[str],
        corpus: Mapping[str, Mapping[str, Any]],
        cancelled: threading.Event,
    ):
        """Yield text deltas and a final result event for one question."""
        if cancelled.is_set():
            return
        selection_input, candidate_ids, selection_omitted = _make_prompt(
            question,
            retrieved_ids,
            corpus,
            self.tokenizer,
            self.max_input_tokens,
            self.device,
            system_prompt=SELECTION_PROMPT,
            prompt_footer="\n\nรหัสตัวบทที่ตอบคำถาม:",
        )

        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        class CancelOnEvent(StoppingCriteria):
            def __call__(self, _input_ids: Any, _scores: Any, **_kwargs: Any) -> bool:
                return cancelled.is_set()

        started = perf_counter()
        selection_text = None
        selected_ids = []
        selection_failure = "no_evidence"
        if candidate_ids:
            with torch.inference_mode():
                output = self.model.generate(
                    selection_input, attention_mask=torch.ones_like(selection_input),
                    do_sample=False, max_new_tokens=64, pad_token_id=self.tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([CancelOnEvent()]),
                )
            if cancelled.is_set():
                return
            selection_text = self.tokenizer.decode(
                output[0, selection_input.shape[-1]:], skip_special_tokens=True,
            ).strip()
            selected, invalid = citation_audit(selection_text, candidate_ids, corpus)
            if _is_abstention(selection_text):
                selection_failure = "no_relevant_evidence"
            elif not selected or invalid:
                selection_failure = "invalid_selection"
            else:
                selected_ids = [sid for sid in candidate_ids if sid in selected]

        included = []
        omitted = selection_omitted
        answer_sources = {}
        if selected_ids:
            answer_sources = {str(number): sid for number, sid in enumerate(selected_ids, 1)}
            numbered_corpus = {number: corpus[sid] for number, sid in answer_sources.items()}
            input_ids, included_numbers, omitted_numbers = _make_prompt(
                question, list(answer_sources), numbered_corpus, self.tokenizer, self.max_input_tokens,
                self.device, system_prompt=LIVE_SYSTEM_PROMPT,
                prompt_footer=f"\n\nQuestion: {question}\nJSON:",
            )
            included = [answer_sources[number] for number in included_numbers]
            omitted = selection_omitted + [answer_sources[number] for number in omitted_numbers]
            answer_sources = {number: answer_sources[number] for number in included_numbers}
            selection_failure = "no_evidence"
        selection_trace = {
            "candidate_ids": candidate_ids, "selected_ids": selected_ids,
            "raw_selection": selection_text,
            "selection_ms": (perf_counter() - started) * 1000 if candidate_ids else 0.0,
        }
        if not included:
            yield {
                **selection_trace,
                "type": "result",
                "answer_issue": selection_failure,
                "raw_answer": None,
                "prompt_ids": included,
                "omitted_ids": omitted,
                "cited_ids": [],
                "invalid_ids": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "generation_ms": 0.0,
                "ttft_ms": 0.0,
            }
            return
        if cancelled.is_set():
            return
        input_tokens = int(input_ids.shape[-1])

        class ThaiTextIteratorStreamer(TextIteratorStreamer):
            """Decode the whole token prefix but publish stable new text eagerly.

            Unlike TextStreamer’s space-based word buffering, this works for
            Thai text without spaces. Decoding the accumulated token IDs keeps
            SentencePiece byte fallback intact; replacement characters are
            held until the byte sequence is complete.
            """

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._decoded = ""
                self._emitted = ""

            def put(self, value: Any) -> None:
                if len(value.shape) > 1:
                    if value.shape[0] > 1:
                        raise ValueError("TextStreamer only supports batch size 1")
                    value = value[0]
                if self.skip_prompt and self.next_tokens_are_prompt:
                    self.next_tokens_are_prompt = False
                    return
                self.token_cache.extend(value.tolist())
                decoded = self.tokenizer.decode(self.token_cache, **self.decode_kwargs)
                self._decoded = decoded
                if decoded.startswith(self._emitted):
                    stable = decoded[:-1] if decoded.endswith("\ufffd") else decoded
                    piece = stable[len(self._emitted):]
                    if piece:
                        self._emitted = stable
                        self.on_finalized_text(piece)

            def end(self) -> None:
                # Flush any held final character at stream completion.
                piece = self._decoded[len(self._emitted):] if self._decoded.startswith(self._emitted) else ""
                self.token_cache = []
                self.next_tokens_are_prompt = True
                self.on_finalized_text(piece, stream_end=True)

        streamer = ThaiTextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=0.1,
        )
        worker_errors: list[Exception] = []
        output_tokens = 0
        generated_answer: str | None = None
        answer_parts: list[str] = []
        first_token_at: float | None = None
        generation_started = 0.0

        def generate() -> None:
            nonlocal generation_started, output_tokens, generated_answer
            try:
                generation_started = perf_counter()
                with torch.inference_mode():
                    output = self.model.generate(
                        input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        do_sample=False,
                        use_cache=True,
                        max_new_tokens=self.max_new_tokens,
                        pad_token_id=self.tokenizer.eos_token_id,
                        streamer=streamer,
                        stopping_criteria=StoppingCriteriaList([CancelOnEvent()]),
                    )
                if output is not None:
                    output_tokens = max(0, int(output.shape[-1]) - input_tokens)
                    generated_answer = self.tokenizer.decode(
                        output[0, input_tokens:], **streamer.decode_kwargs,
                    )
            except Exception as exc:
                worker_errors.append(exc)
                # Ensure the consumer wakes even when generate fails before the
                # streamer receives its normal end-of-stream marker.
                try:
                    streamer.end()
                except Exception:
                    pass

        thread = threading.Thread(target=generate, name="thai-legal-generation")
        thread_started = False
        try:
            thread.start()
            thread_started = True
            while True:
                try:
                    piece = next(streamer)
                except StopIteration:
                    break
                except (queue.Empty, TimeoutError):
                    if not thread.is_alive():
                        break
                    continue
                if piece:
                    if first_token_at is None:
                        first_token_at = perf_counter()
                    answer_parts.append(piece)
                    yield {"type": "delta", "text": piece}
            thread.join()
            if worker_errors:
                raise worker_errors[0]
        finally:
            # Closing a consumer early also stops generation at the next model
            # step and ensures the background thread is not left behind.
            if thread_started and thread.is_alive():
                cancelled.set()
                thread.join()

        # Stream deltas are best-effort incremental text. Decode the returned
        # token suffix once for the authoritative answer and citation audit.
        raw_answer = generated_answer if generated_answer is not None else "".join(answer_parts)
        draft, invalid_source_number = resolve_draft(raw_answer, answer_sources)
        body = extract_answer_body(draft, question)
        if body and not _is_abstention(body) and not _CITATION_RE.search(body) and not invalid_source_number:
            try:
                source_input, shown_numbers, _ = _make_prompt(
                    question, list(answer_sources), numbered_corpus, self.tokenizer,
                    self.max_input_tokens, self.device, system_prompt=SOURCE_PROMPT,
                    prompt_footer=f"\n\nProposed answer: {body}\nSupporting passage numbers:",
                )
            except ValueError:
                shown_numbers = []
            if shown_numbers and not cancelled.is_set():
                with torch.inference_mode():
                    source_output = self.model.generate(
                        source_input, attention_mask=torch.ones_like(source_input), do_sample=False,
                        max_new_tokens=24, pad_token_id=self.tokenizer.eos_token_id,
                        stopping_criteria=StoppingCriteriaList([CancelOnEvent()]),
                    )
                source_text = self.tokenizer.decode(
                    source_output[0, source_input.shape[-1]:], skip_special_tokens=True,
                ).strip()
                if _NUMBER_LIST_RE.fullmatch(source_text):
                    allowed_sources = {number: answer_sources[number] for number in shown_numbers}
                    draft, invalid_source_number = resolve_draft(f"{body} {source_text}", allowed_sources)
        if cancelled.is_set():
            return
        cited_ids, invalid_ids = citation_audit(draft, included, corpus)
        finished = perf_counter()
        yield {
            **selection_trace,
            "type": "result",
            "raw_answer": raw_answer,
            "draft_answer": draft,
            "invalid_source_number": invalid_source_number,
            "prompt_ids": included,
            "omitted_ids": omitted,
            "cited_ids": cited_ids,
            "invalid_ids": invalid_ids,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "generation_ms": max(0.0, (finished - generation_started) * 1000),
            "ttft_ms": (
                max(0.0, (first_token_at - generation_started) * 1000)
                if first_token_at is not None else None
            ),
        }
