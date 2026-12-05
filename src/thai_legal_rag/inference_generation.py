"""Shared answer and citation processing for Typhoon inference."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from .generation import ABSTAIN_TEXT, _CITATION_RE


SELECTION_PROMPT = (
    "เลือกเฉพาะตัวบทที่ตอบคำถามโดยตรง "
    "ตอบเป็น JSON array ของหมายเลขที่กำกับตัวบทเท่านั้น เช่น [1, 3] "
    "ใช้เฉพาะหมายเลขที่ปรากฏในหลักฐาน ถ้าไม่มีตัวบทที่ตอบได้ ให้ตอบ [] "
    "ส่งเฉพาะ JSON โดยไม่ใส่ Markdown หรือคำอธิบาย"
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


def parse_selection(raw: str, source_ids: Mapping[str, str]) -> tuple[list[str], str | None]:
    """Resolve the selector's JSON numbers against the sources shown in its prompt."""
    try:
        numbers = json.loads(raw)
    except ValueError:
        return [], "invalid_selection"
    if not isinstance(numbers, list) or any(type(number) is not int for number in numbers):
        return [], "invalid_selection"
    if not numbers:
        return [], "no_relevant_evidence"
    selected_numbers = {str(number) for number in numbers}
    if not selected_numbers.issubset(source_ids):
        return [], "invalid_selection_source"
    return [sid for number, sid in source_ids.items() if number in selected_numbers], None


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
