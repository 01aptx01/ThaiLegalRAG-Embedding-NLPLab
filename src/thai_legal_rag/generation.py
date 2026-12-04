"""Shared prompts, citation patterns and benchmark review artifacts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence


ABSTAIN_TEXT = "หลักฐานไม่เพียงพอ"
SYSTEM_PROMPT = (
    "ตอบคำถามกฎหมายเป็นภาษาไทยโดยใช้เฉพาะตัวบทที่ให้มา "
    "สรุปคำตอบและระบุเงื่อนไขสำคัญให้ชัดเจน "
    "คัดลอกรหัสมาตราพร้อมวงเล็บเหลี่ยมจากตัวบท วางทีละรหัสหลังข้อความที่มาตรานั้นรองรับ "
    "ใช้เฉพาะรหัสที่มีในตัวบท ถ้าหลักฐานไม่พอให้ขึ้นต้นด้วย 'หลักฐานไม่เพียงพอ'"
)

_CITATION_RE = re.compile(r"\[(S\d{5})\]", flags=re.ASCII)


def _prompt_messages(
    question: str,
    blocks: Sequence[str],
    system_prompt: str = SYSTEM_PROMPT,
    prompt_footer: str = "",
) -> list[dict[str, str]]:
    evidence = "\n\n".join(blocks) or "(ไม่มีตัวบท)"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"คำถาม\n{question}\n\nตัวบท\n{evidence}{prompt_footer}"},
    ]


def _summary_artifacts(records: list[dict[str, Any]], run_dir: Path, seed: int,
                       corpus: Mapping[str, Mapping[str, Any]]) -> None:
    import numpy as np
    import pandas as pd

    generation = pd.DataFrame(records)
    generation["has_citation"] = generation["total_citations"].gt(0)
    generation["evidence_stage"] = np.select(
        [generation["gold_in_top_k"].eq(0), generation["gold_in_prompt"].eq(0)],
        ["retrieval_miss", "context_omitted"],
        default="gold_in_prompt",
    )
    summary = generation.groupby("method", sort=False).agg(
        answers=("review_id", "size"),
        citation_rate=("has_citation", "mean"),
        valid_citations=("valid_citations", "sum"),
        total_citations=("total_citations", "sum"),
        gold_citation_rate=("gold_cited", "mean"),
        gold_in_prompt_rate=("gold_in_prompt", "mean"),
        mean_context_recall=("context_recall", "mean"),
        abstention_rate=("abstained", "mean"),
        mean_input_tokens=("input_tokens", "mean"),
        mean_output_tokens=("output_tokens", "mean"),
        output_token_limit_rate=("output_token_limit_reached", "mean"),
        mean_generation_seconds=("generation_seconds", "mean"),
    )
    summary["citation_validity"] = (
        summary["valid_citations"] / summary["total_citations"].replace(0, np.nan)
    )
    summary.to_csv(run_dir / "generation_summary.csv")

    stages = pd.crosstab(generation["method"], generation["evidence_stage"])
    stages.to_csv(run_dir / "evidence_stages.csv")

    review = generation[[
        "review_id", "question_id", "question", "reference_answer", "answer", "cited_ids", "prompt_ids",
    ]].copy()
    review["context_text"] = review["prompt_ids"].map(
        lambda ids: "\n\n".join(
            f"[{sid}] {corpus[sid]['section_content']}" for sid in ids
        )
    )
    review = review.drop(columns="prompt_ids").assign(
        coverage="", contradiction="", citation_support="", note="",
    )
    review.sample(frac=1, random_state=seed).to_csv(
        run_dir / "review_template.csv", index=False, encoding="utf-8-sig",
    )
