"""Evaluate the same answer pipeline used by the web workspace."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from .config import DEFAULT_TYPHOON_API_CONFIG, RetrievalConfig, RunConfig
from .generation import ABSTAIN_TEXT, _summary_artifacts
from .typhoon_api import TyphoonAPIGenerator
from .web import InferenceRequest, _event_stream


def run_generation(corpus, generation_questions, generation_retrieval, config, run_dir):
    run_dir = Path(run_dir)
    generator = TyphoonAPIGenerator.load(DEFAULT_TYPHOON_API_CONFIG.default_max_new_tokens)
    if generator is None:
        raise ValueError(f"Set {DEFAULT_TYPHOON_API_CONFIG.api_key_env} to run generation")
    records = []
    try:
        with (run_dir / "generation_rows.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            for row in generation_retrieval.itertuples(index=False):
                ranked = list(row.retrieved_ids[:config.rank_k])
                record = evaluate_case(
                    generator, row.question_id, row.question,
                    generation_questions.at[row.question_id, 'reference_answer'],
                    row.method, ranked, list(row.gold_ids), corpus, config,
                    run_label=run_dir.name,
                )
                records.append(record)
                log.write(json.dumps(record, ensure_ascii=False) + '\n')
        _summary_artifacts(records, run_dir, config.seed, corpus)
    finally:
        generator.close()


def evaluate_case(generator, question_id, question, reference_answer, method, ranked, gold_ids, corpus,
                  config=RunConfig(), *, run_label='benchmark'):
    """Evaluate one question/retriever pair through the shared web answer flow."""
    retrieval_config = RetrievalConfig(top_k=config.top_k, rank_k=config.rank_k)
    ranked = list(ranked[:config.rank_k])
    index = SimpleNamespace(corpus=corpus, search=lambda _question, _method, limit: ranked[:limit])
    query = InferenceRequest(question=question, methods=[method])
    result = None
    started = time.perf_counter()
    for event in _event_stream(index, generator, query, Event(), retrieval_config):
        if event['type'] == 'error':
            raise RuntimeError(event['message'])
        if event['type'] == 'result':
            result = event
    if result is None:
        raise RuntimeError('Generation returned no result')
    end_to_end_seconds = time.perf_counter() - started
    selected = ranked[:config.top_k]
    included = result['prompt_ids']
    gold = list(gold_ids)
    cited = [item['id'] for item in result['legal_citations']]
    return {
        'review_id': 'A' + hashlib.sha256(f'{run_label}|{question_id}|{method}'.encode()).hexdigest()[:12],
        'method': method, 'question_id': question_id, 'question': question,
        'reference_answer': reference_answer,
        'answer': result['answer'], 'raw_answer': result['raw_answer'],
        'answer_issue': result['answer_issue'], 'gold_ids': gold, 'top_k_ids': selected,
        'candidate_source_ids': result.get('candidate_source_ids', {}),
        'candidate_ids': result.get('candidate_ids', []), 'selected_ids': result.get('selected_ids', []),
        'raw_selection': result.get('raw_selection'),
        'selection_ms': result.get('selection_ms'),
        'prompt_ids': included, 'omitted_ids': result['omitted_ids'], 'cited_ids': cited,
        'invalid_ids': result['invalid_ids'], 'valid_citations': len(cited),
        'total_citations': len(cited), 'gold_cited': int(bool(set(gold) & set(cited))),
        'gold_in_top_k': int(bool(set(gold) & set(selected))),
        'gold_in_prompt': int(bool(set(gold) & set(included))),
        'context_recall': len(set(gold) & set(included)) / len(set(gold)) if gold else 0.0,
        'abstained': int(result['answer'] == ABSTAIN_TEXT),
        'input_tokens': result['input_tokens'], 'output_tokens': result['output_tokens'],
        'output_token_limit_reached': None,
        'generation_seconds': result['generation_ms'] / 1000 if result['generation_ms'] is not None else None,
        'end_to_end_seconds': end_to_end_seconds,
    }
