import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from thai_legal_rag.benchmark_generation import run_generation
from thai_legal_rag.config import RunConfig


class BenchmarkGenerationTests(unittest.TestCase):
    def test_benchmark_uses_web_answer_and_writes_review_artifacts(self):
        class Generator:
            def events(self, question, ids, corpus, cancelled):
                yield {'type': 'result', 'raw_answer': 'คำตอบ [S00001]', 'prompt_ids': ids,
                       'omitted_ids': [], 'input_tokens': 10, 'output_tokens': 5, 'generation_ms': 50,
                       'candidate_source_ids': {'1': 'S00001'}, 'candidate_ids': ['S00001'],
                       'raw_selection': '[ 1 ]', 'selected_ids': ['S00001']}
            def verify_answer(self, question, answer, citations):
                return False
            def close(self):
                self.closed = True
        generator = Generator()
        corpus = {'S00001': {'law_name': 'กฎหมาย', 'section_num': '1', 'section_content': 'ตัวบท'}}
        questions = pd.DataFrame([{'question_id': 'q1', 'reference_answer': 'อ้างอิง'}]).set_index('question_id')
        retrieval = pd.DataFrame([{'question_id': 'q1', 'question': 'คำถาม', 'method': 'R1',
                                   'retrieved_ids': ['S00001'], 'gold_ids': ['S00001']}])
        with tempfile.TemporaryDirectory() as directory, patch('thai_legal_rag.benchmark_generation.TyphoonAPIGenerator.load', return_value=generator):
            run_generation(corpus, questions, retrieval, RunConfig(), directory)
            record = json.loads((Path(directory) / 'generation_rows.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(record['answer'], 'หลักฐานไม่เพียงพอ')
            self.assertEqual(record['answer_issue'], 'unsupported_answer')
            self.assertEqual(record['cited_ids'], [])
            self.assertEqual(record['raw_answer'], 'คำตอบ [S00001]')
            self.assertEqual(record.get('candidate_source_ids'), {'1': 'S00001'})
            self.assertEqual(record.get('candidate_ids'), ['S00001'])
            self.assertEqual(record.get('raw_selection'), '[ 1 ]')
            self.assertEqual(record.get('selected_ids'), ['S00001'])
            self.assertTrue((Path(directory) / 'review_template.csv').is_file())
            self.assertTrue(generator.closed)
