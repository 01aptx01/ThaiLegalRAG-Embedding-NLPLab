import unittest

from thai_legal_rag import generation
from thai_legal_rag.inference_generation import (
    canonicalize_answer,
    citation_audit,
    extract_answer_body,
    grounded_excerpt,
    resolve_draft,
)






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
            '{"answer": "ครบ 15 ปี", "sources": [824]}',
            "ครบ 15 ปี [1, 2]",
        ):
            with self.subTest(raw=raw):
                self.assertTrue(resolve_draft(raw, source_ids)[1])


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





if __name__ == "__main__":
    unittest.main()
