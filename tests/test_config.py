"""Validate centralized runtime defaults and compatibility of legacy settings."""

import dataclasses
import unittest
from dataclasses import replace

from thai_legal_rag.config import (
    DEFAULT_RETRIEVAL_CONFIG,
    DEFAULT_TYPHOON_API_CONFIG,
    DEFAULT_WEB_CONFIG,
    RetrievalConfig,
    RunConfig,
    TyphoonAPIConfig,
)


class RuntimeConfigTests(unittest.TestCase):
    def test_run_config_retains_historical_field_schema_and_defaults(self):
        self.assertEqual(
            [field.name for field in dataclasses.fields(RunConfig)],
            [
                "mode", "retrieval_only", "output_dir", "device", "seed", "pilot_questions",
                "pilot_generation_questions", "test_generation_questions", "corpus_revision",
                "pilot_revision", "test_revision", "bge_revision", "generator_revision",
                "bge_batch_size", "top_k", "rank_k", "bge_id", "bge_max_tokens",
                "generator_id", "max_input_tokens", "max_new_tokens",
            ],
        )
        config = RunConfig()
        self.assertEqual((config.top_k, config.rank_k), (DEFAULT_RETRIEVAL_CONFIG.top_k, DEFAULT_RETRIEVAL_CONFIG.rank_k))
        self.assertEqual((config.mode, config.max_new_tokens), ("pilot", 256))

    def test_context_budget_must_include_prompt_overhead_and_largest_output(self):
        self.assertEqual(
            DEFAULT_TYPHOON_API_CONFIG.max_input_tokens
            + DEFAULT_TYPHOON_API_CONFIG.max_new_tokens
            + DEFAULT_TYPHOON_API_CONFIG.prompt_overhead_tokens,
            DEFAULT_TYPHOON_API_CONFIG.context_limit_tokens,
        )
        with self.assertRaisesRegex(ValueError, "context_limit_tokens"):
            replace(DEFAULT_TYPHOON_API_CONFIG, max_input_tokens=6145)

    def test_retrieval_config_rejects_top_k_beyond_rank_k(self):
        with self.assertRaisesRegex(ValueError, "top_k must not exceed rank_k"):
            RetrievalConfig(top_k=11, rank_k=10)

    def test_web_port_zero_remains_valid_for_ephemeral_binding(self):
        config = replace(DEFAULT_WEB_CONFIG, port=0)
        self.assertEqual(config.port, 0)

    def test_runtime_configs_are_immutable(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            DEFAULT_TYPHOON_API_CONFIG.temperature = 0.5


if __name__ == "__main__":
    unittest.main()
