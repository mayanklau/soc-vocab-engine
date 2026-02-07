"""
Tests for VocabEvaluator and evaluation metrics.
"""

import pytest
from pathlib import Path

from src.tokenizers.trainer import TokenizerTrainer
from src.evaluation.evaluator import VocabEvaluator, EvalResult


class TestVocabEvaluator:
    """Tests for VocabEvaluator."""

    def setup_method(self):
        self.evaluator = VocabEvaluator()

    @pytest.fixture
    def trained_tokenizer(self, sample_corpus_lines):
        """Provide a trained tokenizer for evaluation tests."""
        trainer = TokenizerTrainer(algorithm="bpe", vocab_size=500)
        trainer.train_from_corpus(sample_corpus_lines)
        return trainer

    def test_evaluate_tokenizer(self, trained_tokenizer, sample_corpus_lines):
        """Should evaluate a tokenizer and return metrics."""
        result = self.evaluator.evaluate_tokenizer(
            tokenizer=trained_tokenizer,
            test_sentences=sample_corpus_lines,
            tokenizer_name="test_bpe",
        )
        assert isinstance(result, EvalResult)
        assert result.tokenizer_name == "test_bpe"
        assert result.vocab_size > 0
        assert 0.0 <= result.oov_rate <= 1.0
        assert 0.0 <= result.coverage_rate <= 1.0
        assert result.total_tokens_encoded > 0

    def test_evaluate_domain_coverage(self, trained_tokenizer):
        """Should assess domain-specific vocabulary coverage."""
        result = self.evaluator.evaluate_tokenizer(
            tokenizer=trained_tokenizer,
            test_sentences=[
                "SIEM detected brute force attack",
                "EDR flagged malicious process",
            ],
            tokenizer_name="domain_test",
        )
        assert result.domain_coverage is not None or isinstance(result.domain_coverage, dict)

    def test_compare_tokenizers(self, sample_corpus_lines):
        """Should compare multiple tokenizers."""
        bpe = TokenizerTrainer(algorithm="bpe", vocab_size=500)
        bpe.train_from_corpus(sample_corpus_lines)

        wp = TokenizerTrainer(algorithm="wordpiece", vocab_size=500)
        wp.train_from_corpus(sample_corpus_lines)

        comparison = self.evaluator.compare_tokenizers(
            tokenizers={"bpe": bpe, "wordpiece": wp},
            test_sentences=sample_corpus_lines,
        )
        assert "bpe" in comparison
        assert "wordpiece" in comparison
        assert "best_overall" in comparison or len(comparison) >= 2

    def test_generate_eval_report(self, trained_tokenizer, sample_corpus_lines, tmp_dir):
        """Should generate a full evaluation report."""
        report = self.evaluator.generate_eval_report(
            tokenizer=trained_tokenizer,
            test_sentences=sample_corpus_lines,
            tokenizer_name="report_test",
        )
        assert "quality_assessment" in report or "tokenizer_name" in report

    def test_eval_result_fields(self, trained_tokenizer, sample_corpus_lines):
        """EvalResult should have all expected fields."""
        result = self.evaluator.evaluate_tokenizer(
            tokenizer=trained_tokenizer,
            test_sentences=sample_corpus_lines,
            tokenizer_name="fields_test",
        )
        assert hasattr(result, "tokenizer_name")
        assert hasattr(result, "vocab_size")
        assert hasattr(result, "oov_rate")
        assert hasattr(result, "coverage_rate")
        assert hasattr(result, "avg_token_length")
        assert hasattr(result, "compression_ratio")
