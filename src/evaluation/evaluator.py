"""
Vocabulary Evaluation Engine.

Measures tokenizer quality through coverage analysis, OOV rates,
domain-specific metrics, and cross-agent comparison.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import structlog

from ..corpus.cybersecurity_corpus import CyberSecurityCorpus, VocabDomain
from ..tokenizers.trainer import TokenizerTrainer

logger = structlog.get_logger(__name__)


@dataclass
class EvalResult:
    """Evaluation result for a tokenizer."""
    tokenizer_name: str
    vocab_size: int
    total_tokens_encoded: int
    unique_tokens_used: int
    oov_count: int
    oov_rate: float
    avg_token_length: float
    avg_tokens_per_sentence: float
    compression_ratio: float
    domain_coverage: dict[str, float] = field(default_factory=dict)
    top_oov_tokens: list[str] = field(default_factory=list)
    token_frequency_distribution: dict[str, int] = field(default_factory=dict)

    @property
    def coverage_rate(self) -> float:
        return 1.0 - self.oov_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokenizer_name": self.tokenizer_name,
            "vocab_size": self.vocab_size,
            "total_tokens_encoded": self.total_tokens_encoded,
            "unique_tokens_used": self.unique_tokens_used,
            "oov_count": self.oov_count,
            "oov_rate": round(self.oov_rate, 6),
            "coverage_rate": round(self.coverage_rate, 6),
            "avg_token_length": round(self.avg_token_length, 2),
            "avg_tokens_per_sentence": round(self.avg_tokens_per_sentence, 2),
            "compression_ratio": round(self.compression_ratio, 4),
            "domain_coverage": {k: round(v, 4) for k, v in self.domain_coverage.items()},
            "top_oov_tokens": self.top_oov_tokens[:20],
        }


class VocabEvaluator:
    """Comprehensive vocabulary and tokenizer evaluation engine."""

    UNK_TOKENS = {"[UNK]", "<unk>", "▁[UNK]"}

    def __init__(self, corpus: Optional[CyberSecurityCorpus] = None):
        self.corpus = corpus or CyberSecurityCorpus()

    def evaluate_tokenizer(self, tokenizer: TokenizerTrainer,
                            test_sentences: Optional[list[str]] = None,
                            name: str = "tokenizer") -> EvalResult:
        """Run comprehensive evaluation on a tokenizer."""
        if test_sentences is None:
            test_sentences = self.corpus.get_all_context_sentences()

        total_tokens = 0
        total_chars = 0
        oov_count = 0
        token_counter = Counter()
        oov_tokens = Counter()
        all_token_lengths = []

        for sentence in test_sentences:
            enc = tokenizer.encode(sentence)
            tokens = enc["tokens"]
            total_tokens += len(tokens)
            total_chars += len(sentence)

            for token in tokens:
                token_counter[token] += 1
                all_token_lengths.append(len(token))
                if token in self.UNK_TOKENS:
                    oov_count += 1
                    # Try to find what word caused UNK
                    oov_tokens[sentence[:50]] += 1

        oov_rate = oov_count / total_tokens if total_tokens > 0 else 0
        avg_length = sum(all_token_lengths) / len(all_token_lengths) if all_token_lengths else 0
        avg_per_sentence = total_tokens / len(test_sentences) if test_sentences else 0
        compression = total_tokens / total_chars if total_chars > 0 else 0

        # Domain coverage
        domain_cov = self._evaluate_domain_coverage(tokenizer)

        return EvalResult(
            tokenizer_name=name,
            vocab_size=tokenizer.tokenizer.get_vocab_size(),
            total_tokens_encoded=total_tokens,
            unique_tokens_used=len(token_counter),
            oov_count=oov_count,
            oov_rate=oov_rate,
            avg_token_length=avg_length,
            avg_tokens_per_sentence=avg_per_sentence,
            compression_ratio=compression,
            domain_coverage=domain_cov,
            top_oov_tokens=[t for t, _ in oov_tokens.most_common(20)],
            token_frequency_distribution=dict(token_counter.most_common(100)),
        )

    def _evaluate_domain_coverage(self, tokenizer: TokenizerTrainer) -> dict[str, float]:
        """Evaluate tokenizer coverage per vocabulary domain."""
        coverage = {}

        for domain in VocabDomain:
            entries = self.corpus.get_entries_by_domain(domain)
            if not entries:
                continue

            total_terms = 0
            covered_terms = 0

            for entry in entries:
                terms_to_check = [entry.term] + entry.aliases
                if entry.abbreviation:
                    terms_to_check.append(entry.abbreviation)

                for term in terms_to_check:
                    total_terms += 1
                    enc = tokenizer.encode(term)
                    # Term is "covered" if no UNK tokens
                    if not any(t in self.UNK_TOKENS for t in enc["tokens"]):
                        covered_terms += 1

            coverage[domain.value] = covered_terms / total_terms if total_terms > 0 else 0

        return coverage

    def compare_tokenizers(self, tokenizers: dict[str, TokenizerTrainer],
                            test_sentences: Optional[list[str]] = None) -> dict[str, Any]:
        """Compare multiple tokenizers on the same test data."""
        results = {}
        for name, tok in tokenizers.items():
            results[name] = self.evaluate_tokenizer(tok, test_sentences, name=name).to_dict()

        # Determine rankings
        rankings = {
            "best_coverage": min(results, key=lambda k: results[k]["oov_rate"]),
            "best_compression": min(results, key=lambda k: results[k]["compression_ratio"]),
            "smallest_vocab": min(results, key=lambda k: results[k]["vocab_size"]),
            "best_overall": min(results, key=lambda k: (
                results[k]["oov_rate"] * 0.5 + results[k]["compression_ratio"] * 0.3 +
                (results[k]["vocab_size"] / 100000) * 0.2
            )),
        }

        return {"tokenizers": results, "rankings": rankings}

    def evaluate_agent_coverage(self, tokenizer: TokenizerTrainer,
                                 agent_name: str) -> dict[str, Any]:
        """Evaluate how well a tokenizer covers a specific agent's vocabulary."""
        entries = self.corpus.get_entries_by_agent(agent_name)

        covered = 0
        uncovered_terms = []

        for entry in entries:
            enc = tokenizer.encode(entry.term)
            if any(t in self.UNK_TOKENS for t in enc["tokens"]):
                uncovered_terms.append(entry.term)
            else:
                covered += 1

        total = len(entries)
        return {
            "agent": agent_name,
            "total_terms": total,
            "covered_terms": covered,
            "coverage_rate": covered / total if total > 0 else 0,
            "uncovered_terms": uncovered_terms[:20],
        }

    def generate_eval_report(self, result: EvalResult, output_path: str) -> str:
        """Generate evaluation report as JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        report = result.to_dict()
        report["quality_assessment"] = self._assess_quality(result)

        with open(path, "w") as f:
            json.dump(report, f, indent=2)

        return str(path)

    def _assess_quality(self, result: EvalResult) -> dict[str, Any]:
        """Provide quality assessment based on evaluation metrics."""
        issues = []
        recommendations = []

        if result.oov_rate > 0.05:
            issues.append(f"High OOV rate: {result.oov_rate:.2%}")
            recommendations.append("Increase vocab size or add domain-specific terms to corpus")

        if result.oov_rate > 0.02:
            issues.append(f"OOV rate above threshold: {result.oov_rate:.2%}")
            recommendations.append("Review uncovered terms and add relevant training data")

        low_coverage_domains = [
            d for d, c in result.domain_coverage.items() if c < 0.90
        ]
        if low_coverage_domains:
            issues.append(f"Low domain coverage: {low_coverage_domains}")
            recommendations.append(f"Add more training data for: {', '.join(low_coverage_domains)}")

        if result.avg_tokens_per_sentence > 50:
            issues.append(f"High token-per-sentence average: {result.avg_tokens_per_sentence:.1f}")
            recommendations.append("Consider larger vocab size for better compression")

        quality = "EXCELLENT" if not issues else "GOOD" if len(issues) <= 1 else "NEEDS_IMPROVEMENT"

        return {
            "quality_rating": quality,
            "issues": issues,
            "recommendations": recommendations,
            "passing": result.oov_rate <= 0.02 and len(low_coverage_domains) == 0,
        }
