"""
Tokenizer Training Engine.

Supports BPE, WordPiece, and Unigram tokenizer training with
cybersecurity-specific special tokens and domain-aware vocabulary.
"""

from __future__ import annotations

import json
import os
import time
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import structlog

logger = structlog.get_logger(__name__)


class TokenizerType(str, Enum):
    BPE = "bpe"
    WORDPIECE = "wordpiece"
    UNIGRAM = "unigram"


class TokenizerTrainer:
    """
    Trains cybersecurity-specific tokenizers using the HuggingFace tokenizers library.
    Supports BPE, WordPiece, and Unigram models with domain-specific special tokens.
    """

    # Default special tokens for SOC domain
    DEFAULT_SPECIAL_TOKENS = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "[ALERT]", "[IOC]", "[CVE]", "[MITRE]",
        "[SEVERITY_CRITICAL]", "[SEVERITY_HIGH]", "[SEVERITY_MEDIUM]",
        "[SEVERITY_LOW]", "[SEVERITY_INFO]",
        "[AGENT_DETECTION]", "[AGENT_TRIAGE]", "[AGENT_THREAT_INTEL]",
        "[AGENT_INVESTIGATION]", "[AGENT_RESPONSE]", "[AGENT_HUNTING]",
        "[AGENT_FORENSICS]", "[AGENT_COMPLIANCE]", "[AGENT_ORCHESTRATOR]",
        "[CHATBOT]",
        "[IP_ADDR]", "[DOMAIN]", "[HASH_MD5]", "[HASH_SHA1]", "[HASH_SHA256]",
        "[CVE_ID]", "[MITRE_TECHNIQUE]", "[MITRE_TACTIC]",
        "[FILE_PATH]", "[REGISTRY_KEY]", "[PROCESS_NAME]",
        "[TIMESTAMP]", "[USER]", "[HOSTNAME]",
    ]

    def __init__(
        self,
        tokenizer_type: TokenizerType = TokenizerType.BPE,
        vocab_size: int = 52000,
        min_frequency: int = 2,
        special_tokens: Optional[list[str]] = None,
        show_progress: bool = True,
    ):
        self.tokenizer_type = tokenizer_type
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.special_tokens = special_tokens or self.DEFAULT_SPECIAL_TOKENS
        self.show_progress = show_progress
        self.tokenizer = None
        self._build_tokenizer()

    def _build_tokenizer(self):
        """Initialize the tokenizer model based on type."""
        from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers, decoders

        if self.tokenizer_type == TokenizerType.BPE:
            self.tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
            self.trainer = trainers.BpeTrainer(
                vocab_size=self.vocab_size,
                min_frequency=self.min_frequency,
                special_tokens=self.special_tokens,
                show_progress=self.show_progress,
            )
            self.tokenizer.decoder = decoders.BPEDecoder()

        elif self.tokenizer_type == TokenizerType.WORDPIECE:
            self.tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
            self.trainer = trainers.WordPieceTrainer(
                vocab_size=self.vocab_size,
                min_frequency=self.min_frequency,
                special_tokens=self.special_tokens,
                show_progress=self.show_progress,
            )
            self.tokenizer.decoder = decoders.WordPiece()

        elif self.tokenizer_type == TokenizerType.UNIGRAM:
            self.tokenizer = Tokenizer(models.Unigram())
            self.trainer = trainers.UnigramTrainer(
                vocab_size=self.vocab_size,
                special_tokens=self.special_tokens,
                show_progress=self.show_progress,
            )

        # Normalizer: NFD Unicode normalization + lowercase option
        self.tokenizer.normalizer = normalizers.Sequence([
            normalizers.NFD(),
            normalizers.StripAccents(),
        ])

        # Pre-tokenizer: whitespace + punctuation
        self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.WhitespaceSplit(),
            pre_tokenizers.Punctuation(),
        ])

    def train_from_files(self, file_paths: list[str]) -> dict[str, Any]:
        """Train tokenizer from text files."""
        logger.info("Starting tokenizer training",
                     type=self.tokenizer_type.value,
                     vocab_size=self.vocab_size,
                     files=len(file_paths))

        start_time = time.time()
        self.tokenizer.train(file_paths, trainer=self.trainer)
        elapsed = time.time() - start_time

        stats = {
            "tokenizer_type": self.tokenizer_type.value,
            "vocab_size": self.tokenizer.get_vocab_size(),
            "training_time_seconds": round(elapsed, 2),
            "num_files": len(file_paths),
            "special_tokens": len(self.special_tokens),
        }

        logger.info("Tokenizer training complete", **stats)
        return stats

    def train_from_corpus(self, corpus_lines: list[str]) -> dict[str, Any]:
        """Train tokenizer from in-memory corpus."""
        from tokenizers import trainers

        logger.info("Training tokenizer from corpus",
                     type=self.tokenizer_type.value,
                     corpus_size=len(corpus_lines))

        start_time = time.time()

        # Use iterator for memory efficiency
        class CorpusIterator:
            def __init__(self, lines):
                self.lines = lines
            def __iter__(self):
                return iter(self.lines)
            def __len__(self):
                return len(self.lines)

        iterator = CorpusIterator(corpus_lines)
        self.tokenizer.train_from_iterator(iterator, trainer=self.trainer)
        elapsed = time.time() - start_time

        stats = {
            "tokenizer_type": self.tokenizer_type.value,
            "vocab_size": self.tokenizer.get_vocab_size(),
            "training_time_seconds": round(elapsed, 2),
            "corpus_lines": len(corpus_lines),
            "special_tokens": len(self.special_tokens),
        }

        logger.info("Tokenizer training complete", **stats)
        return stats

    def encode(self, text: str) -> dict[str, Any]:
        """Encode text and return tokens with metadata."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not trained yet")

        encoding = self.tokenizer.encode(text)
        return {
            "tokens": encoding.tokens,
            "ids": encoding.ids,
            "attention_mask": encoding.attention_mask,
            "num_tokens": len(encoding.tokens),
            "offsets": encoding.offsets,
        }

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back to text."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not trained yet")
        return self.tokenizer.decode(ids)

    def get_vocab(self) -> dict[str, int]:
        """Get the full vocabulary."""
        return self.tokenizer.get_vocab()

    def save(self, output_dir: str, name: Optional[str] = None):
        """Save tokenizer to disk."""
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        name = name or f"soc_{self.tokenizer_type.value}_tokenizer"
        tokenizer_path = path / f"{name}.json"
        self.tokenizer.save(str(tokenizer_path))

        # Save metadata
        meta_path = path / f"{name}_meta.json"
        meta = {
            "name": name,
            "type": self.tokenizer_type.value,
            "vocab_size": self.tokenizer.get_vocab_size(),
            "special_tokens": self.special_tokens,
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info("Tokenizer saved", path=str(tokenizer_path))
        return str(tokenizer_path)

    @classmethod
    def load(cls, tokenizer_path: str) -> "TokenizerTrainer":
        """Load a trained tokenizer from disk."""
        from tokenizers import Tokenizer

        instance = cls.__new__(cls)
        instance.tokenizer = Tokenizer.from_file(tokenizer_path)

        # Load metadata if available
        meta_path = tokenizer_path.replace(".json", "_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            instance.tokenizer_type = TokenizerType(meta.get("type", "bpe"))
            instance.special_tokens = meta.get("special_tokens", cls.DEFAULT_SPECIAL_TOKENS)
            instance.vocab_size = meta.get("vocab_size", 52000)
        else:
            instance.tokenizer_type = TokenizerType.BPE
            instance.special_tokens = cls.DEFAULT_SPECIAL_TOKENS
            instance.vocab_size = instance.tokenizer.get_vocab_size()

        return instance


class MultiTokenizerTrainer:
    """Train multiple tokenizer types and compare results."""

    def __init__(self, vocab_size: int = 52000, min_frequency: int = 2,
                 special_tokens: Optional[list[str]] = None):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.special_tokens = special_tokens
        self.trainers: dict[str, TokenizerTrainer] = {}
        self.results: dict[str, dict] = {}

    def train_all(self, corpus_lines: list[str],
                  types: Optional[list[TokenizerType]] = None) -> dict[str, dict]:
        """Train all tokenizer types and return comparison."""
        types = types or [TokenizerType.BPE, TokenizerType.WORDPIECE, TokenizerType.UNIGRAM]

        for tt in types:
            logger.info(f"Training {tt.value} tokenizer...")
            trainer = TokenizerTrainer(
                tokenizer_type=tt,
                vocab_size=self.vocab_size,
                min_frequency=self.min_frequency,
                special_tokens=self.special_tokens,
            )
            stats = trainer.train_from_corpus(corpus_lines)
            self.trainers[tt.value] = trainer
            self.results[tt.value] = stats

        return self.results

    def compare_encoding(self, text: str) -> dict[str, Any]:
        """Compare how different tokenizers encode the same text."""
        comparison = {}
        for name, trainer in self.trainers.items():
            enc = trainer.encode(text)
            comparison[name] = {
                "tokens": enc["tokens"],
                "num_tokens": enc["num_tokens"],
                "token_ids": enc["ids"],
            }
        return comparison

    def save_all(self, output_dir: str):
        """Save all trained tokenizers."""
        for name, trainer in self.trainers.items():
            trainer.save(output_dir, name=f"soc_{name}_tokenizer")

    def get_best_tokenizer(self, test_sentences: list[str]) -> str:
        """Determine best tokenizer based on efficiency (fewest tokens)."""
        total_tokens = {name: 0 for name in self.trainers}

        for sentence in test_sentences:
            for name, trainer in self.trainers.items():
                enc = trainer.encode(sentence)
                total_tokens[name] += enc["num_tokens"]

        best = min(total_tokens, key=total_tokens.get)
        logger.info("Best tokenizer determined",
                     winner=best,
                     token_counts=total_tokens)
        return best
