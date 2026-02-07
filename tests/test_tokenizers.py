"""
Tests for TokenizerTrainer, MultiTokenizerTrainer, and SecurityPreTokenizer.
"""

import pytest
from pathlib import Path

from src.tokenizers.trainer import TokenizerTrainer, MultiTokenizerTrainer
from src.tokenizers.security_tokenizer import SecurityPreTokenizer, SecurityToken


class TestTokenizerTrainer:
    """Tests for the TokenizerTrainer class."""

    def test_bpe_trainer_init(self):
        """BPE trainer should initialize correctly."""
        trainer = TokenizerTrainer(algorithm="bpe", vocab_size=1000)
        assert trainer.algorithm == "bpe"
        assert trainer.vocab_size == 1000

    def test_wordpiece_trainer_init(self):
        """WordPiece trainer should initialize correctly."""
        trainer = TokenizerTrainer(algorithm="wordpiece", vocab_size=1000)
        assert trainer.algorithm == "wordpiece"

    def test_unigram_trainer_init(self):
        """Unigram trainer should initialize correctly."""
        trainer = TokenizerTrainer(algorithm="unigram", vocab_size=1000)
        assert trainer.algorithm == "unigram"

    def test_invalid_algorithm(self):
        """Should raise error for invalid algorithm."""
        with pytest.raises((ValueError, KeyError)):
            TokenizerTrainer(algorithm="invalid", vocab_size=1000)

    def test_train_from_corpus(self, sample_corpus_lines, tmp_dir):
        """Should train a tokenizer from corpus lines."""
        trainer = TokenizerTrainer(algorithm="bpe", vocab_size=500)
        trainer.train_from_corpus(sample_corpus_lines)
        tokens = trainer.encode("The SIEM detected an attack.")
        assert len(tokens) > 0
        decoded = trainer.decode(tokens)
        assert isinstance(decoded, str)
        assert len(decoded) > 0

    def test_train_from_file(self, sample_corpus_lines, tmp_dir):
        """Should train from a file on disk."""
        corpus_file = tmp_dir / "train.txt"
        corpus_file.write_text("\n".join(sample_corpus_lines))

        trainer = TokenizerTrainer(algorithm="bpe", vocab_size=500)
        trainer.train_from_files([str(corpus_file)])
        tokens = trainer.encode("malware analysis detected ransomware")
        assert len(tokens) > 0

    def test_save_and_load(self, sample_corpus_lines, tmp_dir):
        """Should save and load a trained tokenizer."""
        trainer = TokenizerTrainer(algorithm="bpe", vocab_size=500)
        trainer.train_from_corpus(sample_corpus_lines)

        save_path = tmp_dir / "tokenizer.json"
        trainer.save(str(save_path))
        assert save_path.exists()

        loaded = TokenizerTrainer(algorithm="bpe", vocab_size=500)
        loaded.load(str(save_path))
        original_tokens = trainer.encode("test sentence")
        loaded_tokens = loaded.encode("test sentence")
        assert original_tokens == loaded_tokens

    def test_get_vocab(self, sample_corpus_lines):
        """Should return vocabulary after training."""
        trainer = TokenizerTrainer(algorithm="bpe", vocab_size=500)
        trainer.train_from_corpus(sample_corpus_lines)
        vocab = trainer.get_vocab()
        assert isinstance(vocab, dict)
        assert len(vocab) > 0

    def test_special_tokens_present(self, sample_corpus_lines):
        """Special tokens should be in the vocabulary."""
        trainer = TokenizerTrainer(algorithm="bpe", vocab_size=500)
        trainer.train_from_corpus(sample_corpus_lines)
        vocab = trainer.get_vocab()
        for special in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]:
            assert special in vocab, f"Missing special token: {special}"


class TestMultiTokenizerTrainer:
    """Tests for the MultiTokenizerTrainer class."""

    def test_train_all(self, sample_corpus_lines, tmp_dir):
        """Should train all three tokenizer types and compare."""
        multi = MultiTokenizerTrainer(vocab_size=500)
        results = multi.train_all(sample_corpus_lines)
        assert "bpe" in results
        assert "wordpiece" in results
        assert "unigram" in results

    def test_compare_encodings(self, sample_corpus_lines):
        """Should compare encoding efficiency across tokenizers."""
        multi = MultiTokenizerTrainer(vocab_size=500)
        multi.train_all(sample_corpus_lines)
        comparison = multi.compare_encodings(
            "The SOC analyst detected a brute force attack."
        )
        assert len(comparison) == 3
        for algo_result in comparison:
            assert "algorithm" in algo_result
            assert "token_count" in algo_result


class TestSecurityPreTokenizer:
    """Tests for the SecurityPreTokenizer class."""

    def setup_method(self):
        self.tokenizer = SecurityPreTokenizer()

    def test_ipv4_detection(self):
        """Should detect IPv4 addresses."""
        tokens = self.tokenizer.tokenize("Connection from 192.168.1.100 blocked.")
        types = [t.token_type for t in tokens]
        assert "ipv4_address" in types or any("IP" in t for t in types)

    def test_hash_detection(self):
        """Should detect MD5 hashes."""
        md5 = "d41d8cd98f00b204e9800998ecf8427e"
        tokens = self.tokenizer.tokenize(f"File hash: {md5}")
        found = any(md5 in t.original or md5 in t.text for t in tokens)
        assert found

    def test_cve_detection(self):
        """Should detect CVE identifiers."""
        tokens = self.tokenizer.tokenize("Patching CVE-2024-3400 urgently.")
        found = any("CVE-2024-3400" in t.original or "CVE" in t.text for t in tokens)
        assert found

    def test_mitre_technique_detection(self):
        """Should detect MITRE ATT&CK technique IDs."""
        tokens = self.tokenizer.tokenize("Technique T1059.001 was observed.")
        found = any("T1059" in t.original or "T1059" in t.text for t in tokens)
        assert found

    def test_extract_iocs(self):
        """Should extract IOCs from text."""
        text = (
            "Alert: IP 10.0.0.1 communicated with malware hash "
            "d41d8cd98f00b204e9800998ecf8427e via CVE-2021-44228."
        )
        iocs = self.tokenizer.extract_iocs(text)
        assert isinstance(iocs, (list, dict))

    def test_normalize_text(self):
        """Should normalize security text."""
        text = "ALERT:  Multiple   spaces   and   SHOUTING"
        normalized = self.tokenizer.normalize_text(text)
        assert "  " not in normalized

    def test_preprocess_corpus(self, sample_corpus_lines):
        """Should preprocess a list of corpus lines."""
        processed = self.tokenizer.preprocess_corpus(sample_corpus_lines)
        assert len(processed) > 0
        assert all(isinstance(line, str) for line in processed)
