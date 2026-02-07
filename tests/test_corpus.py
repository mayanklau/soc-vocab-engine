"""
Tests for CybersecurityCorpus and CorpusAugmenter.
"""

import json
import pytest
from pathlib import Path

from src.corpus.cybersecurity_corpus import CybersecurityCorpus, VocabEntry
from src.corpus.augmentation import CorpusAugmenter


class TestCybersecurityCorpus:
    """Tests for the CybersecurityCorpus class."""

    def setup_method(self):
        self.corpus = CybersecurityCorpus()

    def test_corpus_initialization(self):
        """Corpus should initialize with entries."""
        entries = self.corpus.entries
        assert len(entries) > 0
        assert all(isinstance(e, VocabEntry) for e in entries)

    def test_entry_structure(self):
        """Each VocabEntry should have required fields populated."""
        for entry in self.corpus.entries[:20]:
            assert entry.term, f"Entry missing term"
            assert entry.domain, f"Entry {entry.term} missing domain"
            assert entry.definition, f"Entry {entry.term} missing definition"
            assert len(entry.context_sentences) > 0, (
                f"Entry {entry.term} has no context sentences"
            )

    def test_get_entries_by_domain(self):
        """Should filter entries by domain."""
        mitre = self.corpus.get_entries_by_domain("mitre_attack")
        assert len(mitre) > 0
        assert all(e.domain == "mitre_attack" for e in mitre)

    def test_get_entries_by_agent(self):
        """Should filter entries relevant to a specific agent."""
        detection_entries = self.corpus.get_entries_by_agent("detection")
        assert len(detection_entries) > 0
        for entry in detection_entries:
            assert "detection" in entry.agent_relevance

    def test_get_training_corpus(self):
        """Should generate a list of training sentences."""
        corpus = self.corpus.get_training_corpus()
        assert isinstance(corpus, list)
        assert len(corpus) > 100
        assert all(isinstance(s, str) for s in corpus)

    def test_generate_training_file(self, tmp_dir):
        """Should write a training file to disk."""
        out_path = tmp_dir / "training_corpus.txt"
        self.corpus.generate_training_file(str(out_path))
        assert out_path.exists()
        lines = out_path.read_text().strip().split("\n")
        assert len(lines) > 100

    def test_export_vocabulary_json(self, tmp_dir):
        """Should export vocabulary as JSON."""
        out_path = tmp_dir / "vocab.json"
        self.corpus.export_vocabulary_json(str(out_path))
        assert out_path.exists()
        data = json.loads(out_path.read_text())
        assert "entries" in data
        assert len(data["entries"]) > 0

    def test_get_abbreviation_map(self):
        """Should return a mapping of abbreviations to full terms."""
        abbr_map = self.corpus.get_abbreviation_map()
        assert isinstance(abbr_map, dict)
        assert len(abbr_map) > 0

    def test_get_statistics(self):
        """Should return corpus statistics."""
        stats = self.corpus.get_statistics()
        assert "total_entries" in stats
        assert "domains" in stats
        assert stats["total_entries"] > 0

    def test_all_domains_represented(self):
        """Corpus should cover all critical security domains."""
        stats = self.corpus.get_statistics()
        domains = set(stats["domains"].keys())
        required_domains = {
            "mitre_attack", "network_security", "endpoint_security",
            "cloud_security", "identity_security", "threat_intelligence",
            "incident_response", "siem_soar",
        }
        missing = required_domains - domains
        assert not missing, f"Missing required domains: {missing}"


class TestCorpusAugmenter:
    """Tests for the CorpusAugmenter class."""

    def setup_method(self):
        self.augmenter = CorpusAugmenter()

    def test_augment_corpus_synonym(self):
        """Synonym replacement should produce additional variations."""
        original = ["The malware attack compromised the network."]
        augmented = self.augmenter.augment_corpus(
            original, enable_synonym=True, enable_abbreviation=False,
            enable_case_variation=False,
        )
        assert len(augmented) >= len(original)

    def test_augment_corpus_abbreviation(self):
        """Abbreviation expansion should produce additional variations."""
        original = ["The SIEM detected an IOC from the APT group."]
        augmented = self.augmenter.augment_corpus(
            original, enable_synonym=False, enable_abbreviation=True,
            enable_case_variation=False,
        )
        assert len(augmented) >= len(original)

    def test_augment_corpus_case_variation(self):
        """Case variation should produce lowercase and uppercase versions."""
        original = ["EDR detected suspicious process injection."]
        augmented = self.augmenter.augment_corpus(
            original, enable_synonym=False, enable_abbreviation=False,
            enable_case_variation=True,
        )
        assert len(augmented) >= len(original)

    def test_template_based_generation(self):
        """Template generation should produce valid sentences."""
        templates = self.augmenter.generate_from_templates(count_per_template=5)
        assert len(templates) > 0
        assert all(isinstance(t, str) for t in templates)

    def test_deduplication(self):
        """Augmenter should remove duplicate entries."""
        original = ["duplicate line", "duplicate line", "unique line"]
        augmented = self.augmenter.augment_corpus(
            original, enable_synonym=False, enable_abbreviation=False,
            enable_case_variation=False,
        )
        lower_lines = [line.lower() for line in augmented]
        assert len(lower_lines) == len(set(lower_lines))

    def test_agent_specific_corpus(self):
        """Should generate agent-specific weighted corpus."""
        corpus = self.augmenter.generate_agent_corpus(
            agent_name="detection",
            domains=["network_security", "endpoint_security"],
            domain_weights={"network_security": 2.0, "endpoint_security": 1.5},
        )
        assert len(corpus) > 0
