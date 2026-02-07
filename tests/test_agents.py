"""
Tests for AgentVocabProfile and AgentVocabManager.
"""

import pytest
from pathlib import Path

from src.agents.profile_manager import AgentVocabProfile, AgentVocabManager


class TestAgentVocabProfile:
    """Tests for AgentVocabProfile dataclass."""

    def test_profile_creation(self):
        """Should create a valid profile."""
        profile = AgentVocabProfile(
            name="test_agent",
            description="Test agent profile",
            primary_domains=["network_security"],
            secondary_domains=["endpoint_security"],
            domain_weights={"network_security": 2.0, "endpoint_security": 1.0},
            vocab_size=30000,
            tokenizer_type="bpe",
        )
        assert profile.name == "test_agent"
        assert profile.vocab_size == 30000
        assert "network_security" in profile.primary_domains


class TestAgentVocabManager:
    """Tests for AgentVocabManager."""

    def setup_method(self):
        self.manager = AgentVocabManager()

    def test_list_agents(self):
        """Should list all predefined agents."""
        agents = self.manager.list_agents()
        assert len(agents) >= 10
        expected = {"detection", "triage", "threat_intel", "investigation",
                    "response", "hunting", "forensics", "compliance",
                    "orchestrator", "chatbot"}
        assert expected.issubset(set(agents))

    def test_get_profile(self):
        """Should return a valid profile for each agent."""
        for agent_name in self.manager.list_agents():
            profile = self.manager.get_profile(agent_name)
            assert isinstance(profile, AgentVocabProfile)
            assert profile.name == agent_name
            assert profile.vocab_size > 0
            assert len(profile.primary_domains) > 0

    def test_invalid_agent(self):
        """Should raise error for unknown agent."""
        with pytest.raises((KeyError, ValueError)):
            self.manager.get_profile("nonexistent_agent")

    def test_generate_agent_corpus(self):
        """Should generate a training corpus for an agent."""
        corpus = self.manager.generate_agent_corpus("detection")
        assert isinstance(corpus, list)
        assert len(corpus) > 50

    def test_agent_corpus_domain_weighted(self):
        """Agent corpus should emphasize primary domains."""
        corpus_detection = self.manager.generate_agent_corpus("detection")
        corpus_compliance = self.manager.generate_agent_corpus("compliance")
        assert len(corpus_detection) > 0
        assert len(corpus_compliance) > 0
        # They should have different content distributions
        set_det = set(corpus_detection[:50])
        set_comp = set(corpus_compliance[:50])
        assert set_det != set_comp

    def test_get_agent_statistics(self):
        """Should return statistics for all agents."""
        stats = self.manager.get_agent_statistics()
        assert isinstance(stats, dict)
        assert len(stats) >= 10
        for agent_name, agent_stats in stats.items():
            assert "vocab_size" in agent_stats
            assert "primary_domains" in agent_stats

    def test_train_agent_tokenizer(self, tmp_dir):
        """Should train a tokenizer for an agent."""
        tokenizer = self.manager.train_agent_tokenizer(
            "detection", vocab_size_override=500
        )
        assert tokenizer is not None
        tokens = tokenizer.encode("SIEM alert detected brute force attack")
        assert len(tokens) > 0

    def test_export_agent_corpus(self, tmp_dir):
        """Should export agent corpus to file."""
        out_path = tmp_dir / "detection_corpus.txt"
        self.manager.export_agent_corpus("detection", str(out_path))
        assert out_path.exists()
        lines = out_path.read_text().strip().split("\n")
        assert len(lines) > 0
