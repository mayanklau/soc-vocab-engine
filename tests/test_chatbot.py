"""
Tests for ChatbotVocabManager, intent classification, and entity extraction.
"""

import json
import pytest
from pathlib import Path

from src.chatbot.vocab_manager import (
    ChatbotVocabManager,
    IntentCategory,
    ChatbotEntity,
)


class TestChatbotVocabManager:
    """Tests for ChatbotVocabManager."""

    def setup_method(self):
        self.manager = ChatbotVocabManager()

    def test_initialization(self):
        """Manager should initialize with templates and keywords."""
        assert len(self.manager.templates) > 0
        assert len(self.manager.intent_keywords) > 0
        assert len(self.manager.entity_patterns) > 0
        assert len(self.manager.response_vocabulary) > 0

    def test_classify_alert_intent(self):
        """Should classify alert-related queries."""
        intents = self.manager.classify_intent("show me critical alerts from today")
        assert len(intents) > 0
        top_intent = intents[0][0]
        assert top_intent == IntentCategory.ALERT_QUERY

    def test_classify_incident_intent(self):
        """Should classify incident status queries."""
        intents = self.manager.classify_intent("what is the status of incident INC-1234")
        assert len(intents) > 0
        assert IntentCategory.INCIDENT_STATUS in [i[0] for i in intents]

    def test_classify_threat_intel_intent(self):
        """Should classify threat intelligence queries."""
        intents = self.manager.classify_intent("look up threat intelligence for this IOC")
        assert len(intents) > 0
        assert IntentCategory.THREAT_INTEL in [i[0] for i in intents]

    def test_classify_response_action_intent(self):
        """Should classify response action queries."""
        intents = self.manager.classify_intent("isolate host WS-PC-042 immediately")
        assert len(intents) > 0
        assert IntentCategory.RESPONSE_ACTION in [i[0] for i in intents]

    def test_classify_hunting_intent(self):
        """Should classify threat hunting queries."""
        intents = self.manager.classify_intent("hunt for lateral movement activity")
        assert len(intents) > 0
        assert IntentCategory.HUNTING_QUERY in [i[0] for i in intents]

    def test_classify_escalation_intent(self):
        """Should classify escalation requests."""
        intents = self.manager.classify_intent("escalate this to the CISO immediately")
        assert len(intents) > 0
        assert IntentCategory.ESCALATION in [i[0] for i in intents]

    def test_classify_fallback(self):
        """Unknown queries should fall back to general help."""
        intents = self.manager.classify_intent("xyzzy foobar nonsense")
        assert len(intents) > 0
        top_intent = intents[0][0]
        assert top_intent == IntentCategory.GENERAL_HELP

    def test_extract_ip_entity(self):
        """Should extract IP addresses."""
        entities = self.manager.extract_entities(
            "Block IP 192.168.1.100 on the firewall"
        )
        ip_entities = [e for e in entities if e.entity_type == "ip_address"]
        assert len(ip_entities) >= 1
        assert ip_entities[0].value == "192.168.1.100"

    def test_extract_cve_entity(self):
        """Should extract CVE identifiers."""
        entities = self.manager.extract_entities(
            "Check if we are affected by CVE-2024-3400"
        )
        cve_entities = [e for e in entities if e.entity_type == "cve_id"]
        assert len(cve_entities) >= 1
        assert "CVE-2024-3400" in cve_entities[0].value

    def test_extract_mitre_entity(self):
        """Should extract MITRE technique IDs."""
        entities = self.manager.extract_entities(
            "Show MITRE mapping for T1059.001"
        )
        mitre_entities = [e for e in entities if e.entity_type == "mitre_technique"]
        assert len(mitre_entities) >= 1

    def test_extract_severity_entity(self):
        """Should extract severity levels."""
        entities = self.manager.extract_entities("show critical alerts only")
        sev = [e for e in entities if e.entity_type == "severity"]
        assert len(sev) >= 1
        assert sev[0].value.lower() == "critical"

    def test_extract_hash_entity(self):
        """Should extract file hashes."""
        md5 = "d41d8cd98f00b204e9800998ecf8427e"
        entities = self.manager.extract_entities(f"Check hash {md5}")
        hash_ents = [e for e in entities if "hash" in e.entity_type]
        assert len(hash_ents) >= 1

    def test_extract_multiple_entities(self):
        """Should extract multiple entity types from one query."""
        text = (
            "Investigate IP 10.0.0.1 related to CVE-2021-44228 "
            "with critical severity"
        )
        entities = self.manager.extract_entities(text)
        types = {e.entity_type for e in entities}
        assert len(types) >= 2

    def test_get_training_corpus(self):
        """Should generate training corpus for the chatbot."""
        corpus = self.manager.get_training_corpus()
        assert isinstance(corpus, list)
        assert len(corpus) > 50

    def test_get_intent_training_data(self):
        """Should generate labeled intent training data."""
        data = self.manager.get_intent_training_data()
        assert len(data) > 0
        for item in data[:10]:
            assert "text" in item
            assert "intent" in item
            assert "priority" in item

    def test_get_entity_vocabulary(self):
        """Should return entity vocabulary by type."""
        vocab = self.manager.get_entity_vocabulary()
        assert "ip_address" in vocab
        assert "cve_id" in vocab
        assert "mitre_technique" in vocab

    def test_export_chatbot_config(self, tmp_dir):
        """Should export chatbot configuration to JSON."""
        out_path = tmp_dir / "chatbot_config.json"
        config = self.manager.export_chatbot_config(out_path)
        assert out_path.exists()
        assert "intents" in config
        assert "entities" in config
        loaded = json.loads(out_path.read_text())
        assert loaded["version"] == "1.0.0"

    def test_get_statistics(self):
        """Should return chatbot statistics."""
        stats = self.manager.get_statistics()
        assert stats["total_intents"] == len(IntentCategory)
        assert stats["total_templates"] > 0
        assert stats["total_patterns"] > 0
        assert stats["entity_types"] > 0
