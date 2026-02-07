"""
Agent Vocabulary Profile Manager.

Manages per-agent vocabulary profiles, domain weights, and generates
agent-specific training corpora for all SOC agents and the chatbot.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import structlog

from ..corpus.cybersecurity_corpus import CyberSecurityCorpus, VocabDomain
from ..corpus.augmentation import CorpusAugmenter, AugmentationConfig
from ..tokenizers.trainer import TokenizerTrainer, TokenizerType

logger = structlog.get_logger(__name__)


@dataclass
class AgentVocabProfile:
    """Vocabulary profile for a specific SOC agent."""
    agent_id: str
    agent_name: str
    description: str
    primary_domains: list[VocabDomain]
    secondary_domains: list[VocabDomain] = field(default_factory=list)
    domain_weights: dict[str, float] = field(default_factory=dict)
    custom_terms: list[str] = field(default_factory=list)
    custom_patterns: list[str] = field(default_factory=list)
    tokenizer_type: TokenizerType = TokenizerType.BPE
    vocab_size: int = 32000


# Predefined agent profiles
AGENT_PROFILES: dict[str, AgentVocabProfile] = {
    "detection": AgentVocabProfile(
        agent_id="detection",
        agent_name="Detection Agent",
        description="Real-time threat detection using signatures, behavioral analytics, and anomaly detection.",
        primary_domains=[
            VocabDomain.NETWORK_SECURITY, VocabDomain.ENDPOINT_SECURITY,
            VocabDomain.MITRE_ATTACK, VocabDomain.LOG_ANALYSIS,
            VocabDomain.ALERT_MANAGEMENT, VocabDomain.SIEM_SOAR,
        ],
        secondary_domains=[
            VocabDomain.CLOUD_SECURITY, VocabDomain.IDENTITY_SECURITY,
            VocabDomain.APPLICATION_SECURITY, VocabDomain.OCSF,
        ],
        domain_weights={"mitre_attack": 2.0, "network_security": 1.8, "endpoint_security": 1.8,
                        "log_analysis": 1.5, "alert_management": 1.5, "siem_soar": 1.5},
        vocab_size=40000,
    ),
    "triage": AgentVocabProfile(
        agent_id="triage",
        agent_name="Triage Agent",
        description="Alert classification, severity scoring, false positive analysis, and prioritization.",
        primary_domains=[
            VocabDomain.ALERT_MANAGEMENT, VocabDomain.MITRE_ATTACK,
            VocabDomain.SIEM_SOAR, VocabDomain.OCSF,
        ],
        secondary_domains=[
            VocabDomain.NETWORK_SECURITY, VocabDomain.ENDPOINT_SECURITY,
            VocabDomain.THREAT_INTELLIGENCE, VocabDomain.IDENTITY_SECURITY,
        ],
        domain_weights={"alert_management": 2.0, "mitre_attack": 1.5, "siem_soar": 1.5,
                        "ocsf": 1.8},
        vocab_size=35000,
    ),
    "threat_intel": AgentVocabProfile(
        agent_id="threat_intel",
        agent_name="Threat Intelligence Agent",
        description="IOC analysis, threat actor profiling, campaign tracking, and TTP mapping.",
        primary_domains=[
            VocabDomain.THREAT_INTELLIGENCE, VocabDomain.MITRE_ATTACK,
            VocabDomain.MALWARE_ANALYSIS, VocabDomain.CVE_CWE,
        ],
        secondary_domains=[
            VocabDomain.NETWORK_SECURITY, VocabDomain.ENDPOINT_SECURITY,
            VocabDomain.CLOUD_SECURITY, VocabDomain.APPLICATION_SECURITY,
        ],
        domain_weights={"threat_intelligence": 2.5, "mitre_attack": 2.0, "malware_analysis": 1.8,
                        "cve_cwe": 1.5},
        vocab_size=45000,
    ),
    "investigation": AgentVocabProfile(
        agent_id="investigation",
        agent_name="Investigation Agent",
        description="Root cause analysis, timeline reconstruction, evidence collection, and artifact analysis.",
        primary_domains=[
            VocabDomain.DIGITAL_FORENSICS, VocabDomain.LOG_ANALYSIS,
            VocabDomain.NETWORK_SECURITY, VocabDomain.ENDPOINT_SECURITY,
            VocabDomain.MITRE_ATTACK,
        ],
        secondary_domains=[
            VocabDomain.THREAT_INTELLIGENCE, VocabDomain.CLOUD_SECURITY,
            VocabDomain.IDENTITY_SECURITY, VocabDomain.MALWARE_ANALYSIS,
        ],
        domain_weights={"digital_forensics": 2.0, "log_analysis": 1.8, "mitre_attack": 1.5,
                        "network_security": 1.5, "endpoint_security": 1.5},
        vocab_size=42000,
    ),
    "response": AgentVocabProfile(
        agent_id="response",
        agent_name="Response Agent",
        description="Containment, eradication, recovery, playbook execution, and SOAR integration.",
        primary_domains=[
            VocabDomain.INCIDENT_RESPONSE, VocabDomain.SIEM_SOAR,
            VocabDomain.NETWORK_SECURITY, VocabDomain.ENDPOINT_SECURITY,
        ],
        secondary_domains=[
            VocabDomain.CLOUD_SECURITY, VocabDomain.IDENTITY_SECURITY,
            VocabDomain.MITRE_ATTACK, VocabDomain.COMPLIANCE_GOVERNANCE,
        ],
        domain_weights={"incident_response": 2.0, "siem_soar": 1.8, "network_security": 1.5,
                        "endpoint_security": 1.5},
        vocab_size=38000,
    ),
    "hunting": AgentVocabProfile(
        agent_id="hunting",
        agent_name="Threat Hunting Agent",
        description="Proactive hypothesis-driven threat hunting and advanced query construction.",
        primary_domains=[
            VocabDomain.THREAT_HUNTING, VocabDomain.MITRE_ATTACK,
            VocabDomain.LOG_ANALYSIS, VocabDomain.NETWORK_SECURITY,
            VocabDomain.ENDPOINT_SECURITY,
        ],
        secondary_domains=[
            VocabDomain.THREAT_INTELLIGENCE, VocabDomain.MALWARE_ANALYSIS,
            VocabDomain.CLOUD_SECURITY, VocabDomain.IDENTITY_SECURITY,
        ],
        domain_weights={"threat_hunting": 2.5, "mitre_attack": 2.0, "log_analysis": 1.8,
                        "network_security": 1.5},
        vocab_size=42000,
    ),
    "forensics": AgentVocabProfile(
        agent_id="forensics",
        agent_name="Forensics Agent",
        description="Disk/memory/network forensics, malware analysis, and evidence preservation.",
        primary_domains=[
            VocabDomain.DIGITAL_FORENSICS, VocabDomain.MALWARE_ANALYSIS,
            VocabDomain.LOG_ANALYSIS, VocabDomain.CRYPTOGRAPHY,
        ],
        secondary_domains=[
            VocabDomain.NETWORK_SECURITY, VocabDomain.ENDPOINT_SECURITY,
            VocabDomain.MITRE_ATTACK, VocabDomain.COMPLIANCE_GOVERNANCE,
        ],
        domain_weights={"digital_forensics": 2.5, "malware_analysis": 2.0, "log_analysis": 1.5,
                        "cryptography": 1.3},
        vocab_size=40000,
    ),
    "compliance": AgentVocabProfile(
        agent_id="compliance",
        agent_name="Compliance Agent",
        description="Regulatory framework mapping, audit controls, policy enforcement, and reporting.",
        primary_domains=[
            VocabDomain.COMPLIANCE_GOVERNANCE, VocabDomain.DATA_SECURITY,
            VocabDomain.VULNERABILITY_MANAGEMENT,
        ],
        secondary_domains=[
            VocabDomain.IDENTITY_SECURITY, VocabDomain.CLOUD_SECURITY,
            VocabDomain.NETWORK_SECURITY, VocabDomain.ENDPOINT_SECURITY,
        ],
        domain_weights={"compliance_governance": 2.5, "data_security": 1.8,
                        "vulnerability_management": 1.5},
        vocab_size=35000,
    ),
    "orchestrator": AgentVocabProfile(
        agent_id="orchestrator",
        agent_name="Orchestrator Agent",
        description="Workflow management, agent coordination, task routing, escalation, and performance monitoring.",
        primary_domains=[
            VocabDomain.SIEM_SOAR, VocabDomain.INCIDENT_RESPONSE,
            VocabDomain.ALERT_MANAGEMENT, VocabDomain.OCSF,
        ],
        secondary_domains=[
            VocabDomain.COMPLIANCE_GOVERNANCE, VocabDomain.STATUS_REPORTING,
            VocabDomain.GUIDED_WORKFLOW,
        ],
        domain_weights={"siem_soar": 2.0, "incident_response": 1.8, "alert_management": 1.5,
                        "ocsf": 1.5},
        vocab_size=38000,
    ),
    "chatbot": AgentVocabProfile(
        agent_id="chatbot",
        agent_name="SOC Chatbot",
        description="Conversational interface for SOC analysts with guided workflows and status reporting.",
        primary_domains=[
            VocabDomain.CONVERSATIONAL, VocabDomain.GUIDED_WORKFLOW,
            VocabDomain.STATUS_REPORTING, VocabDomain.ALERT_MANAGEMENT,
        ],
        secondary_domains=[
            VocabDomain.INCIDENT_RESPONSE, VocabDomain.MITRE_ATTACK,
            VocabDomain.THREAT_INTELLIGENCE, VocabDomain.SIEM_SOAR,
        ],
        domain_weights={"conversational": 2.0, "guided_workflow": 1.8, "status_reporting": 1.8,
                        "alert_management": 1.5},
        vocab_size=45000,
    ),
}


class AgentVocabManager:
    """Manages vocabulary profiles for all SOC agents."""

    def __init__(self, corpus: Optional[CyberSecurityCorpus] = None):
        self.corpus = corpus or CyberSecurityCorpus()
        self.profiles = dict(AGENT_PROFILES)
        self.augmenter = CorpusAugmenter()
        self._trained_tokenizers: dict[str, TokenizerTrainer] = {}

    def get_profile(self, agent_id: str) -> AgentVocabProfile:
        """Get vocabulary profile for an agent."""
        if agent_id not in self.profiles:
            raise ValueError(f"Unknown agent: {agent_id}. Available: {list(self.profiles.keys())}")
        return self.profiles[agent_id]

    def list_agents(self) -> list[dict[str, str]]:
        """List all available agent profiles."""
        return [
            {"id": p.agent_id, "name": p.agent_name, "description": p.description}
            for p in self.profiles.values()
        ]

    def generate_agent_corpus(self, agent_id: str,
                               augment: bool = True) -> list[str]:
        """Generate training corpus for a specific agent with domain weighting."""
        profile = self.get_profile(agent_id)
        corpus_lines = []

        # Primary domains with full weight
        for domain in profile.primary_domains:
            entries = self.corpus.get_entries_by_domain(domain)
            weight = profile.domain_weights.get(domain.value, 1.5)
            for entry in entries:
                repeat = max(1, int(weight * entry.weight))
                for _ in range(repeat):
                    corpus_lines.append(entry.term)
                    if entry.abbreviation:
                        corpus_lines.append(f"{entry.term} ({entry.abbreviation})")
                    corpus_lines.append(entry.definition)
                    corpus_lines.extend(entry.context_sentences)
                    corpus_lines.extend(entry.aliases)

        # Secondary domains with reduced weight
        for domain in profile.secondary_domains:
            entries = self.corpus.get_entries_by_domain(domain)
            for entry in entries:
                corpus_lines.append(entry.term)
                corpus_lines.append(entry.definition)
                corpus_lines.extend(entry.context_sentences[:1])

        # Custom terms
        corpus_lines.extend(profile.custom_terms)

        # Augmentation
        if augment:
            augmented = self.augmenter.generate_agent_specific_corpus(
                self.corpus, agent_id
            )
            corpus_lines.extend(augmented)

        # Deduplicate while preserving order
        seen = set()
        deduped = []
        for line in corpus_lines:
            line = line.strip()
            if line and line not in seen:
                seen.add(line)
                deduped.append(line)

        logger.info(f"Generated corpus for {agent_id}",
                     lines=len(deduped),
                     primary_domains=len(profile.primary_domains),
                     secondary_domains=len(profile.secondary_domains))

        return deduped

    def train_agent_tokenizer(self, agent_id: str,
                               augment: bool = True) -> dict[str, Any]:
        """Train a tokenizer for a specific agent."""
        profile = self.get_profile(agent_id)
        corpus = self.generate_agent_corpus(agent_id, augment=augment)

        trainer = TokenizerTrainer(
            tokenizer_type=profile.tokenizer_type,
            vocab_size=profile.vocab_size,
        )
        stats = trainer.train_from_corpus(corpus)
        self._trained_tokenizers[agent_id] = trainer

        stats["agent_id"] = agent_id
        stats["agent_name"] = profile.agent_name
        stats["corpus_lines"] = len(corpus)

        return stats

    def train_all_agents(self, augment: bool = True) -> dict[str, dict]:
        """Train tokenizers for all agents."""
        results = {}
        for agent_id in self.profiles:
            logger.info(f"Training tokenizer for {agent_id}...")
            results[agent_id] = self.train_agent_tokenizer(agent_id, augment=augment)
        return results

    def save_agent_tokenizer(self, agent_id: str, output_dir: str) -> str:
        """Save a trained agent tokenizer."""
        if agent_id not in self._trained_tokenizers:
            raise ValueError(f"Tokenizer for {agent_id} not trained yet")

        trainer = self._trained_tokenizers[agent_id]
        return trainer.save(output_dir, name=f"soc_{agent_id}_tokenizer")

    def save_all_tokenizers(self, output_dir: str) -> dict[str, str]:
        """Save all trained tokenizers."""
        paths = {}
        for agent_id in self._trained_tokenizers:
            paths[agent_id] = self.save_agent_tokenizer(agent_id, output_dir)
        return paths

    def export_agent_corpus(self, agent_id: str, output_path: str) -> int:
        """Export agent corpus to file."""
        corpus = self.generate_agent_corpus(agent_id)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            for line in corpus:
                f.write(line + "\n")

        return len(corpus)

    def get_agent_statistics(self, agent_id: str) -> dict[str, Any]:
        """Get vocabulary statistics for an agent."""
        profile = self.get_profile(agent_id)
        corpus = self.generate_agent_corpus(agent_id, augment=False)

        unique_terms = set()
        for entry in self.corpus.get_entries_by_agent(agent_id):
            unique_terms.add(entry.term)
            unique_terms.update(entry.aliases)

        return {
            "agent_id": agent_id,
            "agent_name": profile.agent_name,
            "corpus_lines": len(corpus),
            "unique_terms": len(unique_terms),
            "primary_domains": [d.value for d in profile.primary_domains],
            "secondary_domains": [d.value for d in profile.secondary_domains],
            "vocab_size": profile.vocab_size,
            "tokenizer_type": profile.tokenizer_type.value,
        }
