"""
Corpus Augmentation Engine.

Expands training data through synonym replacement, abbreviation expansion,
case variation, contextual paraphrasing, and domain-specific templates.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Optional

from .cybersecurity_corpus import CyberSecurityCorpus, VocabEntry


@dataclass
class AugmentationConfig:
    synonym_replacement_prob: float = 0.15
    abbreviation_expansion_prob: float = 0.3
    case_variation_prob: float = 0.1
    template_generation: bool = True
    max_augmentations_per_entry: int = 5
    seed: Optional[int] = None


class CorpusAugmenter:
    """Augments cybersecurity corpus with additional training samples."""

    # Common security synonyms
    SYNONYM_MAP = {
        "attack": ["assault", "intrusion", "compromise", "breach", "exploitation"],
        "detect": ["identify", "discover", "uncover", "find", "spot"],
        "malicious": ["harmful", "threatening", "adversarial", "hostile", "nefarious"],
        "suspicious": ["anomalous", "unusual", "questionable", "irregular", "atypical"],
        "vulnerability": ["weakness", "flaw", "exposure", "deficiency", "gap"],
        "threat": ["risk", "danger", "hazard", "menace", "peril"],
        "investigate": ["analyze", "examine", "probe", "inspect", "scrutinize"],
        "alert": ["notification", "warning", "alarm", "indicator", "signal"],
        "incident": ["event", "occurrence", "breach", "security event"],
        "adversary": ["attacker", "threat actor", "intruder", "hacker", "operator"],
        "mitigate": ["reduce", "minimize", "alleviate", "remediate", "address"],
        "monitor": ["observe", "track", "watch", "surveil", "oversee"],
        "compromise": ["breach", "infiltrate", "penetrate", "violate", "exploit"],
        "credential": ["password", "authentication token", "secret", "key"],
        "exfiltrate": ["steal", "extract", "siphon", "transfer out", "smuggle"],
        "payload": ["malware", "exploit code", "malicious code", "shellcode"],
        "persistence": ["foothold", "backdoor", "implant", "beachhead"],
        "lateral movement": ["pivoting", "internal movement", "east-west movement"],
        "command and control": ["C2", "C&C", "callback", "beacon"],
        "reconnaissance": ["recon", "enumeration", "scanning", "discovery"],
        "phishing": ["social engineering", "spear phishing", "credential harvesting"],
        "ransomware": ["crypto-malware", "extortion malware", "encryption attack"],
        "endpoint": ["host", "workstation", "device", "machine", "node"],
        "network": ["infrastructure", "environment", "perimeter", "topology"],
        "firewall": ["perimeter defense", "access control device", "security gateway"],
        "encryption": ["ciphering", "cryptographic protection", "encoding"],
        "authentication": ["identity verification", "credential validation", "authn"],
        "authorization": ["access control", "permission management", "authz"],
        "compliance": ["regulatory adherence", "policy conformance", "audit readiness"],
        "remediation": ["fix", "patch", "resolution", "corrective action"],
    }

    # SOC-specific sentence templates
    SOC_TEMPLATES = [
        "The {agent} agent detected {term} activity on {target}.",
        "Alert generated: {term} — severity {severity}, assigned to {agent} for {action}.",
        "Investigation of {term} revealed {finding} across {scope} systems.",
        "The {agent} classified the {term} alert as {classification}.",
        "{agent} agent initiated {action} procedure for {term} incident.",
        "Correlation engine linked {term} to {framework} technique {technique_id}.",
        "SOC analyst queried the chatbot: 'What is {term}?' — receiving contextual explanation.",
        "Automated playbook for {term} executed {action} within {time} of detection.",
        "Bead Memory system correlated {term} with previous {related} activity from {timeframe}.",
        "OCSF-normalized {term} event ingested from {source} into the security data lake.",
        "The {agent} agent updated the {term} knowledge base with latest threat intelligence.",
        "Real-time dashboard showing {term} metrics: {metric_value} across monitored environment.",
        "{term} detection rule tuned to reduce false positive rate by {percentage}.",
        "Threat hunt hypothesis: adversary may leverage {term} for {objective}.",
        "Forensic analysis of {target} confirmed {term} indicators matching known {threat_actor} TTPs.",
    ]

    AGENTS = ["Detection", "Triage", "Threat Intel", "Investigation", "Response",
              "Hunting", "Forensics", "Compliance", "Orchestrator"]
    SEVERITIES = ["Critical", "High", "Medium", "Low", "Informational"]
    CLASSIFICATIONS = ["True Positive", "False Positive", "Benign", "Suspicious", "Confirmed Malicious"]
    ACTIONS = ["containment", "eradication", "isolation", "investigation", "escalation",
               "enrichment", "notification", "remediation", "blocking", "quarantine"]
    TARGETS = ["production server SRV-0142", "workstation WS-3891", "domain controller DC-01",
               "web application portal", "cloud instance i-0a2b3c4d", "container pod-frontend-7b",
               "VPN gateway", "database server DB-PROD-01", "email gateway", "CI/CD pipeline"]
    SOURCES = ["Splunk SIEM", "CrowdStrike EDR", "Palo Alto NGFW", "Microsoft Sentinel",
               "AWS CloudTrail", "Azure AD", "Okta IdP", "Carbon Black", "Zscaler SWG"]
    TIMEFRAMES = ["24 hours ago", "last week", "Q3 campaign", "the previous incident",
                  "historical baseline period", "last month's threat hunt"]

    def __init__(self, config: Optional[AugmentationConfig] = None):
        self.config = config or AugmentationConfig()
        if self.config.seed is not None:
            random.seed(self.config.seed)

    def augment_corpus(self, corpus: CyberSecurityCorpus) -> list[str]:
        """Generate augmented training sentences from the corpus."""
        augmented = []

        for entry in corpus.entries:
            # Original context sentences
            augmented.extend(entry.context_sentences)

            # Synonym replacements
            if random.random() < self.config.synonym_replacement_prob:
                for sent in entry.context_sentences:
                    replaced = self._apply_synonyms(sent)
                    if replaced != sent:
                        augmented.append(replaced)

            # Abbreviation expansion/contraction
            if entry.abbreviation and random.random() < self.config.abbreviation_expansion_prob:
                augmented.append(f"{entry.term} ({entry.abbreviation}): {entry.definition}")
                augmented.append(f"{entry.abbreviation} — {entry.definition}")

            # Case variations
            if random.random() < self.config.case_variation_prob:
                for sent in entry.context_sentences[:1]:
                    augmented.append(sent.lower())
                    augmented.append(sent.upper())

            # Template-based generation
            if self.config.template_generation:
                templates = self._generate_from_templates(entry)
                augmented.extend(templates[:self.config.max_augmentations_per_entry])

        return list(set(augmented))  # Deduplicate

    def _apply_synonyms(self, sentence: str) -> str:
        """Replace words with cybersecurity synonyms."""
        words = sentence.split()
        result = []
        for word in words:
            clean = word.lower().strip(".,;:!?()[]")
            if clean in self.SYNONYM_MAP and random.random() < 0.3:
                replacement = random.choice(self.SYNONYM_MAP[clean])
                # Preserve original casing if capitalized
                if word[0].isupper():
                    replacement = replacement.capitalize()
                result.append(replacement)
            else:
                result.append(word)
        return " ".join(result)

    def _generate_from_templates(self, entry: VocabEntry) -> list[str]:
        """Generate sentences using SOC-specific templates."""
        generated = []
        templates = random.sample(self.SOC_TEMPLATES, min(3, len(self.SOC_TEMPLATES)))

        for template in templates:
            try:
                sentence = template.format(
                    term=entry.term,
                    agent=random.choice(self.AGENTS),
                    severity=random.choice(self.SEVERITIES),
                    classification=random.choice(self.CLASSIFICATIONS),
                    action=random.choice(self.ACTIONS),
                    target=random.choice(self.TARGETS),
                    source=random.choice(self.SOURCES),
                    timeframe=random.choice(self.TIMEFRAMES),
                    finding="multiple compromise indicators",
                    scope=random.randint(3, 50),
                    framework="MITRE ATT&CK",
                    technique_id=f"T{random.randint(1000, 1700)}",
                    related=random.choice(["phishing", "lateral movement", "C2", "exfiltration"]),
                    time=f"{random.randint(1, 30)} minutes",
                    metric_value=f"{random.randint(50, 500)} events/hour",
                    percentage=f"{random.randint(15, 60)}%",
                    objective=random.choice(["persistence", "credential theft", "data exfiltration"]),
                    threat_actor=random.choice(["APT-29", "Lazarus Group", "FIN7", "Volt Typhoon"]),
                )
                generated.append(sentence)
            except (KeyError, IndexError):
                continue

        return generated

    def generate_agent_specific_corpus(self, corpus: CyberSecurityCorpus,
                                        agent_name: str) -> list[str]:
        """Generate augmented corpus optimized for a specific agent."""
        base = corpus.get_training_corpus(agent_name=agent_name)
        entries = corpus.get_entries_by_agent(agent_name)

        augmented = list(base)

        for entry in entries:
            # Weighted repetition based on relevance
            repeat_count = int(entry.weight)
            for _ in range(repeat_count):
                augmented.extend(entry.context_sentences)

            # Template generation
            templates = self._generate_from_templates(entry)
            augmented.extend(templates)

        return list(set(augmented))
