"""
SOC Chatbot Vocabulary Manager
Handles chatbot-specific vocabulary training, conversation intent detection,
entity extraction, and response template management for SOC operations.
"""

import re
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import structlog

from src.corpus.cybersecurity_corpus import CybersecurityCorpus, VocabEntry
from src.corpus.augmentation import CorpusAugmenter
from src.tokenizers.trainer import TokenizerTrainer
from src.tokenizers.security_tokenizer import SecurityPreTokenizer

logger = structlog.get_logger(__name__)


class IntentCategory(str, Enum):
    """SOC chatbot intent categories."""
    ALERT_QUERY = "alert_query"
    INCIDENT_STATUS = "incident_status"
    THREAT_INTEL = "threat_intel"
    INVESTIGATION = "investigation"
    RESPONSE_ACTION = "response_action"
    COMPLIANCE_CHECK = "compliance_check"
    METRIC_REQUEST = "metric_request"
    ESCALATION = "escalation"
    HUNTING_QUERY = "hunting_query"
    PLAYBOOK_EXECUTE = "playbook_execute"
    IOC_LOOKUP = "ioc_lookup"
    VULNERABILITY_CHECK = "vulnerability_check"
    USER_ACTIVITY = "user_activity"
    GENERAL_HELP = "general_help"
    REPORT_GENERATE = "report_generate"


@dataclass
class ConversationTemplate:
    """Template for chatbot conversation patterns."""
    intent: IntentCategory
    patterns: list[str]
    response_templates: list[str]
    required_entities: list[str] = field(default_factory=list)
    optional_entities: list[str] = field(default_factory=list)
    follow_up_intents: list[IntentCategory] = field(default_factory=list)
    priority: int = 5


@dataclass
class ChatbotEntity:
    """Entity extracted from user input."""
    entity_type: str
    value: str
    original_text: str
    confidence: float = 1.0
    start: int = 0
    end: int = 0


class ChatbotVocabManager:
    """
    Manages chatbot-specific vocabulary, intent patterns, entity extraction,
    and conversation templates for SOC operations chatbot.
    """

    def __init__(self):
        self.corpus = CybersecurityCorpus()
        self.augmenter = CorpusAugmenter()
        self.security_tokenizer = SecurityPreTokenizer()
        self.templates = self._build_conversation_templates()
        self.intent_keywords = self._build_intent_keywords()
        self.entity_patterns = self._build_entity_patterns()
        self.response_vocabulary = self._build_response_vocabulary()
        logger.info("ChatbotVocabManager initialized",
                     templates=len(self.templates),
                     intents=len(self.intent_keywords))

    def _build_conversation_templates(self) -> list[ConversationTemplate]:
        """Build comprehensive SOC conversation templates."""
        return [
            ConversationTemplate(
                intent=IntentCategory.ALERT_QUERY,
                patterns=[
                    "show me alerts from the last {timeframe}",
                    "what alerts are currently open",
                    "list all critical alerts",
                    "show {severity} severity alerts",
                    "how many alerts came in today",
                    "filter alerts by {source}",
                    "show me the latest {alert_type} alerts",
                    "what is the current alert volume",
                    "display alerts for {target_system}",
                    "are there any new alerts since {timestamp}",
                    "show alerts matching {ioc_type} {ioc_value}",
                    "what alerts triggered from {detection_rule}",
                    "summarize todays alert activity",
                    "which alerts need immediate attention",
                    "show me deduplicated alerts",
                ],
                response_templates=[
                    "Found {count} alerts matching your criteria. Here are the results:",
                    "There are currently {count} open alerts. {critical_count} are critical severity.",
                    "Alert summary for the last {timeframe}: {summary}",
                    "No alerts found matching the specified criteria.",
                    "Displaying {count} {severity} alerts sorted by timestamp:",
                ],
                required_entities=[],
                optional_entities=["timeframe", "severity", "source", "alert_type"],
                follow_up_intents=[IntentCategory.INVESTIGATION, IntentCategory.ESCALATION],
                priority=8,
            ),
            ConversationTemplate(
                intent=IntentCategory.INCIDENT_STATUS,
                patterns=[
                    "what is the status of incident {incident_id}",
                    "show me open incidents",
                    "how many incidents are in progress",
                    "give me an incident summary",
                    "what incidents were closed today",
                    "show incident timeline for {incident_id}",
                    "who is assigned to incident {incident_id}",
                    "what is the current MTTD and MTTR",
                    "list incidents by priority",
                    "show me incidents related to {threat_actor}",
                    "what is the incident trend this week",
                    "display the incident dashboard",
                    "are there any SLA breaches",
                ],
                response_templates=[
                    "Incident {incident_id} is currently {status}. Assigned to: {assignee}.",
                    "There are {count} open incidents: {critical} critical, {high} high, {medium} medium.",
                    "Current MTTD: {mttd} | MTTR: {mttr} | Open Incidents: {open_count}",
                    "Incident summary for {timeframe}: {summary}",
                ],
                required_entities=[],
                optional_entities=["incident_id", "timeframe", "status"],
                follow_up_intents=[IntentCategory.RESPONSE_ACTION, IntentCategory.ESCALATION],
                priority=9,
            ),
            ConversationTemplate(
                intent=IntentCategory.THREAT_INTEL,
                patterns=[
                    "look up threat intelligence for {ioc_value}",
                    "what do we know about {threat_actor}",
                    "check this IOC: {ioc_value}",
                    "is {ip_address} a known malicious IP",
                    "search threat feeds for {indicator}",
                    "what are the latest threat advisories",
                    "show MITRE mapping for {technique_id}",
                    "what TTPs are associated with {threat_actor}",
                    "check reputation for {domain}",
                    "are there any new CVEs for {product}",
                    "show me the threat landscape report",
                    "what campaigns are currently active",
                    "enrich this indicator: {ioc_value}",
                ],
                response_templates=[
                    "Threat intelligence for {ioc_value}: Risk Score: {score}/100. {details}",
                    "{threat_actor} is associated with {ttp_count} TTPs. Primary targets: {targets}.",
                    "IOC enrichment complete. Found in {feed_count} threat feeds. Classification: {classification}.",
                    "MITRE ATT&CK mapping: {technique_id} - {technique_name} ({tactic}).",
                ],
                required_entities=["ioc_value"],
                optional_entities=["threat_actor", "technique_id"],
                follow_up_intents=[IntentCategory.HUNTING_QUERY, IntentCategory.INVESTIGATION],
                priority=7,
            ),
            ConversationTemplate(
                intent=IntentCategory.INVESTIGATION,
                patterns=[
                    "investigate alert {alert_id}",
                    "start investigation for {ioc_value}",
                    "trace the attack chain for incident {incident_id}",
                    "show me the kill chain analysis",
                    "correlate events for {target_host}",
                    "what happened on {hostname} between {start_time} and {end_time}",
                    "show me process tree for {process_name} on {hostname}",
                    "trace lateral movement from {source_host}",
                    "show network connections for {ip_address}",
                    "analyze user activity for {username}",
                    "run forensic timeline for {hostname}",
                    "check for persistence mechanisms on {hostname}",
                ],
                response_templates=[
                    "Investigation initiated for alert {alert_id}. Correlation analysis in progress.",
                    "Attack chain analysis: {chain_summary}. {artifact_count} artifacts identified.",
                    "Timeline reconstructed with {event_count} events across {source_count} sources.",
                    "Lateral movement detected: {path}. {hop_count} hops identified.",
                ],
                required_entities=[],
                optional_entities=["alert_id", "incident_id", "hostname", "ioc_value"],
                follow_up_intents=[IntentCategory.RESPONSE_ACTION, IntentCategory.THREAT_INTEL],
                priority=8,
            ),
            ConversationTemplate(
                intent=IntentCategory.RESPONSE_ACTION,
                patterns=[
                    "isolate host {hostname}",
                    "block IP {ip_address} on the firewall",
                    "disable user account {username}",
                    "run containment playbook for {incident_id}",
                    "quarantine file {file_hash}",
                    "reset credentials for {username}",
                    "add {ioc_value} to blocklist",
                    "execute response playbook {playbook_name}",
                    "roll back changes on {hostname}",
                    "initiate eradication for incident {incident_id}",
                    "create firewall rule to block {network_range}",
                    "revoke session tokens for {username}",
                ],
                response_templates=[
                    "Host {hostname} has been isolated. Containment status: {status}.",
                    "IP {ip_address} blocked on {firewall_count} firewalls. Rule ID: {rule_id}.",
                    "User account {username} has been disabled. {session_count} active sessions terminated.",
                    "Playbook {playbook_name} execution started. ETA: {eta}.",
                    "Response action completed. Verification check: {verification_status}.",
                ],
                required_entities=[],
                optional_entities=["hostname", "ip_address", "username", "incident_id"],
                follow_up_intents=[IntentCategory.INCIDENT_STATUS],
                priority=10,
            ),
            ConversationTemplate(
                intent=IntentCategory.COMPLIANCE_CHECK,
                patterns=[
                    "check compliance status for {framework}",
                    "show me our current compliance score",
                    "what controls are failing",
                    "generate compliance report for {framework}",
                    "are we compliant with {regulation}",
                    "list all compliance gaps",
                    "show audit findings",
                    "what is our risk score",
                    "check {framework} control {control_id} status",
                    "show compliance trending over the last {timeframe}",
                ],
                response_templates=[
                    "{framework} compliance score: {score}%. {failing_count} controls need attention.",
                    "Compliance status: {passing}/{total} controls passing. Critical gaps: {gaps}.",
                    "Audit report generated for {framework}. {finding_count} findings documented.",
                    "Risk score: {score}/100. Top risks: {top_risks}.",
                ],
                required_entities=[],
                optional_entities=["framework", "control_id", "timeframe"],
                follow_up_intents=[IntentCategory.REPORT_GENERATE],
                priority=5,
            ),
            ConversationTemplate(
                intent=IntentCategory.METRIC_REQUEST,
                patterns=[
                    "show me SOC metrics",
                    "what is our false positive rate",
                    "display the SOC dashboard",
                    "show MTTD and MTTR trends",
                    "how many alerts did we process today",
                    "show analyst performance metrics",
                    "what is the alert-to-incident ratio",
                    "show me detection coverage gaps",
                    "display SLA compliance metrics",
                    "compare this weeks metrics to last week",
                ],
                response_templates=[
                    "SOC Metrics: MTTD: {mttd} | MTTR: {mttr} | FP Rate: {fp_rate}% | Alerts: {alert_count}",
                    "Dashboard updated. Key highlights: {highlights}",
                    "Performance comparison: {comparison_summary}",
                ],
                required_entities=[],
                optional_entities=["timeframe", "metric_type"],
                follow_up_intents=[IntentCategory.REPORT_GENERATE],
                priority=4,
            ),
            ConversationTemplate(
                intent=IntentCategory.ESCALATION,
                patterns=[
                    "escalate incident {incident_id} to tier {tier}",
                    "this needs immediate attention",
                    "escalate to the incident commander",
                    "notify the CISO about {incident_id}",
                    "trigger major incident process",
                    "page the on-call team",
                    "escalate alert {alert_id} to tier 2",
                    "this is a confirmed breach, escalate immediately",
                    "request executive briefing for incident {incident_id}",
                ],
                response_templates=[
                    "Incident {incident_id} escalated to Tier {tier}. Notification sent to {notified_team}.",
                    "Major incident process triggered. Incident Commander: {commander}. Bridge: {bridge_link}.",
                    "CISO notification sent regarding incident {incident_id}. Briefing scheduled: {time}.",
                    "On-call team paged. Response ETA: {eta}.",
                ],
                required_entities=[],
                optional_entities=["incident_id", "alert_id", "tier"],
                follow_up_intents=[IntentCategory.INCIDENT_STATUS],
                priority=10,
            ),
            ConversationTemplate(
                intent=IntentCategory.HUNTING_QUERY,
                patterns=[
                    "run hunt for {technique_name}",
                    "search for {ioc_type} across all logs",
                    "check for signs of {threat_actor} in our environment",
                    "hunt for lateral movement activity",
                    "look for anomalous DNS queries",
                    "search for persistence mechanisms",
                    "run hunt hypothesis: {hypothesis}",
                    "check for living off the land activity",
                    "search for data exfiltration indicators",
                    "hunt for credential dumping activity",
                    "check for scheduled task creation anomalies",
                    "search for PowerShell execution anomalies",
                ],
                response_templates=[
                    "Hunt initiated: {hunt_name}. Searching {source_count} data sources.",
                    "Hunt results: {finding_count} suspicious findings across {host_count} hosts.",
                    "No indicators of {technique_name} detected in the environment.",
                    "Hypothesis validated. {evidence_count} evidence items found. Recommend investigation.",
                ],
                required_entities=[],
                optional_entities=["technique_name", "ioc_type", "threat_actor"],
                follow_up_intents=[IntentCategory.INVESTIGATION, IntentCategory.RESPONSE_ACTION],
                priority=6,
            ),
            ConversationTemplate(
                intent=IntentCategory.PLAYBOOK_EXECUTE,
                patterns=[
                    "run playbook {playbook_name}",
                    "execute the phishing response playbook",
                    "start the ransomware containment procedure",
                    "trigger automated response for {alert_type}",
                    "show me available playbooks",
                    "what playbooks match this alert type",
                    "run the malware analysis workflow",
                    "execute the insider threat investigation playbook",
                    "start the data breach notification procedure",
                ],
                response_templates=[
                    "Playbook {playbook_name} started. {step_count} steps to execute. ETA: {eta}.",
                    "Available playbooks: {playbook_list}",
                    "Playbook execution complete. {success_count}/{total_count} steps succeeded.",
                    "Automated response triggered for {alert_type}. Actions: {actions}.",
                ],
                required_entities=[],
                optional_entities=["playbook_name", "alert_type"],
                follow_up_intents=[IntentCategory.INCIDENT_STATUS],
                priority=7,
            ),
            ConversationTemplate(
                intent=IntentCategory.IOC_LOOKUP,
                patterns=[
                    "check IOC {ioc_value}",
                    "is {ip_address} malicious",
                    "lookup hash {file_hash}",
                    "check domain reputation for {domain}",
                    "search for IOC {ioc_value} in our logs",
                    "has {ioc_value} been seen in our environment",
                    "bulk IOC check for the following indicators",
                    "enrich {ioc_value} with threat intel",
                    "check if {url} is a known phishing site",
                ],
                response_templates=[
                    "IOC {ioc_value}: Type: {ioc_type} | Reputation: {reputation} | Seen in {source_count} feeds.",
                    "Hash {file_hash}: {verdict}. Detection ratio: {detection_ratio}.",
                    "Domain {domain}: Risk Level: {risk_level}. Category: {category}.",
                    "IOC found in local logs: {hit_count} matches across {timeframe}.",
                ],
                required_entities=["ioc_value"],
                optional_entities=["ioc_type"],
                follow_up_intents=[IntentCategory.THREAT_INTEL, IntentCategory.INVESTIGATION],
                priority=7,
            ),
            ConversationTemplate(
                intent=IntentCategory.VULNERABILITY_CHECK,
                patterns=[
                    "check for vulnerabilities on {hostname}",
                    "show me critical CVEs for {product}",
                    "what is our current vulnerability exposure",
                    "check if we are affected by {cve_id}",
                    "show vulnerability scan results",
                    "list unpatched systems",
                    "what is the CVSS score for {cve_id}",
                    "show me the patch compliance status",
                    "are there any zero-day vulnerabilities affecting us",
                ],
                response_templates=[
                    "{hostname}: {vuln_count} vulnerabilities. {critical} critical, {high} high.",
                    "{cve_id}: CVSS {cvss_score}. {affected_count} systems affected. Patch available: {patch_available}.",
                    "Vulnerability exposure: {total_vulns} total. Mean time to remediate: {mttr_days} days.",
                    "Patch compliance: {compliance_rate}%. {unpatched_count} systems pending updates.",
                ],
                required_entities=[],
                optional_entities=["hostname", "cve_id", "product"],
                follow_up_intents=[IntentCategory.RESPONSE_ACTION],
                priority=6,
            ),
            ConversationTemplate(
                intent=IntentCategory.USER_ACTIVITY,
                patterns=[
                    "show activity for user {username}",
                    "check login history for {username}",
                    "is {username} behaving anomalously",
                    "show privilege escalation events for {username}",
                    "check if {username} accessed sensitive resources",
                    "show user risk score for {username}",
                    "list all admin activity today",
                    "check for impossible travel for {username}",
                    "show failed login attempts for {username}",
                ],
                response_templates=[
                    "User {username}: Risk Score: {risk_score}/100. Last login: {last_login}.",
                    "Activity summary for {username}: {event_count} events. Anomalies detected: {anomaly_count}.",
                    "{username} login history: {login_count} logins from {location_count} locations.",
                    "Impossible travel detected for {username}: {source_location} → {dest_location} in {time_diff}.",
                ],
                required_entities=["username"],
                optional_entities=["timeframe"],
                follow_up_intents=[IntentCategory.INVESTIGATION, IntentCategory.RESPONSE_ACTION],
                priority=7,
            ),
            ConversationTemplate(
                intent=IntentCategory.GENERAL_HELP,
                patterns=[
                    "help",
                    "what can you do",
                    "show me available commands",
                    "how do I investigate an alert",
                    "what information do you need",
                    "guide me through triage",
                    "explain the escalation process",
                    "what playbooks are available",
                    "how do I search for IOCs",
                    "teach me about MITRE ATT&CK",
                ],
                response_templates=[
                    "I can help with: alerts, incidents, threat intel, investigations, response actions, "
                    "compliance, metrics, hunting, and more. What would you like to do?",
                    "To investigate an alert, provide the alert ID and I will: correlate events, "
                    "check threat intel, analyze the kill chain, and recommend response actions.",
                    "Available capabilities: {capability_list}",
                ],
                required_entities=[],
                optional_entities=[],
                follow_up_intents=[],
                priority=1,
            ),
            ConversationTemplate(
                intent=IntentCategory.REPORT_GENERATE,
                patterns=[
                    "generate a daily SOC report",
                    "create an executive summary",
                    "build incident report for {incident_id}",
                    "generate weekly threat summary",
                    "create compliance audit report",
                    "produce metrics dashboard export",
                    "generate forensic report for {incident_id}",
                    "create shift handover report",
                    "build monthly security posture report",
                ],
                response_templates=[
                    "Report generation initiated: {report_type}. Estimated completion: {eta}.",
                    "Report ready: {report_name}. Covering period: {period}. Format: {format}.",
                    "{report_type} report generated with {section_count} sections and {page_count} pages.",
                ],
                required_entities=[],
                optional_entities=["incident_id", "report_type", "timeframe"],
                follow_up_intents=[],
                priority=4,
            ),
        ]

    def _build_intent_keywords(self) -> dict[IntentCategory, list[str]]:
        """Build keyword mappings for intent classification."""
        return {
            IntentCategory.ALERT_QUERY: [
                "alert", "alerts", "alarm", "notification", "detection",
                "triggered", "fired", "generated", "warning", "critical alert",
                "high severity", "alert volume", "show alerts", "list alerts",
            ],
            IntentCategory.INCIDENT_STATUS: [
                "incident", "incidents", "case", "ticket", "status",
                "open incident", "closed incident", "assigned", "MTTD", "MTTR",
                "SLA", "incident summary", "timeline", "in progress",
            ],
            IntentCategory.THREAT_INTEL: [
                "threat intelligence", "threat intel", "TI", "indicator",
                "IOC", "reputation", "threat feed", "adversary", "campaign",
                "MITRE", "ATT&CK", "TTP", "CVE", "advisory", "enrich",
            ],
            IntentCategory.INVESTIGATION: [
                "investigate", "investigation", "analyze", "trace",
                "correlate", "kill chain", "attack chain", "forensic",
                "process tree", "network connections", "lateral movement",
                "dig into", "look into", "drill down",
            ],
            IntentCategory.RESPONSE_ACTION: [
                "isolate", "block", "disable", "quarantine", "contain",
                "eradicate", "remediate", "patch", "reset", "revoke",
                "blocklist", "firewall rule", "containment", "respond",
            ],
            IntentCategory.COMPLIANCE_CHECK: [
                "compliance", "compliant", "audit", "framework", "control",
                "NIST", "ISO", "SOC 2", "PCI", "HIPAA", "GDPR", "CIS",
                "regulation", "standard", "gap", "risk score",
            ],
            IntentCategory.METRIC_REQUEST: [
                "metric", "metrics", "dashboard", "KPI", "performance",
                "false positive", "rate", "trend", "statistics", "analytics",
                "report", "SLA compliance", "coverage",
            ],
            IntentCategory.ESCALATION: [
                "escalate", "escalation", "notify", "page", "urgent",
                "immediate", "critical", "breach", "major incident",
                "CISO", "commander", "tier 2", "tier 3",
            ],
            IntentCategory.HUNTING_QUERY: [
                "hunt", "hunting", "search for", "look for", "check for",
                "hypothesis", "anomalous", "suspicious", "proactive",
                "living off the land", "persistence", "exfiltration",
            ],
            IntentCategory.PLAYBOOK_EXECUTE: [
                "playbook", "runbook", "workflow", "automated response",
                "procedure", "execute", "run playbook", "trigger",
                "phishing response", "ransomware containment",
            ],
            IntentCategory.IOC_LOOKUP: [
                "IOC", "indicator", "hash", "MD5", "SHA", "lookup",
                "reputation", "malicious", "check", "bulk IOC",
                "IP check", "domain check", "URL check",
            ],
            IntentCategory.VULNERABILITY_CHECK: [
                "vulnerability", "CVE", "CVSS", "patch", "unpatched",
                "scan", "vulnerability scan", "exposure", "zero-day",
                "exploit", "remediation",
            ],
            IntentCategory.USER_ACTIVITY: [
                "user activity", "login", "authentication", "privilege",
                "admin activity", "impossible travel", "anomalous user",
                "risk score", "access", "session", "credential",
            ],
            IntentCategory.GENERAL_HELP: [
                "help", "assist", "how to", "what can you", "guide",
                "explain", "tutorial", "getting started", "commands",
            ],
            IntentCategory.REPORT_GENERATE: [
                "report", "generate report", "create report", "summary",
                "executive summary", "daily report", "weekly report",
                "export", "handover", "shift report",
            ],
        }

    def _build_entity_patterns(self) -> dict[str, re.Pattern]:
        """Build regex patterns for entity extraction."""
        return {
            "ip_address": re.compile(
                r'\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}'
                r'(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b'
            ),
            "ipv6_address": re.compile(
                r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b'
            ),
            "domain": re.compile(
                r'\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)'
                r'+[a-zA-Z]{2,}\b'
            ),
            "md5_hash": re.compile(r'\b[a-fA-F0-9]{32}\b'),
            "sha1_hash": re.compile(r'\b[a-fA-F0-9]{40}\b'),
            "sha256_hash": re.compile(r'\b[a-fA-F0-9]{64}\b'),
            "cve_id": re.compile(r'\bCVE-\d{4}-\d{4,}\b'),
            "mitre_technique": re.compile(r'\bT\d{4}(?:\.\d{3})?\b'),
            "mitre_tactic": re.compile(r'\bTA\d{4}\b'),
            "incident_id": re.compile(r'\b(?:INC|INCIDENT|IR)-?\d{4,}\b', re.IGNORECASE),
            "alert_id": re.compile(r'\b(?:ALT|ALERT|AL)-?\d{4,}\b', re.IGNORECASE),
            "username": re.compile(r'\b(?:user|account|uid)[:\s]+([\w.@-]+)\b', re.IGNORECASE),
            "hostname": re.compile(
                r'\b(?:host|server|machine|system|endpoint)[:\s]+([\w.-]+)\b',
                re.IGNORECASE
            ),
            "severity": re.compile(
                r'\b(critical|high|medium|low|informational)\b',
                re.IGNORECASE
            ),
            "timeframe": re.compile(
                r'\b(?:last|past)\s+(\d+)\s+(minutes?|hours?|days?|weeks?|months?)\b',
                re.IGNORECASE
            ),
            "event_id": re.compile(r'\bEvent\s*ID\s*[:=]?\s*(\d{1,5})\b', re.IGNORECASE),
            "port": re.compile(r'\bport\s*[:=]?\s*(\d{1,5})\b', re.IGNORECASE),
            "file_hash": re.compile(r'\b[a-fA-F0-9]{32,64}\b'),
            "url": re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+'),
            "email": re.compile(r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b'),
        }

    def _build_response_vocabulary(self) -> dict[str, list[str]]:
        """Build vocabulary used in chatbot responses."""
        return {
            "status_terms": [
                "open", "closed", "in progress", "pending", "resolved",
                "escalated", "contained", "eradicated", "recovered",
                "investigating", "triaging", "monitoring", "verified",
            ],
            "severity_terms": [
                "critical", "high", "medium", "low", "informational",
                "urgent", "emergency", "elevated", "normal",
            ],
            "action_verbs": [
                "isolate", "block", "quarantine", "disable", "enable",
                "patch", "remediate", "contain", "eradicate", "recover",
                "investigate", "analyze", "correlate", "enrich", "escalate",
                "notify", "page", "deploy", "execute", "terminate",
            ],
            "connector_phrases": [
                "based on the analysis", "according to threat intelligence",
                "the investigation shows", "correlation results indicate",
                "based on the timeline", "further analysis reveals",
                "initial triage suggests", "the evidence indicates",
                "cross-referencing with", "in accordance with",
            ],
            "temporal_terms": [
                "today", "yesterday", "this week", "last 24 hours",
                "last 7 days", "last 30 days", "this month", "this quarter",
                "real-time", "current", "recent", "historical",
            ],
            "quantifier_terms": [
                "total", "average", "maximum", "minimum", "count",
                "percentage", "ratio", "trend", "baseline", "deviation",
                "threshold", "peak", "volume", "rate", "score",
            ],
        }

    def classify_intent(self, user_input: str) -> list[tuple[IntentCategory, float]]:
        """
        Classify user input into one or more intents with confidence scores.
        Returns sorted list of (intent, confidence) tuples.
        """
        input_lower = user_input.lower()
        scores: dict[IntentCategory, float] = {}

        for intent, keywords in self.intent_keywords.items():
            score = 0.0
            for keyword in keywords:
                if keyword.lower() in input_lower:
                    word_count = len(keyword.split())
                    score += word_count * 0.15
            if score > 0:
                scores[intent] = min(score, 1.0)

        if not scores:
            scores[IntentCategory.GENERAL_HELP] = 0.3

        sorted_intents = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_intents

    def extract_entities(self, user_input: str) -> list[ChatbotEntity]:
        """Extract security-relevant entities from user input."""
        entities = []

        for entity_type, pattern in self.entity_patterns.items():
            for match in pattern.finditer(user_input):
                value = match.group(1) if match.lastindex else match.group(0)
                entities.append(ChatbotEntity(
                    entity_type=entity_type,
                    value=value,
                    original_text=match.group(0),
                    confidence=0.95,
                    start=match.start(),
                    end=match.end(),
                ))

        seen = set()
        unique_entities = []
        for entity in entities:
            key = (entity.entity_type, entity.value)
            if key not in seen:
                seen.add(key)
                unique_entities.append(entity)

        return unique_entities

    def get_training_corpus(self) -> list[str]:
        """
        Generate comprehensive training corpus for the chatbot,
        combining conversation patterns, response templates, and security vocabulary.
        """
        corpus_lines = []

        for template in self.templates:
            corpus_lines.extend(template.patterns)
            corpus_lines.extend(template.response_templates)

        for category_terms in self.response_vocabulary.values():
            for term in category_terms:
                corpus_lines.append(term)

        chatbot_entries = self.corpus.get_entries_by_domain("chatbot_conversational")
        for entry in chatbot_entries:
            corpus_lines.extend(entry.context_sentences)

        workflow_entries = self.corpus.get_entries_by_domain("guided_workflows")
        for entry in workflow_entries:
            corpus_lines.extend(entry.context_sentences)

        status_entries = self.corpus.get_entries_by_domain("status_reporting")
        for entry in status_entries:
            corpus_lines.extend(entry.context_sentences)

        augmented = self.augmenter.augment_corpus(
            corpus_lines,
            enable_synonym=True,
            enable_abbreviation=True,
            enable_case_variation=False,
        )

        return augmented

    def get_intent_training_data(self) -> list[dict]:
        """Generate labeled training data for intent classification."""
        training_data = []
        for template in self.templates:
            for pattern in template.patterns:
                training_data.append({
                    "text": pattern,
                    "intent": template.intent.value,
                    "priority": template.priority,
                    "required_entities": template.required_entities,
                })

                augmented = self.augmenter.augment_corpus(
                    [pattern],
                    enable_synonym=True,
                    enable_abbreviation=True,
                    enable_case_variation=True,
                )
                for aug_text in augmented:
                    if aug_text != pattern:
                        training_data.append({
                            "text": aug_text,
                            "intent": template.intent.value,
                            "priority": template.priority,
                            "required_entities": template.required_entities,
                        })

        return training_data

    def get_entity_vocabulary(self) -> dict[str, list[str]]:
        """Get vocabulary organized by entity type for training."""
        entity_vocab: dict[str, list[str]] = {}

        ip_examples = [
            "10.0.0.1", "192.168.1.100", "172.16.0.50", "8.8.8.8",
            "203.0.113.42", "198.51.100.23", "100.64.0.1",
        ]
        entity_vocab["ip_address"] = ip_examples

        hash_examples = [
            "d41d8cd98f00b204e9800998ecf8427e",
            "da39a3ee5e6b4b0d3255bfef95601890afd80709",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ]
        entity_vocab["file_hash"] = hash_examples

        cve_examples = [
            "CVE-2024-0001", "CVE-2023-44487", "CVE-2024-3400",
            "CVE-2021-44228", "CVE-2023-23397", "CVE-2024-21762",
        ]
        entity_vocab["cve_id"] = cve_examples

        mitre_examples = [
            "T1059", "T1059.001", "T1566", "T1566.001", "T1078",
            "T1053", "T1053.005", "T1021", "T1021.001", "T1190",
        ]
        entity_vocab["mitre_technique"] = mitre_examples

        severity_examples = ["critical", "high", "medium", "low", "informational"]
        entity_vocab["severity"] = severity_examples

        return entity_vocab

    def export_chatbot_config(self, output_path: Path) -> dict:
        """Export chatbot configuration for deployment."""
        config = {
            "version": "1.0.0",
            "intents": {},
            "entities": list(self.entity_patterns.keys()),
            "response_vocabulary": self.response_vocabulary,
            "total_templates": len(self.templates),
        }

        for template in self.templates:
            config["intents"][template.intent.value] = {
                "pattern_count": len(template.patterns),
                "response_template_count": len(template.response_templates),
                "required_entities": template.required_entities,
                "optional_entities": template.optional_entities,
                "follow_up_intents": [i.value for i in template.follow_up_intents],
                "priority": template.priority,
            }

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(config, f, indent=2)

        logger.info("Chatbot config exported", path=str(output_path))
        return config

    def get_statistics(self) -> dict:
        """Get chatbot vocabulary statistics."""
        total_patterns = sum(len(t.patterns) for t in self.templates)
        total_responses = sum(len(t.response_templates) for t in self.templates)
        total_vocab_terms = sum(len(v) for v in self.response_vocabulary.values())
        training_corpus = self.get_training_corpus()

        return {
            "total_intents": len(IntentCategory),
            "total_templates": len(self.templates),
            "total_patterns": total_patterns,
            "total_response_templates": total_responses,
            "entity_types": len(self.entity_patterns),
            "response_vocab_categories": len(self.response_vocabulary),
            "total_response_vocab_terms": total_vocab_terms,
            "training_corpus_size": len(training_corpus),
            "intent_keyword_coverage": {
                intent.value: len(keywords)
                for intent, keywords in self.intent_keywords.items()
            },
        }
