"""
Cybersecurity Domain Vocabulary Corpus.

Comprehensive vocabulary corpus covering all SOC agent domains, MITRE ATT&CK,
OCSF taxonomy, CVE/CWE terminology, network security, endpoint security,
cloud security, identity security, and conversational SOC chatbot language.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class VocabDomain(str, Enum):
    """All vocabulary domains covered by the engine."""

    # Core Security Domains
    NETWORK_SECURITY = "network_security"
    ENDPOINT_SECURITY = "endpoint_security"
    CLOUD_SECURITY = "cloud_security"
    IDENTITY_SECURITY = "identity_security"
    APPLICATION_SECURITY = "application_security"
    DATA_SECURITY = "data_security"

    # SOC Operations
    ALERT_MANAGEMENT = "alert_management"
    INCIDENT_RESPONSE = "incident_response"
    THREAT_INTELLIGENCE = "threat_intelligence"
    THREAT_HUNTING = "threat_hunting"
    DIGITAL_FORENSICS = "digital_forensics"
    VULNERABILITY_MANAGEMENT = "vulnerability_management"
    COMPLIANCE_GOVERNANCE = "compliance_governance"

    # Frameworks & Standards
    MITRE_ATTACK = "mitre_attack"
    OCSF = "ocsf"
    KILL_CHAIN = "kill_chain"
    NIST = "nist"
    CVE_CWE = "cve_cwe"

    # Technical
    MALWARE_ANALYSIS = "malware_analysis"
    LOG_ANALYSIS = "log_analysis"
    SIEM_SOAR = "siem_soar"
    NETWORK_PROTOCOLS = "network_protocols"
    CRYPTOGRAPHY = "cryptography"

    # Conversational / Chatbot
    CONVERSATIONAL = "conversational"
    GUIDED_WORKFLOW = "guided_workflow"
    STATUS_REPORTING = "status_reporting"


@dataclass
class VocabEntry:
    """A single vocabulary entry with metadata."""

    term: str
    domain: VocabDomain
    definition: str
    aliases: list[str] = field(default_factory=list)
    abbreviation: Optional[str] = None
    context_sentences: list[str] = field(default_factory=list)
    related_terms: list[str] = field(default_factory=list)
    agent_relevance: list[str] = field(default_factory=list)
    weight: float = 1.0

    @property
    def fingerprint(self) -> str:
        return hashlib.md5(f"{self.term}:{self.domain.value}".encode()).hexdigest()[:12]


class CyberSecurityCorpus:
    """
    Master cybersecurity corpus generator.
    Generates domain-specific vocabulary, context sentences, and training data
    for all SOC agents and the SOC chatbot.
    """

    def __init__(self):
        self.entries: list[VocabEntry] = []
        self._build_complete_corpus()

    def _build_complete_corpus(self):
        """Build the complete corpus across all domains."""
        self._build_mitre_attack_vocab()
        self._build_network_security_vocab()
        self._build_endpoint_security_vocab()
        self._build_cloud_security_vocab()
        self._build_identity_security_vocab()
        self._build_threat_intel_vocab()
        self._build_incident_response_vocab()
        self._build_threat_hunting_vocab()
        self._build_forensics_vocab()
        self._build_malware_analysis_vocab()
        self._build_vulnerability_mgmt_vocab()
        self._build_compliance_vocab()
        self._build_siem_soar_vocab()
        self._build_log_analysis_vocab()
        self._build_network_protocols_vocab()
        self._build_cryptography_vocab()
        self._build_ocsf_vocab()
        self._build_alert_management_vocab()
        self._build_data_security_vocab()
        self._build_application_security_vocab()
        self._build_chatbot_conversational_vocab()
        self._build_guided_workflow_vocab()
        self._build_status_reporting_vocab()

    # ──────────────────────────────────────────────────────────────────────
    # MITRE ATT&CK Framework
    # ──────────────────────────────────────────────────────────────────────
    def _build_mitre_attack_vocab(self):
        tactics = [
            ("Reconnaissance", "TA0043", "The adversary is trying to gather information they can use to plan future operations.",
             ["Active Scanning", "Gather Victim Host Information", "Gather Victim Identity Information",
              "Gather Victim Network Information", "Gather Victim Org Information", "Phishing for Information",
              "Search Closed Sources", "Search Open Technical Databases", "Search Open Websites/Domains",
              "Search Victim-Owned Websites"]),
            ("Resource Development", "TA0042", "The adversary is trying to establish resources they can use to support operations.",
             ["Acquire Access", "Acquire Infrastructure", "Compromise Accounts", "Compromise Infrastructure",
              "Develop Capabilities", "Establish Accounts", "Obtain Capabilities", "Stage Capabilities"]),
            ("Initial Access", "TA0001", "The adversary is trying to get into your network.",
             ["Drive-by Compromise", "Exploit Public-Facing Application", "External Remote Services",
              "Hardware Additions", "Phishing", "Replication Through Removable Media",
              "Supply Chain Compromise", "Trusted Relationship", "Valid Accounts"]),
            ("Execution", "TA0002", "The adversary is trying to run malicious code.",
             ["Cloud Administration Command", "Command and Scripting Interpreter", "Container Administration Command",
              "Deploy Container", "Exploitation for Client Execution", "Inter-Process Communication",
              "Native API", "Scheduled Task/Job", "Serverless Execution", "Shared Modules",
              "Software Deployment Tools", "System Services", "User Execution", "Windows Management Instrumentation"]),
            ("Persistence", "TA0003", "The adversary is trying to maintain their foothold.",
             ["Account Manipulation", "BITS Jobs", "Boot or Logon Autostart Execution",
              "Boot or Logon Initialization Scripts", "Browser Extensions", "Compromise Host Software Binary",
              "Create Account", "Create or Modify System Process", "Event Triggered Execution",
              "External Remote Services", "Hijack Execution Flow", "Implant Internal Image",
              "Modify Authentication Process", "Office Application Startup", "Pre-OS Boot",
              "Scheduled Task/Job", "Server Software Component", "Traffic Signaling", "Valid Accounts"]),
            ("Privilege Escalation", "TA0004", "The adversary is trying to gain higher-level permissions.",
             ["Abuse Elevation Control Mechanism", "Access Token Manipulation", "Boot or Logon Autostart Execution",
              "Create or Modify System Process", "Domain Policy Modification", "Escape to Host",
              "Event Triggered Execution", "Exploitation for Privilege Escalation", "Hijack Execution Flow",
              "Process Injection", "Scheduled Task/Job", "Valid Accounts"]),
            ("Defense Evasion", "TA0005", "The adversary is trying to avoid being detected.",
             ["Abuse Elevation Control Mechanism", "Access Token Manipulation", "BITS Jobs",
              "Build Image on Host", "Debugger Evasion", "Deobfuscate/Decode Files or Information",
              "Deploy Container", "Direct Volume Access", "Domain Policy Modification",
              "Execution Guardrails", "Exploitation for Defense Evasion", "File and Directory Permissions Modification",
              "Hide Artifacts", "Hijack Execution Flow", "Impair Defenses", "Indicator Removal",
              "Indirect Command Execution", "Masquerading", "Modify Authentication Process",
              "Modify Cloud Compute Infrastructure", "Modify Registry", "Modify System Image",
              "Network Boundary Bridging", "Obfuscated Files or Information", "Plist File Modification",
              "Pre-OS Boot", "Process Injection", "Reflective Code Loading", "Rogue Domain Controller",
              "Rootkit", "Subvert Trust Controls", "System Binary Proxy Execution",
              "System Script Proxy Execution", "Template Injection", "Traffic Signaling",
              "Trusted Developer Utilities Proxy Execution", "Unused/Unsupported Cloud Regions",
              "Use Alternate Authentication Material", "Valid Accounts", "Virtualization/Sandbox Evasion",
              "Weaken Encryption", "XSL Script Processing"]),
            ("Credential Access", "TA0006", "The adversary is trying to steal account names and passwords.",
             ["Adversary-in-the-Middle", "Brute Force", "Credentials from Password Stores",
              "Exploitation for Credential Access", "Forced Authentication", "Forge Web Credentials",
              "Input Capture", "Modify Authentication Process", "Multi-Factor Authentication Interception",
              "Multi-Factor Authentication Request Generation", "Network Sniffing", "OS Credential Dumping",
              "Steal Application Access Token", "Steal or Forge Authentication Certificates",
              "Steal or Forge Kerberos Tickets", "Steal Web Session Cookie", "Unsecured Credentials"]),
            ("Discovery", "TA0007", "The adversary is trying to figure out your environment.",
             ["Account Discovery", "Application Window Discovery", "Browser Information Discovery",
              "Cloud Infrastructure Discovery", "Cloud Service Dashboard", "Cloud Service Discovery",
              "Cloud Storage Object Discovery", "Container and Resource Discovery", "Debugger Evasion",
              "Device Driver Discovery", "Domain Trust Discovery", "File and Directory Discovery",
              "Group Policy Discovery", "Log Enumeration", "Network Service Discovery",
              "Network Share Discovery", "Network Sniffing", "Password Policy Discovery",
              "Peripheral Device Discovery", "Permission Groups Discovery", "Process Discovery",
              "Query Registry", "Remote System Discovery", "Software Discovery", "System Information Discovery",
              "System Location Discovery", "System Network Configuration Discovery",
              "System Network Connections Discovery", "System Owner/User Discovery",
              "System Service Discovery", "System Time Discovery", "Virtualization/Sandbox Evasion"]),
            ("Lateral Movement", "TA0008", "The adversary is trying to move through your environment.",
             ["Exploitation of Remote Services", "Internal Spearphishing", "Lateral Tool Transfer",
              "Remote Service Session Hijacking", "Remote Services", "Replication Through Removable Media",
              "Software Deployment Tools", "Taint Shared Content", "Use Alternate Authentication Material"]),
            ("Collection", "TA0009", "The adversary is trying to gather data of interest to their goal.",
             ["Adversary-in-the-Middle", "Archive Collected Data", "Audio Capture",
              "Automated Collection", "Browser Session Hijacking", "Clipboard Data",
              "Data from Cloud Storage", "Data from Configuration Repository", "Data from Information Repositories",
              "Data from Local System", "Data from Network Shared Drive", "Data from Removable Media",
              "Data Staged", "Email Collection", "Input Capture", "Screen Capture", "Video Capture"]),
            ("Command and Control", "TA0011", "The adversary is trying to communicate with compromised systems.",
             ["Application Layer Protocol", "Communication Through Removable Media",
              "Content Injection", "Data Encoding", "Data Obfuscation", "Dynamic Resolution",
              "Encrypted Channel", "Fallback Channels", "Hide Infrastructure", "Ingress Tool Transfer",
              "Multi-Stage Channels", "Non-Application Layer Protocol", "Non-Standard Port",
              "Protocol Tunneling", "Proxy", "Remote Access Software", "Traffic Signaling",
              "Web Service"]),
            ("Exfiltration", "TA0010", "The adversary is trying to steal data.",
             ["Automated Exfiltration", "Data Transfer Size Limits", "Exfiltration Over Alternative Protocol",
              "Exfiltration Over C2 Channel", "Exfiltration Over Other Network Medium",
              "Exfiltration Over Physical Medium", "Exfiltration Over Web Service",
              "Scheduled Transfer", "Transfer Data to Cloud Account"]),
            ("Impact", "TA0040", "The adversary is trying to manipulate, interrupt, or destroy your systems and data.",
             ["Account Access Removal", "Data Destruction", "Data Encrypted for Impact",
              "Data Manipulation", "Defacement", "Disk Wipe", "Endpoint Denial of Service",
              "Firmware Corruption", "Inhibit System Recovery", "Network Denial of Service",
              "Resource Hijacking", "Service Stop", "System Shutdown/Reboot"]),
        ]

        for tactic_name, tactic_id, description, techniques in tactics:
            self.entries.append(VocabEntry(
                term=tactic_name,
                domain=VocabDomain.MITRE_ATTACK,
                definition=description,
                abbreviation=tactic_id,
                aliases=[tactic_id, f"MITRE {tactic_name}"],
                context_sentences=[
                    f"The SOC detected activity consistent with the {tactic_name} tactic ({tactic_id}) in the MITRE ATT&CK framework.",
                    f"Alert correlation mapped the observed behavior to {tactic_name} ({tactic_id}).",
                    f"Threat hunting hypothesis focused on identifying {tactic_name} techniques in the environment.",
                ],
                related_terms=techniques[:5],
                agent_relevance=["detection", "triage", "threat_intel", "hunting", "investigation"],
                weight=2.0,
            ))
            for tech in techniques:
                self.entries.append(VocabEntry(
                    term=tech,
                    domain=VocabDomain.MITRE_ATTACK,
                    definition=f"ATT&CK technique under {tactic_name} ({tactic_id}): {tech}",
                    aliases=[f"{tactic_id}/{tech}"],
                    context_sentences=[
                        f"Behavioral detection rule triggered for {tech} technique under {tactic_name}.",
                        f"The adversary employed {tech} as part of their {tactic_name} operations.",
                        f"Investigation revealed evidence of {tech} activity on the compromised endpoint.",
                    ],
                    related_terms=[tactic_name],
                    agent_relevance=["detection", "hunting", "investigation", "threat_intel"],
                    weight=1.5,
                ))

    # ──────────────────────────────────────────────────────────────────────
    # Network Security
    # ──────────────────────────────────────────────────────────────────────
    def _build_network_security_vocab(self):
        terms = {
            "Intrusion Detection System": ("IDS", "A system that monitors network traffic for suspicious activity and known threats.", ["NIDS", "network IDS", "signature-based detection"]),
            "Intrusion Prevention System": ("IPS", "A system that monitors network traffic and actively blocks detected threats.", ["NIPS", "inline IPS"]),
            "Firewall": (None, "A network security device that monitors and controls incoming and outgoing network traffic.", ["next-gen firewall", "NGFW", "stateful firewall", "packet filter"]),
            "Network Segmentation": (None, "The practice of splitting a network into subnetworks to improve security and performance.", ["microsegmentation", "VLAN segmentation", "network zoning"]),
            "Deep Packet Inspection": ("DPI", "Advanced method of examining and managing network traffic by inspecting packet payloads.", ["payload inspection", "content inspection"]),
            "Network Access Control": ("NAC", "Security solution that enforces policy on devices seeking to access network resources.", ["802.1X", "port-based access control"]),
            "DNS Security": (None, "Protecting DNS infrastructure from attacks such as DNS spoofing, tunneling, and cache poisoning.", ["DNSSEC", "DNS filtering", "DNS sinkhole"]),
            "Network Traffic Analysis": ("NTA", "Monitoring and analysis of network communications to detect and investigate security threats.", ["traffic analysis", "flow analysis", "NetFlow analysis"]),
            "Zero Trust Network Access": ("ZTNA", "Security model that requires strict identity verification for every person and device.", ["zero trust architecture", "ZTA", "never trust always verify"]),
            "Secure Web Gateway": ("SWG", "Security solution that filters unwanted software/malware from user-initiated web traffic.", ["web proxy", "URL filtering"]),
            "Web Application Firewall": ("WAF", "Firewall that monitors, filters, and blocks HTTP traffic to and from a web application.", ["application firewall", "layer 7 firewall"]),
            "DDoS Mitigation": (None, "Techniques and tools used to resist or mitigate distributed denial-of-service attacks.", ["DDoS protection", "rate limiting", "traffic scrubbing"]),
            "Network Forensics": (None, "Monitoring and analysis of network traffic for information gathering and intrusion detection.", ["packet capture", "PCAP analysis", "traffic reconstruction"]),
            "SSL/TLS Inspection": (None, "Intercepting and inspecting encrypted traffic to detect threats hidden in HTTPS connections.", ["SSL decryption", "TLS interception", "encrypted traffic analysis"]),
            "Lateral Movement Detection": (None, "Identifying unauthorized movement between systems within a network.", ["east-west traffic monitoring", "internal segmentation"]),
            "Command and Control Detection": ("C2 Detection", "Identifying communication channels between compromised systems and attacker infrastructure.", ["C2 traffic analysis", "beacon detection", "callback detection"]),
            "Network Anomaly Detection": (None, "Using baselines and statistical models to identify unusual network behavior.", ["baseline deviation", "statistical anomaly detection"]),
            "Proxy Server": (None, "An intermediary server that forwards requests between clients and servers for security and control.", ["forward proxy", "reverse proxy", "transparent proxy"]),
            "VPN": ("Virtual Private Network", "Encrypted tunnel for secure remote access to network resources.", ["IPSec VPN", "SSL VPN", "site-to-site VPN"]),
            "Network Tap": (None, "A hardware device that provides a way to access data flowing across a network.", ["port mirror", "SPAN port", "packet broker"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.NETWORK_SECURITY, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The {term} detected anomalous traffic originating from the compromised subnet.",
                    f"SOC analysts configured the {term} to enhance perimeter defense capabilities.",
                    f"Network telemetry from the {term} was forwarded to the SIEM for correlation.",
                ],
                agent_relevance=["detection", "investigation", "hunting", "response"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Endpoint Security
    # ──────────────────────────────────────────────────────────────────────
    def _build_endpoint_security_vocab(self):
        terms = {
            "Endpoint Detection and Response": ("EDR", "Security solution for detecting, investigating, and responding to endpoint threats.", ["endpoint protection", "endpoint security", "EDR platform"]),
            "Extended Detection and Response": ("XDR", "Security platform that integrates data across endpoints, networks, cloud, and email.", ["cross-layer detection", "unified detection"]),
            "Antivirus": ("AV", "Software designed to detect and remove malicious software from endpoints.", ["anti-malware", "endpoint protection platform", "EPP"]),
            "Host-based Intrusion Detection": ("HIDS", "System that monitors and analyzes the internals of a computing system.", ["host IDS", "file integrity monitoring"]),
            "Application Whitelisting": (None, "Security practice allowing only approved applications to run on endpoints.", ["application control", "allowlisting", "software restriction"]),
            "Endpoint Isolation": (None, "Quarantining a compromised endpoint from the network to prevent threat spread.", ["network isolation", "host quarantine", "containment"]),
            "Process Injection Detection": (None, "Identifying malicious code injection into running processes.", ["DLL injection", "process hollowing", "thread injection"]),
            "Behavioral Analysis": (None, "Monitoring endpoint behavior patterns to detect anomalous or malicious activity.", ["behavioral detection", "UEBA", "user behavior analytics"]),
            "Memory Forensics": (None, "Analysis of volatile memory to find evidence of malicious activity.", ["RAM analysis", "memory dump analysis", "volatile data analysis"]),
            "Registry Monitoring": (None, "Tracking changes to system registry for persistence and configuration modifications.", ["registry auditing", "autorun monitoring"]),
            "File Integrity Monitoring": ("FIM", "Detecting changes to critical files that may indicate compromise.", ["change detection", "integrity checking"]),
            "Privilege Escalation Detection": (None, "Identifying attempts to gain elevated access on endpoints.", ["privesc detection", "elevation detection"]),
            "Living off the Land Detection": ("LOTL", "Detecting use of legitimate system tools for malicious purposes.", ["LOLBins", "living off the land binaries", "fileless attack detection"]),
            "Sysmon": (None, "Windows system service that logs system activity to the Windows event log.", ["System Monitor", "Sysmon64"]),
            "AMSI": ("Antimalware Scan Interface", "Windows interface that allows applications to integrate with anti-malware products.", ["script scanning", "in-memory scanning"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.ENDPOINT_SECURITY, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The {term} system flagged suspicious process behavior on workstation WS-0421.",
                    f"SOC tier-2 analyst leveraged {term} data to reconstruct the attack timeline.",
                    f"Automated response playbook triggered {term} capabilities for containment.",
                ],
                agent_relevance=["detection", "investigation", "response", "forensics", "hunting"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Cloud Security
    # ──────────────────────────────────────────────────────────────────────
    def _build_cloud_security_vocab(self):
        terms = {
            "Cloud-Native Application Protection Platform": ("CNAPP", "Unified platform for cloud security combining CSPM, CWPP, and CIEM capabilities.", ["cloud security platform", "cloud protection"]),
            "Cloud Security Posture Management": ("CSPM", "Automated identification and remediation of cloud infrastructure misconfigurations.", ["cloud posture", "configuration compliance"]),
            "Cloud Workload Protection Platform": ("CWPP", "Security solution for protecting workloads across cloud environments.", ["workload security", "server protection"]),
            "Cloud Infrastructure Entitlement Management": ("CIEM", "Managing and governing cloud identities and access entitlements.", ["entitlement management", "cloud IAM governance"]),
            "Cloud Access Security Broker": ("CASB", "Security policy enforcement point between cloud consumers and providers.", ["cloud security gateway"]),
            "Container Security": (None, "Protecting containerized applications throughout their lifecycle.", ["Docker security", "Kubernetes security", "container scanning"]),
            "Kubernetes Security": (None, "Securing Kubernetes clusters, pods, and workloads.", ["K8s security", "pod security", "RBAC", "admission control"]),
            "Serverless Security": (None, "Protecting serverless functions and applications.", ["Lambda security", "FaaS security", "function security"]),
            "Infrastructure as Code Security": ("IaC Security", "Scanning IaC templates for security misconfigurations.", ["Terraform scanning", "CloudFormation security", "IaC scanning"]),
            "Cloud Detection and Response": ("CDR", "Detecting and responding to threats in cloud environments.", ["cloud threat detection", "cloud incident response"]),
            "Service Mesh Security": (None, "Securing communication between microservices.", ["Istio security", "Envoy proxy", "mTLS"]),
            "Cloud Audit Logging": (None, "Capturing and analyzing cloud provider audit logs.", ["CloudTrail", "Azure Activity Log", "GCP Audit Logs"]),
            "Shared Responsibility Model": (None, "Framework defining security obligations between cloud providers and customers.", ["shared security model"]),
            "Cloud Misconfiguration": (None, "Incorrect or insecure configuration of cloud resources.", ["S3 bucket exposure", "public access misconfiguration"]),
            "Cloud Lateral Movement": (None, "Adversary movement between cloud services and resources.", ["cross-account access", "role chaining"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.CLOUD_SECURITY, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The {term} detected a critical misconfiguration in the production AWS account.",
                    f"Cloud security posture improved after deploying {term} across all environments.",
                    f"Investigation revealed the attacker exploited gaps not covered by {term}.",
                ],
                agent_relevance=["detection", "compliance", "investigation", "response"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Identity Security
    # ──────────────────────────────────────────────────────────────────────
    def _build_identity_security_vocab(self):
        terms = {
            "Identity and Access Management": ("IAM", "Framework for managing digital identities and controlling access.", ["access management", "identity governance"]),
            "Privileged Access Management": ("PAM", "Securing, managing, and monitoring privileged accounts.", ["privileged identity", "admin access control"]),
            "Multi-Factor Authentication": ("MFA", "Authentication requiring two or more verification factors.", ["2FA", "two-factor", "strong authentication"]),
            "Single Sign-On": ("SSO", "Authentication scheme allowing access to multiple applications with one login.", ["federated authentication"]),
            "Identity Governance and Administration": ("IGA", "Managing and governing digital identities across the enterprise.", ["identity lifecycle", "access certification"]),
            "Active Directory Security": (None, "Securing Microsoft Active Directory environments.", ["AD security", "domain security", "LDAP security"]),
            "Kerberos": (None, "Network authentication protocol used in Active Directory environments.", ["Kerberos tickets", "TGT", "TGS", "golden ticket"]),
            "SAML": ("Security Assertion Markup Language", "XML-based standard for exchanging authentication and authorization data.", ["SAML assertion", "SAML federation"]),
            "OAuth 2.0": (None, "Authorization framework enabling third-party application access.", ["OAuth token", "bearer token"]),
            "OpenID Connect": ("OIDC", "Authentication layer built on top of OAuth 2.0.", ["OIDC tokens", "ID token"]),
            "Credential Stuffing": (None, "Automated injection of stolen username/password pairs.", ["credential reuse attack"]),
            "Pass-the-Hash": ("PtH", "Attack technique using captured password hashes for authentication.", ["hash relay", "NTLM relay"]),
            "Pass-the-Ticket": ("PtT", "Attack using stolen Kerberos tickets to impersonate users.", ["ticket forgery", "silver ticket"]),
            "Golden Ticket Attack": (None, "Forging Kerberos TGT using the KRBTGT account hash.", ["KRBTGT compromise"]),
            "Identity Threat Detection and Response": ("ITDR", "Detecting and responding to identity-based threats.", ["identity protection", "identity security"]),
            "Zero Standing Privileges": ("ZSP", "Policy of providing no standing administrative access.", ["just-in-time access", "JIT access"]),
            "Certificate-Based Authentication": (None, "Using digital certificates for authentication.", ["PKI authentication", "smart card authentication"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.IDENTITY_SECURITY, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The identity security team detected anomalous {term} activity across the domain.",
                    f"Post-incident analysis revealed weaknesses in {term} controls.",
                    f"SOC implemented enhanced monitoring for {term} to detect credential abuse.",
                ],
                agent_relevance=["detection", "investigation", "compliance", "response"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Threat Intelligence
    # ──────────────────────────────────────────────────────────────────────
    def _build_threat_intel_vocab(self):
        terms = {
            "Indicator of Compromise": ("IOC", "Forensic data identifying potentially malicious activity.", ["indicators", "compromise indicators"]),
            "Indicator of Attack": ("IOA", "Behavioral patterns indicating an active attack.", ["attack indicators", "behavioral indicators"]),
            "Tactics Techniques and Procedures": ("TTPs", "The behavior patterns used by threat actors.", ["adversary TTPs", "attack techniques"]),
            "Threat Actor": (None, "Individual or group responsible for cyber threats.", ["APT group", "threat group", "adversary"]),
            "Advanced Persistent Threat": ("APT", "Sophisticated, long-term network intrusion aimed at stealing data.", ["state-sponsored threat", "advanced adversary"]),
            "Campaign": (None, "Coordinated series of attacks sharing common attributes.", ["attack campaign", "threat campaign"]),
            "STIX": ("Structured Threat Information eXpression", "Standard language for representing cyber threat intelligence.", ["STIX objects", "STIX bundle"]),
            "TAXII": ("Trusted Automated eXchange of Indicator Information", "Protocol for exchanging cyber threat intelligence.", ["TAXII server", "TAXII feed"]),
            "Threat Feed": (None, "Stream of data providing information about current threats.", ["intelligence feed", "IOC feed", "threat data feed"]),
            "Diamond Model": (None, "Intrusion analysis framework relating adversary, capability, infrastructure, and victim.", ["diamond model of intrusion analysis"]),
            "Kill Chain": (None, "Framework describing stages of a cyber attack.", ["Lockheed Martin Kill Chain", "cyber kill chain", "attack chain"]),
            "OSINT": ("Open Source Intelligence", "Intelligence collected from publicly available sources.", ["open source research", "public intelligence"]),
            "Dark Web Intelligence": (None, "Intelligence gathered from dark web forums, marketplaces, and communication channels.", ["dark web monitoring", "underground intelligence"]),
            "Threat Intelligence Platform": ("TIP", "System for aggregating, correlating, and analyzing threat data.", ["TI platform", "intel platform"]),
            "Attribution": (None, "Process of identifying the origin or responsible party of a cyber attack.", ["threat attribution", "actor attribution"]),
            "Malware Family": (None, "Classification grouping of related malware variants.", ["malware strain", "malware variant"]),
            "Command and Control Infrastructure": ("C2", "Servers and domains used by adversaries to maintain communications.", ["C2 server", "C&C", "callback server"]),
            "Watering Hole Attack": (None, "Compromising a website frequently visited by targets.", ["strategic web compromise"]),
            "Spear Phishing": (None, "Targeted phishing attack directed at specific individuals or organizations.", ["targeted phishing", "whaling"]),
            "Supply Chain Attack": (None, "Compromising software or hardware supply chains to reach targets.", ["supply chain compromise", "third-party compromise"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.THREAT_INTELLIGENCE, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"Threat intelligence analysis identified {term} associated with APT-29 operations.",
                    f"The SOC enriched alerts with {term} data from multiple intelligence feeds.",
                    f"Bead Memory correlation linked the current incident to known {term} patterns.",
                ],
                agent_relevance=["threat_intel", "detection", "hunting", "investigation"],
                weight=2.0,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Incident Response
    # ──────────────────────────────────────────────────────────────────────
    def _build_incident_response_vocab(self):
        terms = {
            "Incident Response Plan": ("IRP", "Documented procedures for detecting, responding to, and recovering from security incidents.", ["IR plan", "response procedures"]),
            "Containment": (None, "Actions taken to limit the scope and impact of a security incident.", ["short-term containment", "long-term containment"]),
            "Eradication": (None, "Removing the threat actor and malicious artifacts from the environment.", ["threat removal", "cleanup"]),
            "Recovery": (None, "Restoring affected systems and services to normal operations.", ["system restoration", "service recovery"]),
            "Lessons Learned": (None, "Post-incident review to improve future response capabilities.", ["after-action review", "post-mortem", "retrospective"]),
            "Playbook": (None, "Predefined set of procedures for responding to specific incident types.", ["response playbook", "runbook", "standard operating procedure"]),
            "Escalation": (None, "Process of elevating an incident to higher authority or specialized teams.", ["tier escalation", "management escalation"]),
            "Chain of Custody": (None, "Documentation tracking evidence handling from collection to presentation.", ["evidence chain", "custody documentation"]),
            "Mean Time to Detect": ("MTTD", "Average time taken to identify a security incident.", ["detection time", "time to detect"]),
            "Mean Time to Respond": ("MTTR", "Average time taken to contain and remediate a security incident.", ["response time", "time to respond"]),
            "Incident Classification": (None, "Categorizing incidents by type, severity, and impact.", ["incident categorization", "severity classification"]),
            "Triage": (None, "Initial assessment and prioritization of security alerts and incidents.", ["alert triage", "incident triage", "initial assessment"]),
            "Remediation": (None, "Actions taken to fix vulnerabilities and prevent recurrence.", ["vulnerability remediation", "patch management"]),
            "Business Impact Analysis": ("BIA", "Assessment of potential effects of incident on business operations.", ["impact assessment"]),
            "Communication Plan": (None, "Procedures for internal and external communications during incidents.", ["notification procedures", "stakeholder communication"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.INCIDENT_RESPONSE, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The incident response team executed {term} procedures within the defined SLA.",
                    f"SOC orchestrator agent initiated {term} workflow based on incident classification.",
                    f"Post-incident review highlighted the effectiveness of {term} in reducing MTTR.",
                ],
                agent_relevance=["response", "orchestrator", "triage", "investigation"],
                weight=1.8,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Threat Hunting
    # ──────────────────────────────────────────────────────────────────────
    def _build_threat_hunting_vocab(self):
        terms = {
            "Hypothesis-Driven Hunting": (None, "Proactive threat hunting based on formulated hypotheses about adversary behavior.", ["hypothesis testing", "structured hunting"]),
            "Hunt Query": (None, "Specific search queries designed to uncover hidden threats.", ["hunting query", "detection query", "KQL query"]),
            "Baseline Deviation": (None, "Identifying anomalies by comparing current behavior against established baselines.", ["anomaly detection", "deviation analysis"]),
            "Threat Hunt Playbook": (None, "Documented procedures and queries for systematic threat hunting.", ["hunt plan", "hunting methodology"]),
            "Living off the Land": ("LOTL", "Adversary technique using legitimate system tools for malicious purposes.", ["LOLBins", "LOLBas", "fileless techniques"]),
            "Persistence Mechanism Detection": (None, "Hunting for techniques adversaries use to maintain access.", ["persistence hunting", "autorun analysis"]),
            "Sigma Rules": (None, "Generic signature format for SIEM systems to describe relevant log events.", ["Sigma detection", "Sigma queries"]),
            "YARA Rules": (None, "Pattern matching tool for identifying and classifying malware samples.", ["YARA signatures", "YARA patterns"]),
            "Proactive Detection": (None, "Searching for threats before they trigger automated alerts.", ["proactive hunting", "active defense"]),
            "Attack Surface Analysis": (None, "Evaluating the total attack surface for potential entry points.", ["surface mapping", "exposure analysis"]),
            "Data Stacking": (None, "Statistical analysis technique to identify outliers in large datasets.", ["frequency analysis", "least frequency analysis"]),
            "Hunt Maturity Model": (None, "Framework for assessing and improving threat hunting capabilities.", ["HMM", "hunting maturity"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.THREAT_HUNTING, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The threat hunting team employed {term} to uncover previously undetected intrusions.",
                    f"Hunt agent leveraged {term} across the normalized data lake.",
                    f"Quarterly hunt operations included {term} focused on APT-level persistence.",
                ],
                agent_relevance=["hunting", "detection", "threat_intel", "investigation"],
                weight=1.8,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Digital Forensics
    # ──────────────────────────────────────────────────────────────────────
    def _build_forensics_vocab(self):
        terms = {
            "Disk Image": (None, "Bit-for-bit copy of a storage device for forensic analysis.", ["forensic image", "dd image", "E01 image"]),
            "Memory Dump": (None, "Capture of volatile memory contents for analysis.", ["RAM dump", "memory capture", "crash dump"]),
            "Timeline Analysis": (None, "Reconstructing sequence of events from forensic artifacts.", ["temporal analysis", "event timeline", "super timeline"]),
            "Artifact Analysis": (None, "Examining digital artifacts for evidence of malicious activity.", ["forensic artifacts", "system artifacts"]),
            "File Carving": (None, "Recovering files from unallocated disk space without file system metadata.", ["data carving", "file recovery"]),
            "Registry Forensics": (None, "Analyzing Windows Registry hives for forensic evidence.", ["registry analysis", "hive analysis"]),
            "Browser Forensics": (None, "Analyzing web browser artifacts including history, cache, and cookies.", ["web forensics", "browser history analysis"]),
            "Email Forensics": (None, "Analyzing email headers, content, and metadata for investigation.", ["email analysis", "header analysis"]),
            "Mobile Forensics": (None, "Extracting and analyzing data from mobile devices.", ["phone forensics", "mobile extraction"]),
            "Network Forensics": (None, "Capturing and analyzing network traffic for investigation.", ["packet forensics", "traffic analysis"]),
            "Volatility": (None, "Open-source memory forensics framework for analyzing RAM dumps.", ["volatility framework", "memory analysis tool"]),
            "Autopsy": (None, "Open-source digital forensics platform for analyzing disk images.", ["Sleuth Kit", "forensic browser"]),
            "Write Blocker": (None, "Hardware or software preventing modification of evidence during acquisition.", ["forensic write blocker"]),
            "Hash Verification": (None, "Using cryptographic hashes to verify evidence integrity.", ["MD5 verification", "SHA-256 hash", "integrity check"]),
            "Evidence Preservation": (None, "Maintaining the integrity and admissibility of digital evidence.", ["evidence handling", "forensic preservation"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.DIGITAL_FORENSICS, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The forensics agent initiated {term} procedures on the compromised system.",
                    f"Evidence from {term} was critical in determining the root cause of the breach.",
                    f"Automated {term} workflow preserved chain of custody requirements.",
                ],
                agent_relevance=["forensics", "investigation", "response"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Malware Analysis
    # ──────────────────────────────────────────────────────────────────────
    def _build_malware_analysis_vocab(self):
        terms = {
            "Static Analysis": (None, "Examining malware without executing it.", ["code analysis", "disassembly"]),
            "Dynamic Analysis": (None, "Executing malware in a controlled environment to observe behavior.", ["behavioral analysis", "sandbox analysis"]),
            "Sandbox": (None, "Isolated environment for safely executing and analyzing suspicious files.", ["malware sandbox", "detonation chamber"]),
            "Reverse Engineering": (None, "Analyzing compiled code to understand its functionality.", ["binary analysis", "disassembly analysis"]),
            "Packing": (None, "Technique to compress or encrypt malware to evade detection.", ["packed binary", "UPX packing", "custom packer"]),
            "Obfuscation": (None, "Techniques to make code difficult to understand and analyze.", ["code obfuscation", "string encryption"]),
            "Command and Control Protocol": (None, "Communication protocol between malware and attacker infrastructure.", ["C2 protocol", "beaconing protocol"]),
            "Dropper": (None, "Malware that installs additional malicious components on a system.", ["malware dropper", "payload delivery"]),
            "Payload": (None, "The malicious code delivered and executed by an exploit or dropper.", ["malware payload", "shellcode"]),
            "Ransomware": (None, "Malware that encrypts files and demands payment for decryption.", ["crypto-ransomware", "ransom malware"]),
            "Rootkit": (None, "Malware designed to provide continued privileged access while hiding its presence.", ["kernel rootkit", "user-mode rootkit"]),
            "Backdoor": (None, "Covert method of bypassing normal authentication to access a system.", ["remote access trojan", "RAT"]),
            "Keylogger": (None, "Software or hardware that records keystrokes.", ["keystroke logger", "input capture"]),
            "Fileless Malware": (None, "Malware that operates entirely in memory without writing to disk.", ["memory-only malware", "living off the land"]),
            "Polymorphic Malware": (None, "Malware that changes its code to avoid signature-based detection.", ["metamorphic malware", "self-modifying code"]),
            "Indicator Extraction": (None, "Process of identifying IOCs from malware samples.", ["IOC extraction", "artifact extraction"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.MALWARE_ANALYSIS, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"Malware analysis revealed {term} characteristics consistent with APT-level tooling.",
                    f"The {term} phase of analysis extracted critical IOCs for threat intelligence sharing.",
                    f"Automated {term} in the sandbox environment identified novel evasion techniques.",
                ],
                agent_relevance=["forensics", "threat_intel", "detection", "investigation"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Vulnerability Management
    # ──────────────────────────────────────────────────────────────────────
    def _build_vulnerability_mgmt_vocab(self):
        terms = {
            "Common Vulnerabilities and Exposures": ("CVE", "Standardized identifiers for publicly known vulnerabilities.", ["CVE ID", "vulnerability identifier"]),
            "Common Weakness Enumeration": ("CWE", "Categorization system for software and hardware weakness types.", ["weakness type", "vulnerability class"]),
            "Common Vulnerability Scoring System": ("CVSS", "Standardized framework for rating vulnerability severity.", ["CVSS score", "vulnerability score", "severity rating"]),
            "Vulnerability Scanner": (None, "Tool that automatically scans systems for known vulnerabilities.", ["Nessus", "Qualys", "vulnerability assessment"]),
            "Patch Management": (None, "Process of managing updates to software and systems.", ["patching", "update management"]),
            "Zero-Day Vulnerability": (None, "Previously unknown vulnerability with no available patch.", ["0-day", "zero-day exploit"]),
            "Exploit": (None, "Code or technique that takes advantage of a vulnerability.", ["exploit code", "proof of concept", "PoC"]),
            "Attack Vector": (None, "The path or means by which an attacker can gain access.", ["entry point", "attack path"]),
            "Vulnerability Prioritization": (None, "Process of ranking vulnerabilities based on risk and exploitability.", ["risk-based prioritization", "EPSS"]),
            "Security Advisory": (None, "Notification about a security vulnerability and recommended actions.", ["vendor advisory", "security bulletin"]),
            "Exploit Prediction Scoring System": ("EPSS", "Model predicting the probability of a vulnerability being exploited.", ["exploit probability"]),
            "Known Exploited Vulnerabilities": ("KEV", "CISA catalog of vulnerabilities known to be actively exploited.", ["CISA KEV", "exploited vulnerabilities"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.VULNERABILITY_MANAGEMENT, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"Vulnerability management scan identified {term} requiring immediate remediation.",
                    f"The compliance agent verified {term} status across all production systems.",
                    f"Risk assessment incorporated {term} data into the overall threat landscape analysis.",
                ],
                agent_relevance=["compliance", "detection", "response", "triage"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Compliance & Governance
    # ──────────────────────────────────────────────────────────────────────
    def _build_compliance_vocab(self):
        frameworks = {
            "NIST Cybersecurity Framework": ("NIST CSF", "Voluntary guidance for managing cybersecurity risk.", ["NIST framework", "CSF"]),
            "ISO 27001": (None, "International standard for information security management systems.", ["ISO/IEC 27001", "ISMS"]),
            "SOC 2": (None, "Auditing procedure ensuring service providers manage data securely.", ["SOC 2 Type I", "SOC 2 Type II"]),
            "PCI DSS": ("Payment Card Industry Data Security Standard", "Security standard for organizations handling credit card data.", ["PCI compliance", "card data security"]),
            "HIPAA": ("Health Insurance Portability and Accountability Act", "US regulation for protecting health information.", ["healthcare compliance", "PHI protection"]),
            "GDPR": ("General Data Protection Regulation", "EU regulation for data protection and privacy.", ["data protection regulation", "EU privacy"]),
            "CCPA": ("California Consumer Privacy Act", "California state privacy regulation.", ["California privacy", "consumer privacy"]),
            "FedRAMP": ("Federal Risk and Authorization Management Program", "US government cloud security authorization.", ["federal cloud security"]),
            "CMMC": ("Cybersecurity Maturity Model Certification", "DoD cybersecurity requirement for defense contractors.", ["defense cybersecurity"]),
            "CIS Controls": (None, "Prioritized set of actions to protect against known cyber attack vectors.", ["CIS Benchmarks", "Center for Internet Security"]),
            "Risk Assessment": (None, "Process of identifying, analyzing, and evaluating security risks.", ["risk analysis", "threat assessment"]),
            "Security Audit": (None, "Systematic evaluation of security controls and policies.", ["compliance audit", "security review"]),
            "Data Loss Prevention": ("DLP", "Technologies preventing unauthorized data transfer.", ["data leak prevention", "data protection"]),
            "Access Review": (None, "Periodic review of user access rights and permissions.", ["entitlement review", "access certification"]),
            "Security Policy": (None, "Documented rules and practices regulating security management.", ["information security policy", "acceptable use policy"]),
        }

        for term, (abbr, definition, aliases) in frameworks.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.COMPLIANCE_GOVERNANCE, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"Compliance agent verified all controls mapped to {term} requirements.",
                    f"Audit findings related to {term} were prioritized for immediate remediation.",
                    f"The SOC dashboard displays real-time {term} compliance status metrics.",
                ],
                agent_relevance=["compliance", "orchestrator"],
                weight=1.2,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # SIEM / SOAR
    # ──────────────────────────────────────────────────────────────────────
    def _build_siem_soar_vocab(self):
        terms = {
            "Security Information and Event Management": ("SIEM", "Platform that aggregates and correlates security events from multiple sources.", ["SIEM platform", "log management"]),
            "Security Orchestration Automation and Response": ("SOAR", "Platform that automates security operations and incident response.", ["SOAR platform", "orchestration"]),
            "Correlation Rule": (None, "Logic that identifies relationships between multiple security events.", ["detection rule", "correlation logic"]),
            "Use Case": (None, "Defined detection scenario implemented in the SIEM.", ["detection use case", "monitoring use case"]),
            "Log Source": (None, "System or application generating security-relevant logs.", ["data source", "event source"]),
            "Event Normalization": (None, "Standardizing event formats from diverse sources.", ["log normalization", "OCSF normalization"]),
            "Alert Fatigue": (None, "Desensitization of analysts due to high volume of alerts.", ["alert overload", "false positive fatigue"]),
            "Enrichment": (None, "Adding context and intelligence to security alerts.", ["alert enrichment", "data enrichment", "context enrichment"]),
            "Automation Playbook": (None, "Automated workflow for handling specific security scenarios.", ["SOAR playbook", "automated response"]),
            "Detection Engineering": (None, "Practice of designing, testing, and maintaining detection rules.", ["detection development", "rule engineering"]),
            "Threat Detection Rule": (None, "Specific rule or query designed to detect threat activity.", ["detection signature", "behavioral rule"]),
            "Alert Correlation": (None, "Linking related alerts to identify broader attack patterns.", ["event correlation", "attack chain correlation"]),
            "Security Data Lake": (None, "Centralized repository for security telemetry and event data.", ["data lake", "security lake"]),
            "SPL": ("Search Processing Language", "Query language used in Splunk for searching and analyzing data.", ["Splunk query"]),
            "KQL": ("Kusto Query Language", "Query language used in Microsoft Sentinel and Azure.", ["Kusto query"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.SIEM_SOAR, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The {term} capability was enhanced to reduce mean time to detection.",
                    f"SOC analysts leveraged {term} to streamline the investigation workflow.",
                    f"Integration of {term} with the agentic platform improved operational efficiency.",
                ],
                agent_relevance=["detection", "triage", "orchestrator", "response"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Log Analysis
    # ──────────────────────────────────────────────────────────────────────
    def _build_log_analysis_vocab(self):
        terms = {
            "Windows Event Log": (None, "System logging mechanism in Windows operating systems.", ["Event Viewer", "EVTX", "Windows logs"]),
            "Syslog": (None, "Standard for message logging across network devices.", ["rsyslog", "syslog-ng"]),
            "Audit Log": (None, "Record of security-relevant events and user activities.", ["audit trail", "security log"]),
            "Log Aggregation": (None, "Collecting and centralizing logs from multiple sources.", ["log collection", "centralized logging"]),
            "Log Parsing": (None, "Extracting structured data from raw log entries.", ["log extraction", "field extraction"]),
            "Log Retention": (None, "Policy governing how long logs are stored.", ["retention policy", "data retention"]),
            "Event ID": (None, "Unique identifier for specific types of Windows events.", ["Windows Event ID", "event code"]),
            "Common Event Format": ("CEF", "Standard log format for interoperability between security devices.", ["ArcSight CEF"]),
            "Log Forwarding": (None, "Transmitting logs from source systems to centralized collectors.", ["event forwarding", "log shipping"]),
            "Structured Logging": (None, "Logging in a consistent, machine-parseable format.", ["JSON logging", "key-value logging"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.LOG_ANALYSIS, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The detection agent analyzed {term} data to identify suspicious authentication patterns.",
                    f"OCSF-normalized {term} records were ingested into the security data lake.",
                ],
                agent_relevance=["detection", "investigation", "forensics", "hunting"],
                weight=1.2,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Network Protocols
    # ──────────────────────────────────────────────────────────────────────
    def _build_network_protocols_vocab(self):
        protocols = [
            ("TCP/IP", "Transmission Control Protocol/Internet Protocol", "Fundamental communication protocol suite of the Internet."),
            ("HTTP/HTTPS", "Hypertext Transfer Protocol", "Application protocol for distributed, collaborative, hypermedia information systems."),
            ("DNS", "Domain Name System", "Hierarchical naming system for translating domain names to IP addresses."),
            ("DHCP", "Dynamic Host Configuration Protocol", "Network protocol for automatically assigning IP addresses to devices."),
            ("SSH", "Secure Shell", "Cryptographic network protocol for secure remote access."),
            ("RDP", "Remote Desktop Protocol", "Microsoft protocol for remote desktop connectivity."),
            ("SMB", "Server Message Block", "Network protocol for file and printer sharing."),
            ("LDAP", "Lightweight Directory Access Protocol", "Protocol for accessing and managing directory services."),
            ("SNMP", "Simple Network Management Protocol", "Protocol for managing devices on IP networks."),
            ("FTP/SFTP", "File Transfer Protocol", "Protocols for transferring files between systems."),
            ("NTP", "Network Time Protocol", "Protocol for synchronizing clocks across computer systems."),
            ("ICMP", "Internet Control Message Protocol", "Supporting protocol used for diagnostics and error reporting."),
            ("ARP", "Address Resolution Protocol", "Protocol for mapping IP addresses to MAC addresses."),
            ("BGP", "Border Gateway Protocol", "Protocol for exchanging routing information between autonomous systems."),
            ("TLS", "Transport Layer Security", "Cryptographic protocol for secure communication over networks."),
            ("WMI", "Windows Management Instrumentation", "Windows infrastructure for managing data and operations."),
            ("Kerberos", None, "Network authentication protocol using secret-key cryptography."),
            ("RADIUS", "Remote Authentication Dial-In User Service", "Networking protocol providing centralized AAA management."),
        ]

        for name, full_name, definition in protocols:
            self.entries.append(VocabEntry(
                term=name, domain=VocabDomain.NETWORK_PROTOCOLS, definition=definition,
                abbreviation=full_name,
                context_sentences=[
                    f"Anomalous {name} traffic was detected by the network analysis module.",
                    f"Investigation revealed the attacker leveraged {name} for lateral movement.",
                ],
                agent_relevance=["detection", "investigation", "hunting", "forensics"],
                weight=1.2,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Cryptography
    # ──────────────────────────────────────────────────────────────────────
    def _build_cryptography_vocab(self):
        terms = [
            ("AES", "Advanced Encryption Standard", "Symmetric block cipher widely used for data encryption."),
            ("RSA", "Rivest-Shamir-Adleman", "Asymmetric cryptographic algorithm for secure data transmission."),
            ("SHA-256", "Secure Hash Algorithm 256-bit", "Cryptographic hash function producing 256-bit digest."),
            ("MD5", "Message Digest 5", "Widely used hash function producing 128-bit hash value."),
            ("Public Key Infrastructure", "PKI", "Framework for managing digital certificates and public-key encryption."),
            ("Digital Certificate", None, "Electronic document used to prove ownership of a public key."),
            ("Certificate Authority", "CA", "Entity that issues digital certificates."),
            ("Encryption at Rest", None, "Encrypting data stored on disk or other storage media."),
            ("Encryption in Transit", None, "Encrypting data being transmitted over a network."),
            ("Key Management", None, "Administration of cryptographic keys throughout their lifecycle."),
            ("Hashing", None, "One-way function producing fixed-size output from variable input."),
            ("Digital Signature", None, "Cryptographic mechanism for verifying document authenticity."),
            ("Homomorphic Encryption", None, "Encryption allowing computation on ciphertext without decryption."),
        ]

        for name, abbr, definition in terms:
            self.entries.append(VocabEntry(
                term=name, domain=VocabDomain.CRYPTOGRAPHY, definition=definition,
                abbreviation=abbr,
                context_sentences=[
                    f"The forensics team analyzed {name} implementations for potential weaknesses.",
                    f"Security audit verified proper {name} usage across all sensitive data stores.",
                ],
                agent_relevance=["forensics", "compliance", "investigation"],
                weight=1.0,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # OCSF (Open Cybersecurity Schema Framework)
    # ──────────────────────────────────────────────────────────────────────
    def _build_ocsf_vocab(self):
        categories = [
            ("System Activity", "1", "Events related to system operations such as process creation and file access."),
            ("Findings", "2", "Security findings including vulnerabilities and compliance violations."),
            ("Identity & Access Management", "3", "Authentication, authorization, and account management events."),
            ("Network Activity", "4", "Network communication events including connections and DNS queries."),
            ("Discovery", "5", "Events related to inventory and configuration discovery."),
            ("Application Activity", "6", "Application-level events including API activity and web requests."),
        ]

        ocsf_terms = [
            ("OCSF Event Class", None, "Standardized event type classification in the OCSF schema."),
            ("OCSF Category", None, "Top-level grouping of related event classes in OCSF."),
            ("OCSF Object", None, "Reusable data structure representing entities in OCSF events."),
            ("OCSF Profile", None, "Extension mechanism for adding domain-specific attributes to OCSF."),
            ("Event Normalization", None, "Process of converting raw events to OCSF format."),
            ("Schema Mapping", None, "Mapping vendor-specific fields to OCSF standard fields."),
            ("Observables", None, "Key entities extracted from events for correlation and enrichment."),
            ("Activity ID", None, "Numeric identifier specifying the type of activity in an OCSF event."),
            ("Severity ID", None, "Standardized severity classification in OCSF format."),
            ("Status Code", None, "Outcome status of the activity described in an OCSF event."),
        ]

        for name, cat_id, definition in categories:
            self.entries.append(VocabEntry(
                term=f"OCSF {name}", domain=VocabDomain.OCSF, definition=definition,
                abbreviation=f"Category {cat_id}",
                context_sentences=[
                    f"Security events were normalized to OCSF {name} (Category {cat_id}) format.",
                    f"The data lake ingested OCSF-normalized {name} events from all log sources.",
                ],
                agent_relevance=["detection", "triage", "investigation", "orchestrator"],
                weight=1.5,
            ))

        for name, abbr, definition in ocsf_terms:
            self.entries.append(VocabEntry(
                term=name, domain=VocabDomain.OCSF, definition=definition,
                abbreviation=abbr,
                context_sentences=[
                    f"The {name} was applied during log normalization pipeline processing.",
                    f"Detection rules reference {name} for cross-source correlation.",
                ],
                agent_relevance=["detection", "triage", "orchestrator"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Alert Management
    # ──────────────────────────────────────────────────────────────────────
    def _build_alert_management_vocab(self):
        terms = {
            "True Positive": (None, "Alert correctly identifying malicious activity.", ["valid alert", "confirmed alert"]),
            "False Positive": (None, "Alert incorrectly identifying benign activity as malicious.", ["benign alert", "FP"]),
            "True Negative": (None, "Correctly not alerting on benign activity.", ["correct silence"]),
            "False Negative": (None, "Failure to alert on actual malicious activity.", ["missed detection", "FN"]),
            "Alert Tuning": (None, "Adjusting detection rules to optimize signal-to-noise ratio.", ["rule tuning", "threshold adjustment"]),
            "Alert Aggregation": (None, "Combining related alerts into a single consolidated alert.", ["alert grouping", "deduplication"]),
            "Severity Score": (None, "Numerical rating of alert importance based on multiple factors.", ["risk score", "priority score"]),
            "Alert Disposition": (None, "Final determination of alert status after analysis.", ["alert closure", "alert resolution"]),
            "Alert Queue": (None, "Ordered list of alerts awaiting analyst review.", ["alert backlog", "pending alerts"]),
            "SLA Compliance": (None, "Meeting defined service level agreements for alert response times.", ["response SLA", "time-based SLA"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.ALERT_MANAGEMENT, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"Triage agent classified the alert as {term} based on enrichment data.",
                    f"The {term} metric improved by 40% after implementing ML-based triage.",
                ],
                agent_relevance=["triage", "detection", "orchestrator"],
                weight=1.5,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Data Security
    # ──────────────────────────────────────────────────────────────────────
    def _build_data_security_vocab(self):
        terms = {
            "Data Classification": (None, "Categorizing data based on sensitivity and handling requirements.", ["data labeling", "sensitivity classification"]),
            "Data Loss Prevention": ("DLP", "Technologies and policies preventing unauthorized data exfiltration.", ["data leak prevention"]),
            "Data Masking": (None, "Obscuring sensitive data elements while maintaining usability.", ["data obfuscation", "tokenization"]),
            "Database Activity Monitoring": ("DAM", "Monitoring and auditing database access and operations.", ["database monitoring"]),
            "Data Encryption": (None, "Protecting data confidentiality through cryptographic transformation.", ["encryption", "data protection"]),
            "Data Exfiltration Detection": (None, "Identifying unauthorized transfer of data outside the organization.", ["exfil detection", "data theft detection"]),
            "Insider Threat": (None, "Security risk originating from within the organization.", ["insider risk", "internal threat"]),
            "Data Governance": (None, "Framework for managing data assets across the organization.", ["data management", "data stewardship"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.DATA_SECURITY, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The {term} control detected unauthorized access to classified data stores.",
                    f"Investigation leveraged {term} logs to trace the data breach timeline.",
                ],
                agent_relevance=["detection", "investigation", "compliance", "forensics"],
                weight=1.2,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Application Security
    # ──────────────────────────────────────────────────────────────────────
    def _build_application_security_vocab(self):
        terms = {
            "SQL Injection": ("SQLi", "Code injection technique exploiting vulnerabilities in database queries.", ["SQL injection attack", "database injection"]),
            "Cross-Site Scripting": ("XSS", "Attack injecting malicious scripts into web pages viewed by other users.", ["reflected XSS", "stored XSS", "DOM XSS"]),
            "Cross-Site Request Forgery": ("CSRF", "Attack forcing authenticated users to perform unintended actions.", ["XSRF", "session riding"]),
            "Server-Side Request Forgery": ("SSRF", "Attack causing the server to make requests to unintended locations.", ["SSRF attack"]),
            "Remote Code Execution": ("RCE", "Vulnerability allowing an attacker to execute arbitrary code on a target system.", ["code execution", "arbitrary code execution"]),
            "OWASP Top 10": (None, "Standard awareness document for web application security risks.", ["OWASP", "web security risks"]),
            "API Security": (None, "Protecting application programming interfaces from abuse and attacks.", ["API gateway security", "API authentication"]),
            "Static Application Security Testing": ("SAST", "Analyzing source code for security vulnerabilities without execution.", ["code scanning", "source code analysis"]),
            "Dynamic Application Security Testing": ("DAST", "Testing running applications for security vulnerabilities.", ["runtime testing", "black-box testing"]),
            "Software Composition Analysis": ("SCA", "Identifying known vulnerabilities in open-source components.", ["dependency scanning", "library analysis"]),
            "Web Shell": (None, "Malicious script uploaded to a web server providing remote access.", ["web backdoor", "PHP shell"]),
            "Deserialization Attack": (None, "Exploiting insecure deserialization to execute arbitrary code.", ["insecure deserialization", "object injection"]),
        }

        for term, (abbr, definition, aliases) in terms.items():
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.APPLICATION_SECURITY, definition=definition,
                abbreviation=abbr, aliases=aliases,
                context_sentences=[
                    f"The detection agent identified a {term} attempt against the customer portal.",
                    f"WAF rules were updated to better detect {term} patterns.",
                ],
                agent_relevance=["detection", "investigation", "response"],
                weight=1.3,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Chatbot Conversational Vocabulary
    # ──────────────────────────────────────────────────────────────────────
    def _build_chatbot_conversational_vocab(self):
        phrases = [
            ("Incident Summary", "A concise overview of a security incident including timeline, impact, and status."),
            ("Alert Status", "Current state of a security alert in the processing pipeline."),
            ("Can you explain", "User request for clarification or detailed explanation of a security concept."),
            ("Show me the details", "User request to display comprehensive information about an alert or incident."),
            ("What is the current threat level", "Inquiry about the organization's current security posture."),
            ("Escalate this incident", "Request to raise the incident priority or involve additional responders."),
            ("Run a scan", "Request to initiate a security scan or assessment."),
            ("Check compliance status", "Request to verify adherence to security policies and regulations."),
            ("Generate a report", "Request to create a formatted security report."),
            ("What happened", "Inquiry about the sequence of events in an incident."),
            ("Who is affected", "Inquiry about the scope of impact from a security event."),
            ("Is this a false positive", "Question about the accuracy of an alert determination."),
            ("What should I do next", "Request for recommended response actions."),
            ("Show recent alerts", "Request to display the latest security alerts."),
            ("Block this IP", "Request to add an IP address to the blocklist."),
            ("Investigate this host", "Request to perform detailed analysis on a specific system."),
            ("What is the MITRE mapping", "Request for MITRE ATT&CK technique mapping of observed behavior."),
            ("Create a ticket", "Request to generate an incident ticket in the tracking system."),
            ("Update the playbook", "Request to modify incident response procedures."),
            ("Show the attack timeline", "Request to display the chronological sequence of attack events."),
            ("What are the IOCs", "Request to list indicators of compromise from an investigation."),
            ("Check if this is known", "Request to verify if a threat is previously documented."),
            ("Summarize the findings", "Request for a concise summary of investigation results."),
            ("What is the blast radius", "Inquiry about the potential scope of impact from a security event."),
            ("Are there similar incidents", "Request to identify historically related security events."),
            ("Close this case", "Request to finalize and close an incident investigation."),
            ("What is our exposure", "Inquiry about the organization's vulnerability surface."),
            ("Help me understand this alert", "Request for guided interpretation of alert details."),
            ("Is this threat actor known", "Inquiry about prior intelligence on an identified adversary."),
            ("What remediation steps are needed", "Request for specific actions to resolve a security issue."),
        ]

        for term, definition in phrases:
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.CONVERSATIONAL, definition=definition,
                context_sentences=[
                    f"SOC analyst to chatbot: '{term}' — triggering appropriate response workflow.",
                    f"The chatbot interpreted '{term}' and routed the query to the relevant agent.",
                ],
                agent_relevance=["chatbot", "orchestrator"],
                weight=1.0,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Guided Workflow Vocabulary
    # ──────────────────────────────────────────────────────────────────────
    def _build_guided_workflow_vocab(self):
        workflows = [
            ("Step-by-step investigation", "Guided process for systematically investigating security incidents."),
            ("Automated triage workflow", "Machine-assisted alert triage and classification pipeline."),
            ("Threat hunting checklist", "Structured list of hunting activities and verification steps."),
            ("Incident response runbook", "Detailed procedures for responding to specific incident types."),
            ("Compliance verification workflow", "Guided process for verifying security control compliance."),
            ("Forensic evidence collection", "Step-by-step procedure for proper evidence acquisition."),
            ("Malware analysis procedure", "Guided workflow for analyzing suspicious files and executables."),
            ("Vulnerability assessment workflow", "Structured process for identifying and prioritizing vulnerabilities."),
            ("Security review checklist", "Comprehensive list of items to verify during security reviews."),
            ("Alert enrichment pipeline", "Automated workflow for adding context to security alerts."),
            ("Escalation decision tree", "Decision framework for determining when and how to escalate."),
            ("Post-incident review template", "Structured format for conducting after-action reviews."),
        ]

        for term, definition in workflows:
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.GUIDED_WORKFLOW, definition=definition,
                context_sentences=[
                    f"Analyst initiated the '{term}' in the SOC chatbot interface.",
                    f"The orchestrator agent guided the analyst through the {term}.",
                ],
                agent_relevance=["chatbot", "orchestrator", "response"],
                weight=1.0,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Status Reporting Vocabulary
    # ──────────────────────────────────────────────────────────────────────
    def _build_status_reporting_vocab(self):
        terms = [
            ("Open incidents", "Number of currently active security incidents."),
            ("Closed incidents", "Number of resolved security incidents."),
            ("Pending review", "Items awaiting analyst assessment."),
            ("Critical alerts", "Alerts with the highest severity classification."),
            ("MTTD trending", "Mean time to detect performance over time."),
            ("MTTR trending", "Mean time to respond performance over time."),
            ("False positive rate", "Percentage of alerts determined to be benign."),
            ("Alert volume", "Total number of alerts generated in a time period."),
            ("Top attack techniques", "Most frequently observed MITRE ATT&CK techniques."),
            ("Active threat actors", "Known adversary groups currently targeting the environment."),
            ("Compliance score", "Numerical representation of regulatory compliance status."),
            ("Risk posture", "Overall assessment of the organization's security risk level."),
            ("SLA performance", "Service level agreement adherence metrics."),
            ("Agent performance metrics", "Operational statistics for SOC AI agents."),
            ("Detection coverage", "Percentage of known threats detectable by current rules."),
        ]

        for term, definition in terms:
            self.entries.append(VocabEntry(
                term=term, domain=VocabDomain.STATUS_REPORTING, definition=definition,
                context_sentences=[
                    f"The daily SOC briefing reported {term} across all monitored environments.",
                    f"Dashboard widget displays real-time {term} data for management visibility.",
                ],
                agent_relevance=["chatbot", "orchestrator", "compliance"],
                weight=1.0,
            ))

    # ──────────────────────────────────────────────────────────────────────
    # Public Methods
    # ──────────────────────────────────────────────────────────────────────

    def get_entries_by_domain(self, domain: VocabDomain) -> list[VocabEntry]:
        """Get all vocabulary entries for a specific domain."""
        return [e for e in self.entries if e.domain == domain]

    def get_entries_by_agent(self, agent_name: str) -> list[VocabEntry]:
        """Get vocabulary entries relevant to a specific agent."""
        return [e for e in self.entries if agent_name in e.agent_relevance]

    def get_all_terms(self) -> list[str]:
        """Get flat list of all terms."""
        return [e.term for e in self.entries]

    def get_all_context_sentences(self) -> list[str]:
        """Get all context sentences for training."""
        sentences = []
        for entry in self.entries:
            sentences.extend(entry.context_sentences)
        return sentences

    def get_training_corpus(self, agent_name: Optional[str] = None,
                            domain: Optional[VocabDomain] = None,
                            include_definitions: bool = True,
                            include_sentences: bool = True) -> list[str]:
        """Generate comprehensive training corpus."""
        entries = self.entries
        if agent_name:
            entries = self.get_entries_by_agent(agent_name)
        if domain:
            entries = [e for e in entries if e.domain == domain]

        corpus = []
        for entry in entries:
            # Term itself
            corpus.append(entry.term)

            # Aliases
            corpus.extend(entry.aliases)

            # Abbreviation
            if entry.abbreviation:
                corpus.append(entry.abbreviation)
                corpus.append(f"{entry.term} ({entry.abbreviation})")

            # Definition
            if include_definitions:
                corpus.append(entry.definition)

            # Context sentences
            if include_sentences:
                corpus.extend(entry.context_sentences)

            # Related terms
            corpus.extend(entry.related_terms)

        return corpus

    def generate_training_file(self, output_path: str,
                               agent_name: Optional[str] = None,
                               domain: Optional[VocabDomain] = None) -> int:
        """Write training corpus to file. Returns line count."""
        corpus = self.get_training_corpus(agent_name=agent_name, domain=domain)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            for line in corpus:
                f.write(line.strip() + "\n")

        return len(corpus)

    def export_vocabulary_json(self, output_path: str,
                               agent_name: Optional[str] = None) -> dict:
        """Export vocabulary as structured JSON."""
        entries = self.entries
        if agent_name:
            entries = self.get_entries_by_agent(agent_name)

        data = {
            "meta": {
                "total_entries": len(entries),
                "domains": list(set(e.domain.value for e in entries)),
                "agent_filter": agent_name,
            },
            "entries": [
                {
                    "term": e.term,
                    "domain": e.domain.value,
                    "definition": e.definition,
                    "abbreviation": e.abbreviation,
                    "aliases": e.aliases,
                    "context_sentences": e.context_sentences,
                    "related_terms": e.related_terms,
                    "agent_relevance": e.agent_relevance,
                    "weight": e.weight,
                    "fingerprint": e.fingerprint,
                }
                for e in entries
            ],
        }

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return data["meta"]

    def get_abbreviation_map(self) -> dict[str, str]:
        """Get mapping of abbreviations to full terms."""
        mapping = {}
        for entry in self.entries:
            if entry.abbreviation:
                mapping[entry.abbreviation] = entry.term
                mapping[entry.term] = entry.abbreviation
        return mapping

    def get_statistics(self) -> dict:
        """Get corpus statistics."""
        domain_counts = {}
        agent_counts = {}

        for entry in self.entries:
            domain_counts[entry.domain.value] = domain_counts.get(entry.domain.value, 0) + 1
            for agent in entry.agent_relevance:
                agent_counts[agent] = agent_counts.get(agent, 0) + 1

        return {
            "total_entries": len(self.entries),
            "total_unique_terms": len(set(e.term for e in self.entries)),
            "total_context_sentences": sum(len(e.context_sentences) for e in self.entries),
            "total_aliases": sum(len(e.aliases) for e in self.entries),
            "domain_distribution": domain_counts,
            "agent_relevance_distribution": agent_counts,
            "abbreviation_count": sum(1 for e in self.entries if e.abbreviation),
        }
