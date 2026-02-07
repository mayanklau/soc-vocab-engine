"""
SOC Vocabulary Engine - Test Configuration
Shared fixtures and test utilities.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ.setdefault("SOC_VOCAB_ENGINE__LOG_LEVEL", "WARNING")


@pytest.fixture
def tmp_dir():
    """Provide a temporary directory that is cleaned up after the test."""
    with tempfile.TemporaryDirectory(prefix="soc_vocab_test_") as d:
        yield Path(d)


@pytest.fixture
def sample_corpus_lines():
    """Provide sample corpus lines for testing."""
    return [
        "The SIEM detected a brute force attack on the domain controller.",
        "EDR agent flagged suspicious PowerShell execution on endpoint WS-PC-042.",
        "Threat intelligence indicates APT29 is targeting government organizations.",
        "CVE-2024-3400 has a CVSS score of 10.0 and affects Palo Alto PAN-OS.",
        "The SOC analyst escalated the incident to Tier 2 for investigation.",
        "MITRE ATT&CK technique T1059.001 involves PowerShell command execution.",
        "Network traffic analysis revealed C2 beaconing to 198.51.100.23 on port 443.",
        "The firewall blocked inbound traffic from 203.0.113.42 matching known IOC.",
        "Ransomware encrypted files using AES-256 with RSA key wrapping.",
        "SOAR playbook automatically isolated the compromised host and disabled the user.",
    ]


@pytest.fixture
def sample_iocs():
    """Provide sample IOCs for testing."""
    return {
        "ipv4": ["10.0.0.1", "192.168.1.100", "203.0.113.42"],
        "md5": ["d41d8cd98f00b204e9800998ecf8427e"],
        "sha256": ["e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"],
        "cve": ["CVE-2024-3400", "CVE-2021-44228"],
        "mitre": ["T1059", "T1059.001", "T1566.001"],
        "domain": ["malicious-domain.evil.com", "c2-server.bad.net"],
    }
