"""
Security-Specific Tokenizer.

Custom pre-processing pipeline that recognizes and normalizes
security-specific patterns: IP addresses, hashes, CVEs, MITRE IDs,
file paths, registry keys, domains, URLs, etc.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class SecurityToken:
    """A token with security-specific metadata."""
    text: str
    token_type: str  # "ioc", "cve", "mitre", "path", "hash", "text", etc.
    original: str
    start: int
    end: int
    normalized: Optional[str] = None


class SecurityPreTokenizer:
    """
    Pre-tokenization pipeline specialized for cybersecurity text.
    Recognizes and normalizes IOCs, CVEs, MITRE ATT&CK IDs, file paths,
    registry keys, and other security-specific patterns before tokenizer training.
    """

    # Compiled patterns for efficiency
    PATTERNS = {
        "ipv4": re.compile(
            r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}'
            r'(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
        ),
        "ipv6": re.compile(
            r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b|'
            r'\b(?:[0-9a-fA-F]{1,4}:){1,7}:\b|'
            r'\b::(?:[0-9a-fA-F]{1,4}:){0,5}[0-9a-fA-F]{1,4}\b'
        ),
        "md5": re.compile(r'\b[0-9a-fA-F]{32}\b'),
        "sha1": re.compile(r'\b[0-9a-fA-F]{40}\b'),
        "sha256": re.compile(r'\b[0-9a-fA-F]{64}\b'),
        "cve": re.compile(r'\bCVE-\d{4}-\d{4,7}\b', re.IGNORECASE),
        "cwe": re.compile(r'\bCWE-\d{1,4}\b', re.IGNORECASE),
        "mitre_technique": re.compile(r'\bT\d{4}(?:\.\d{3})?\b'),
        "mitre_tactic": re.compile(r'\bTA\d{4}\b'),
        "mitre_software": re.compile(r'\bS\d{4}\b'),
        "mitre_group": re.compile(r'\bG\d{4}\b'),
        "domain": re.compile(
            r'\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+(?:com|net|org|io|gov|edu|mil|'
            r'info|biz|co|us|uk|de|fr|ru|cn|jp|kr|br|au|in|onion|xyz|top|club)\b'
        ),
        "url": re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+'),
        "email": re.compile(r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b'),
        "windows_path": re.compile(r'[A-Z]:\\(?:[^\\/:*?"<>|\r\n]+\\)*[^\\/:*?"<>|\r\n]*'),
        "unix_path": re.compile(r'(?:/[a-zA-Z0-9._-]+){2,}'),
        "registry_key": re.compile(
            r'\b(?:HKEY_LOCAL_MACHINE|HKLM|HKEY_CURRENT_USER|HKCU|HKEY_CLASSES_ROOT|HKCR)'
            r'\\[^\s]+'
        ),
        "mac_address": re.compile(r'\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b'),
        "port": re.compile(r'\b(?:port|PORT)\s*(?::|\s)\s*\d{1,5}\b'),
        "event_id": re.compile(r'\b(?:Event\s*ID|EventID|event_id)\s*[:=]?\s*\d{1,5}\b', re.IGNORECASE),
        "severity": re.compile(r'\b(?:critical|high|medium|low|informational|info)\b', re.IGNORECASE),
        "base64": re.compile(r'\b(?:[A-Za-z0-9+/]{4}){4,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?\b'),
        "hex_string": re.compile(r'\b0x[0-9a-fA-F]{4,}\b'),
    }

    # Token type to special token mapping
    TOKEN_MAP = {
        "ipv4": "[IP_ADDR]",
        "ipv6": "[IP_ADDR]",
        "md5": "[HASH_MD5]",
        "sha1": "[HASH_SHA1]",
        "sha256": "[HASH_SHA256]",
        "cve": "[CVE_ID]",
        "mitre_technique": "[MITRE_TECHNIQUE]",
        "mitre_tactic": "[MITRE_TACTIC]",
        "domain": "[DOMAIN]",
        "url": "[URL]",
        "email": "[EMAIL]",
        "windows_path": "[FILE_PATH]",
        "unix_path": "[FILE_PATH]",
        "registry_key": "[REGISTRY_KEY]",
        "mac_address": "[MAC_ADDR]",
        "event_id": "[EVENT_ID]",
    }

    def __init__(self, normalize_iocs: bool = True, preserve_original: bool = True):
        self.normalize_iocs = normalize_iocs
        self.preserve_original = preserve_original

    def tokenize(self, text: str) -> list[SecurityToken]:
        """Tokenize text with security-aware pattern recognition."""
        tokens = []
        remaining = text
        offset = 0

        # Extract security patterns first
        found_spans = []
        for pattern_name, pattern in self.PATTERNS.items():
            for match in pattern.finditer(text):
                found_spans.append((match.start(), match.end(), pattern_name, match.group()))

        # Sort by position, longest match first for overlaps
        found_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))

        # Remove overlapping spans (keep first/longest)
        filtered_spans = []
        last_end = 0
        for start, end, ptype, matched in found_spans:
            if start >= last_end:
                filtered_spans.append((start, end, ptype, matched))
                last_end = end

        # Build token list
        pos = 0
        for start, end, ptype, matched in filtered_spans:
            # Text before this pattern
            if start > pos:
                text_chunk = text[pos:start].strip()
                if text_chunk:
                    tokens.append(SecurityToken(
                        text=text_chunk, token_type="text",
                        original=text_chunk, start=pos, end=start,
                    ))

            # The security pattern itself
            normalized = self.TOKEN_MAP.get(ptype, matched) if self.normalize_iocs else matched
            tokens.append(SecurityToken(
                text=normalized if self.normalize_iocs else matched,
                token_type=ptype,
                original=matched,
                start=start, end=end,
                normalized=normalized,
            ))
            pos = end

        # Remaining text
        if pos < len(text):
            text_chunk = text[pos:].strip()
            if text_chunk:
                tokens.append(SecurityToken(
                    text=text_chunk, token_type="text",
                    original=text_chunk, start=pos, end=len(text),
                ))

        return tokens

    def normalize_text(self, text: str) -> str:
        """Normalize security patterns in text for tokenizer training."""
        result = text
        for pattern_name, pattern in self.PATTERNS.items():
            if pattern_name in self.TOKEN_MAP:
                replacement = self.TOKEN_MAP[pattern_name]
                result = pattern.sub(replacement, result)
        return result

    def extract_iocs(self, text: str) -> dict[str, list[str]]:
        """Extract all IOCs from text, categorized by type."""
        iocs: dict[str, list[str]] = {}
        for pattern_name, pattern in self.PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                iocs[pattern_name] = list(set(matches))
        return iocs

    def preprocess_corpus(self, corpus: list[str],
                          normalize: bool = True) -> list[str]:
        """Preprocess an entire corpus for tokenizer training."""
        processed = []
        for line in corpus:
            if normalize:
                processed.append(self.normalize_text(line))
            else:
                processed.append(line)
        return processed
