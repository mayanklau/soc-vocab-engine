"""
SOC Vocabulary Engine - General Helpers
Text processing, validation, and miscellaneous utility functions.
"""

import re
import time
import functools
from collections import Counter
from typing import Any, Callable, Optional

import structlog

logger = structlog.get_logger(__name__)


def timer(func: Callable) -> Callable:
    """Decorator that measures and logs function execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(
            "function_timed",
            function=func.__qualname__,
            duration_seconds=round(elapsed, 3),
        )
        return result
    return wrapper


def normalize_text(text: str) -> str:
    """Normalize text for consistent corpus processing."""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    text = re.sub(r'["""]', '"', text)
    text = re.sub(r"[''']", "'", text)
    text = re.sub(r'—|–', '-', text)
    text = re.sub(r'…', '...', text)
    return text


def deduplicate_preserve_order(items: list[str]) -> list[str]:
    """Remove duplicates from a list while preserving order."""
    seen: set[str] = set()
    result = []
    for item in items:
        normalized = item.strip().lower()
        if normalized not in seen:
            seen.add(normalized)
            result.append(item.strip())
    return result


def chunk_list(lst: list, chunk_size: int) -> list[list]:
    """Split a list into chunks of specified size."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def flatten_list(nested: list[list]) -> list:
    """Flatten a list of lists into a single list."""
    return [item for sublist in nested for item in sublist]


def compute_text_statistics(texts: list[str]) -> dict:
    """Compute statistics over a corpus of text strings."""
    if not texts:
        return {
            "count": 0, "avg_length": 0, "min_length": 0,
            "max_length": 0, "avg_word_count": 0,
            "unique_words": 0, "total_words": 0,
        }

    lengths = [len(t) for t in texts]
    word_counts = [len(t.split()) for t in texts]
    all_words = [w.lower() for t in texts for w in t.split()]

    return {
        "count": len(texts),
        "avg_length": round(sum(lengths) / len(lengths), 1),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "avg_word_count": round(sum(word_counts) / len(word_counts), 1),
        "unique_words": len(set(all_words)),
        "total_words": len(all_words),
        "vocabulary_richness": round(len(set(all_words)) / max(len(all_words), 1), 4),
    }


def compute_token_frequency(tokens: list[str], top_n: int = 50) -> list[tuple[str, int]]:
    """Compute token frequency distribution, returning top N tokens."""
    counter = Counter(tokens)
    return counter.most_common(top_n)


def validate_ioc(ioc_value: str, ioc_type: Optional[str] = None) -> dict:
    """
    Validate an Indicator of Compromise value and auto-detect its type.
    Returns dict with type, value, is_valid, and details.
    """
    patterns = {
        "ipv4": re.compile(
            r'^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}'
            r'(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$'
        ),
        "md5": re.compile(r'^[a-fA-F0-9]{32}$'),
        "sha1": re.compile(r'^[a-fA-F0-9]{40}$'),
        "sha256": re.compile(r'^[a-fA-F0-9]{64}$'),
        "cve": re.compile(r'^CVE-\d{4}-\d{4,}$'),
        "domain": re.compile(
            r'^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$'
        ),
        "email": re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'),
        "url": re.compile(r'^https?://[^\s<>"{}|\\^`\[\]]+$'),
        "mitre_technique": re.compile(r'^T\d{4}(?:\.\d{3})?$'),
    }

    detected_type = ioc_type
    is_valid = False

    if ioc_type and ioc_type in patterns:
        is_valid = bool(patterns[ioc_type].match(ioc_value))
    else:
        for ptype, pattern in patterns.items():
            if pattern.match(ioc_value):
                detected_type = ptype
                is_valid = True
                break

    return {
        "value": ioc_value,
        "type": detected_type or "unknown",
        "is_valid": is_valid,
        "provided_type": ioc_type,
    }


def sanitize_filename(name: str) -> str:
    """Sanitize a string for safe use as a filename."""
    name = re.sub(r'[<>:"/\\|?*]', '_', name)
    name = re.sub(r'[\x00-\x1f]', '', name)
    name = re.sub(r'_+', '_', name).strip('_. ')
    return name[:200] if name else "unnamed"


def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """Truncate text to max_length, adding suffix if truncated."""
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def merge_dicts_deep(base: dict, override: dict) -> dict:
    """Deep merge two dictionaries. Override values take precedence."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts_deep(result[key], value)
        else:
            result[key] = value
    return result


def batch_process(
    items: list,
    process_fn: Callable,
    batch_size: int = 100,
    desc: str = "Processing",
) -> list:
    """Process items in batches with logging."""
    results = []
    total = len(items)
    for i in range(0, total, batch_size):
        batch = items[i:i + batch_size]
        batch_results = process_fn(batch)
        results.extend(batch_results)
        processed = min(i + batch_size, total)
        logger.debug(f"{desc}", progress=f"{processed}/{total}")
    return results


def extract_abbreviations(text: str) -> list[tuple[str, str]]:
    """
    Extract abbreviations and their expansions from text.
    Matches patterns like 'Security Operations Center (SOC)'.
    """
    pattern = re.compile(r'([A-Z][a-zA-Z\s]+?)\s*\(([A-Z]{2,})\)')
    matches = pattern.findall(text)
    return [(abbr.strip(), expansion.strip()) for expansion, abbr in matches]


def calculate_overlap(set_a: set, set_b: set) -> dict:
    """Calculate overlap metrics between two sets."""
    intersection = set_a & set_b
    union = set_a | set_b
    return {
        "size_a": len(set_a),
        "size_b": len(set_b),
        "intersection": len(intersection),
        "union": len(union),
        "jaccard_similarity": round(len(intersection) / max(len(union), 1), 4),
        "overlap_with_a": round(len(intersection) / max(len(set_a), 1), 4),
        "overlap_with_b": round(len(intersection) / max(len(set_b), 1), 4),
    }
