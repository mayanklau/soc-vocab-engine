"""
Tests for utility modules: file_utils, helpers, and logging.
"""

import json
import pytest
from pathlib import Path

from src.utils.file_utils import (
    ensure_directory,
    safe_write_json,
    safe_read_json,
    safe_write_text,
    safe_read_lines,
    file_checksum,
    get_file_metadata,
    write_compressed,
    read_compressed,
    cleanup_temp_files,
    list_files_by_extension,
    export_manifest,
)
from src.utils.helpers import (
    normalize_text,
    deduplicate_preserve_order,
    chunk_list,
    flatten_list,
    compute_text_statistics,
    compute_token_frequency,
    validate_ioc,
    sanitize_filename,
    truncate_text,
    merge_dicts_deep,
    extract_abbreviations,
    calculate_overlap,
)
from src.utils.logging import setup_logging, get_logger, SecurityEventLogger


class TestFileUtils:
    """Tests for file utility functions."""

    def test_ensure_directory(self, tmp_dir):
        new_dir = tmp_dir / "sub" / "deep"
        result = ensure_directory(new_dir)
        assert result.exists()
        assert result.is_dir()

    def test_safe_write_read_json(self, tmp_dir):
        data = {"key": "value", "nested": {"a": 1}}
        path = tmp_dir / "test.json"
        safe_write_json(data, path)
        loaded = safe_read_json(path)
        assert loaded == data

    def test_safe_read_json_not_found(self, tmp_dir):
        with pytest.raises(FileNotFoundError):
            safe_read_json(tmp_dir / "nonexistent.json")

    def test_safe_write_read_text(self, tmp_dir):
        lines = ["line one", "line two", "line three"]
        path = tmp_dir / "test.txt"
        safe_write_text(lines, path)
        loaded = safe_read_lines(path)
        assert loaded == lines

    def test_file_checksum(self, tmp_dir):
        path = tmp_dir / "checksum.txt"
        path.write_text("hello world")
        sha = file_checksum(path, "sha256")
        assert isinstance(sha, str)
        assert len(sha) == 64

    def test_get_file_metadata(self, tmp_dir):
        path = tmp_dir / "meta.txt"
        path.write_text("test content")
        meta = get_file_metadata(path)
        assert meta["name"] == "meta.txt"
        assert meta["size_bytes"] > 0
        assert "checksum_sha256" in meta

    def test_write_read_compressed(self, tmp_dir):
        data = "compressed text data " * 100
        path = write_compressed(data, tmp_dir / "data.txt.gz")
        loaded = read_compressed(path)
        assert loaded == data

    def test_list_files_by_extension(self, tmp_dir):
        (tmp_dir / "a.txt").write_text("a")
        (tmp_dir / "b.txt").write_text("b")
        (tmp_dir / "c.json").write_text("{}")
        txt_files = list_files_by_extension(tmp_dir, ".txt")
        assert len(txt_files) == 2

    def test_export_manifest(self, tmp_dir):
        f1 = tmp_dir / "file1.txt"
        f2 = tmp_dir / "file2.json"
        f1.write_text("content1")
        f2.write_text('{"key": "val"}')
        manifest_path = export_manifest(tmp_dir, "test_project", "1.0.0", [f1, f2])
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["total_files"] == 2

    def test_cleanup_temp_files(self, tmp_dir):
        # No temp files to clean
        removed = cleanup_temp_files(tmp_dir)
        assert removed == 0


class TestHelpers:
    """Tests for helper functions."""

    def test_normalize_text(self):
        assert normalize_text("  hello   world  ") == "hello world"
        assert normalize_text("smart\u201cquotes\u201d") == 'smart"quotes"'
        assert normalize_text("em\u2014dash") == "em-dash"

    def test_deduplicate_preserve_order(self):
        items = ["Apple", "banana", "APPLE", "Cherry", "banana"]
        result = deduplicate_preserve_order(items)
        assert result == ["Apple", "banana", "Cherry"]

    def test_chunk_list(self):
        items = list(range(10))
        chunks = chunk_list(items, 3)
        assert len(chunks) == 4
        assert chunks[0] == [0, 1, 2]
        assert chunks[-1] == [9]

    def test_flatten_list(self):
        nested = [[1, 2], [3, 4], [5]]
        assert flatten_list(nested) == [1, 2, 3, 4, 5]

    def test_compute_text_statistics(self, sample_corpus_lines):
        stats = compute_text_statistics(sample_corpus_lines)
        assert stats["count"] == len(sample_corpus_lines)
        assert stats["avg_length"] > 0
        assert stats["unique_words"] > 0
        assert stats["vocabulary_richness"] > 0

    def test_compute_text_statistics_empty(self):
        stats = compute_text_statistics([])
        assert stats["count"] == 0

    def test_compute_token_frequency(self):
        tokens = ["the", "the", "alert", "siem", "the", "alert"]
        freq = compute_token_frequency(tokens, top_n=2)
        assert freq[0] == ("the", 3)
        assert freq[1] == ("alert", 2)

    def test_validate_ioc_ipv4(self):
        result = validate_ioc("192.168.1.100")
        assert result["is_valid"]
        assert result["type"] == "ipv4"

    def test_validate_ioc_cve(self):
        result = validate_ioc("CVE-2024-3400")
        assert result["is_valid"]
        assert result["type"] == "cve"

    def test_validate_ioc_md5(self):
        result = validate_ioc("d41d8cd98f00b204e9800998ecf8427e")
        assert result["is_valid"]
        assert result["type"] == "md5"

    def test_validate_ioc_invalid(self):
        result = validate_ioc("not_an_ioc")
        assert not result["is_valid"]

    def test_sanitize_filename(self):
        assert sanitize_filename('test<>:"/file') == "test_file"
        assert sanitize_filename("normal_name") == "normal_name"

    def test_truncate_text(self):
        short = "hello"
        assert truncate_text(short, 20) == "hello"
        long_text = "a" * 300
        truncated = truncate_text(long_text, 100)
        assert len(truncated) == 100
        assert truncated.endswith("...")

    def test_merge_dicts_deep(self):
        base = {"a": 1, "b": {"c": 2, "d": 3}}
        override = {"b": {"c": 99, "e": 5}, "f": 6}
        result = merge_dicts_deep(base, override)
        assert result["a"] == 1
        assert result["b"]["c"] == 99
        assert result["b"]["d"] == 3
        assert result["b"]["e"] == 5
        assert result["f"] == 6

    def test_extract_abbreviations(self):
        text = "Security Operations Center (SOC) uses Security Information and Event Management (SIEM)"
        abbrs = extract_abbreviations(text)
        assert ("SOC", "Security Operations Center") in abbrs
        assert ("SIEM", "Security Information and Event Management") in abbrs

    def test_calculate_overlap(self):
        a = {"alert", "incident", "SIEM", "EDR"}
        b = {"alert", "SIEM", "firewall", "IDS"}
        result = calculate_overlap(a, b)
        assert result["intersection"] == 2
        assert result["union"] == 6
        assert result["jaccard_similarity"] == round(2 / 6, 4)


class TestLogging:
    """Tests for logging utilities."""

    def test_setup_logging(self):
        """Should configure logging without errors."""
        setup_logging(level="WARNING")

    def test_get_logger(self):
        """Should return a logger instance."""
        log = get_logger("test_module")
        assert log is not None

    def test_security_event_logger(self):
        """SecurityEventLogger should log without errors."""
        sec_logger = SecurityEventLogger("test_component")
        sec_logger.log_corpus_generation("mitre_attack", 100)
        sec_logger.log_tokenizer_training("bpe", 50000, 10000, 5.2)
        sec_logger.log_evaluation("test_tok", 0.02, 0.95, "GOOD")
        sec_logger.log_ioc_detected("ipv4", "10.0.0.1", "test")
        sec_logger.log_agent_vocab_update("detection", 40000)
        sec_logger.log_error("test_error", "Test error message")
