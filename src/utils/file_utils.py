"""
SOC Vocabulary Engine - File Utilities
File I/O helpers, path management, and data serialization utilities.
"""

import gzip
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

import structlog

logger = structlog.get_logger(__name__)


def ensure_directory(path: Union[str, Path]) -> Path:
    """Create directory if it does not exist. Returns the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_write_json(data: Any, path: Union[str, Path], indent: int = 2) -> Path:
    """
    Atomically write JSON data to file using a temp file + rename.
    Prevents partial writes on crash.
    """
    path = Path(path)
    ensure_directory(path.parent)
    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=path.parent, suffix=".tmp", prefix=".write_"
    )
    try:
        with open(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent, default=str, ensure_ascii=False)
        Path(tmp_path).replace(path)
        logger.debug("json_written", path=str(path), size=path.stat().st_size)
        return path
    except Exception:
        Path(tmp_path).unlink(missing_ok=True)
        raise


def safe_read_json(path: Union[str, Path]) -> Any:
    """Read and parse a JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_write_text(
    lines: list[str], path: Union[str, Path], encoding: str = "utf-8"
) -> Path:
    """Atomically write text lines to file."""
    path = Path(path)
    ensure_directory(path.parent)
    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=path.parent, suffix=".tmp", prefix=".write_"
    )
    try:
        with open(tmp_fd, "w", encoding=encoding) as f:
            for line in lines:
                f.write(line.strip() + "\n")
        Path(tmp_path).replace(path)
        return path
    except Exception:
        Path(tmp_path).unlink(missing_ok=True)
        raise


def safe_read_lines(path: Union[str, Path], encoding: str = "utf-8") -> list[str]:
    """Read text file and return non-empty stripped lines."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")
    with open(path, "r", encoding=encoding) as f:
        return [line.strip() for line in f if line.strip()]


def write_compressed(data: str, path: Union[str, Path]) -> Path:
    """Write gzip-compressed text file."""
    path = Path(path)
    if not str(path).endswith(".gz"):
        path = Path(str(path) + ".gz")
    ensure_directory(path.parent)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(data)
    return path


def read_compressed(path: Union[str, Path]) -> str:
    """Read gzip-compressed text file."""
    path = Path(path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return f.read()


def file_checksum(path: Union[str, Path], algorithm: str = "sha256") -> str:
    """Compute file checksum."""
    path = Path(path)
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def get_file_metadata(path: Union[str, Path]) -> dict:
    """Get file metadata including size, timestamps, and checksum."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    stat = path.stat()
    return {
        "path": str(path.absolute()),
        "name": path.name,
        "extension": path.suffix,
        "size_bytes": stat.st_size,
        "size_human": _human_readable_size(stat.st_size),
        "created": datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).isoformat(),
        "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "checksum_sha256": file_checksum(path, "sha256"),
    }


def _human_readable_size(size_bytes: int) -> str:
    """Convert bytes to human-readable string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def cleanup_temp_files(directory: Union[str, Path], max_age_hours: int = 24) -> int:
    """Remove temporary files older than max_age_hours. Returns count removed."""
    directory = Path(directory)
    if not directory.exists():
        return 0

    removed = 0
    now = datetime.now(tz=timezone.utc)
    for tmp_file in directory.glob(".write_*.tmp"):
        mtime = datetime.fromtimestamp(tmp_file.stat().st_mtime, tz=timezone.utc)
        age_hours = (now - mtime).total_seconds() / 3600
        if age_hours > max_age_hours:
            tmp_file.unlink()
            removed += 1

    if removed:
        logger.info("temp_files_cleaned", directory=str(directory), removed=removed)
    return removed


def create_timestamped_backup(path: Union[str, Path]) -> Optional[Path]:
    """Create a timestamped backup of a file before overwriting."""
    path = Path(path)
    if not path.exists():
        return None
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_name = f"{path.stem}.backup_{timestamp}{path.suffix}"
    backup_path = path.parent / backup_name
    shutil.copy2(path, backup_path)
    logger.debug("backup_created", original=str(path), backup=str(backup_path))
    return backup_path


def list_files_by_extension(
    directory: Union[str, Path], extension: str, recursive: bool = False
) -> list[Path]:
    """List files with a given extension in a directory."""
    directory = Path(directory)
    if not directory.exists():
        return []
    ext = extension if extension.startswith(".") else f".{extension}"
    pattern = f"**/*{ext}" if recursive else f"*{ext}"
    return sorted(directory.glob(pattern))


def export_manifest(
    output_dir: Union[str, Path],
    project_name: str,
    version: str,
    files: list[Path],
) -> Path:
    """Generate a manifest file documenting all exported artifacts."""
    output_dir = Path(output_dir)
    manifest = {
        "project": project_name,
        "version": version,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "total_files": len(files),
        "files": [],
    }
    for fp in files:
        if fp.exists():
            manifest["files"].append({
                "path": str(fp.relative_to(output_dir)) if fp.is_relative_to(output_dir) else str(fp),
                "size_bytes": fp.stat().st_size,
                "checksum": file_checksum(fp),
            })
    manifest_path = output_dir / "manifest.json"
    safe_write_json(manifest, manifest_path)
    return manifest_path
