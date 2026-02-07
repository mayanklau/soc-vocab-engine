"""
SOC Vocabulary Engine - Logging Utilities
Structured logging configuration with security-aware formatters.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import structlog


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    json_format: bool = False,
) -> None:
    """
    Configure structured logging for the SOC Vocabulary Engine.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path for log output
        json_format: If True, output JSON-formatted logs
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
        structlog.processors.TimeStamper(fmt="iso"),
    ]

    if json_format:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(
            colors=sys.stdout.isatty(),
            pad_event=40,
        ))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    if root_logger.handlers:
        root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path))
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.BoundLogger:
    """Get a structured logger instance."""
    return structlog.get_logger(name)


class SecurityEventLogger:
    """
    Specialized logger for security-relevant events during
    vocabulary processing and tokenizer operations.
    """

    def __init__(self, component: str):
        self.logger = structlog.get_logger(f"security.{component}")
        self.component = component

    def log_corpus_generation(self, domain: str, entry_count: int, **kwargs) -> None:
        """Log corpus generation events."""
        self.logger.info(
            "corpus_generated",
            component=self.component,
            domain=domain,
            entry_count=entry_count,
            **kwargs,
        )

    def log_tokenizer_training(
        self,
        tokenizer_type: str,
        vocab_size: int,
        training_samples: int,
        duration_seconds: float,
        **kwargs,
    ) -> None:
        """Log tokenizer training events."""
        self.logger.info(
            "tokenizer_trained",
            component=self.component,
            tokenizer_type=tokenizer_type,
            vocab_size=vocab_size,
            training_samples=training_samples,
            duration_seconds=round(duration_seconds, 2),
            **kwargs,
        )

    def log_evaluation(
        self,
        tokenizer_name: str,
        oov_rate: float,
        coverage: float,
        quality: str,
        **kwargs,
    ) -> None:
        """Log evaluation results."""
        self.logger.info(
            "evaluation_complete",
            component=self.component,
            tokenizer_name=tokenizer_name,
            oov_rate=round(oov_rate, 4),
            coverage=round(coverage, 4),
            quality=quality,
            **kwargs,
        )

    def log_ioc_detected(self, ioc_type: str, ioc_value: str, source: str, **kwargs) -> None:
        """Log IOC detection during tokenization."""
        self.logger.info(
            "ioc_detected",
            component=self.component,
            ioc_type=ioc_type,
            ioc_value=ioc_value,
            source=source,
            **kwargs,
        )

    def log_agent_vocab_update(self, agent_name: str, vocab_size: int, **kwargs) -> None:
        """Log agent vocabulary updates."""
        self.logger.info(
            "agent_vocab_updated",
            component=self.component,
            agent_name=agent_name,
            vocab_size=vocab_size,
            **kwargs,
        )

    def log_error(self, error_type: str, message: str, **kwargs) -> None:
        """Log error events."""
        self.logger.error(
            "error_occurred",
            component=self.component,
            error_type=error_type,
            message=message,
            **kwargs,
        )
