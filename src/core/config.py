"""
Core configuration management for SOC Vocabulary Engine.
Supports YAML config files, environment variable overrides, and runtime updates.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class TokenizerConfig(BaseModel):
    vocab_size: int = 52000
    min_frequency: int = 2
    special_tokens: list[str] = Field(default_factory=list)
    show_progress: bool = True
    limit_alphabet: int = 1000
    shrinking_factor: float = 0.75


class AgentProfile(BaseModel):
    name: str
    vocab_boost_weight: float = 1.0
    domains: list[str] = Field(default_factory=list)


class CorpusConfig(BaseModel):
    min_sentence_length: int = 5
    max_sentence_length: int = 512
    deduplication: bool = True
    lowercase_ratio: float = 0.3
    augmentation_enabled: bool = True
    synonym_replacement: bool = True
    abbreviation_expansion: bool = True
    case_variation: bool = True


class EvaluationConfig(BaseModel):
    coverage_threshold: float = 0.95
    oov_rate_threshold: float = 0.02
    domain_coverage_min: float = 0.90
    benchmark_datasets: list[str] = Field(
        default_factory=lambda: ["mitre_attack", "cve_descriptions", "soc_alerts", "incident_reports"]
    )


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8600
    workers: int = 4
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    rate_limit_rpm: int = 120
    rate_limit_burst: int = 20


class RedisConfig(BaseModel):
    enabled: bool = False
    host: str = "localhost"
    port: int = 6379
    db: int = 0


class MetricsConfig(BaseModel):
    enabled: bool = True
    port: int = 9600


class EngineSettings(BaseSettings):
    """Root configuration for the SOC Vocabulary Engine."""

    engine_name: str = "SOC Vocabulary Engine"
    version: str = "1.0.0"
    log_level: str = "INFO"
    data_dir: str = "./data"
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600

    tokenizers: dict[str, TokenizerConfig] = Field(default_factory=dict)
    agents: dict[str, AgentProfile] = Field(default_factory=dict)
    chatbot: AgentProfile = Field(default_factory=lambda: AgentProfile(name="SOC Chatbot"))
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)

    model_config = {"env_prefix": "SOC_VOCAB_", "case_sensitive": False}


def load_config(config_path: Optional[str] = None) -> EngineSettings:
    """Load configuration from YAML file with environment variable overrides."""
    if config_path is None:
        config_path = os.environ.get(
            "SOC_VOCAB_CONFIG", str(Path(__file__).parent.parent.parent / "configs" / "engine_config.yaml")
        )

    config_data: dict[str, Any] = {}
    config_file = Path(config_path)

    if config_file.exists():
        with open(config_file) as f:
            raw = yaml.safe_load(f) or {}

        # Map YAML structure to settings
        engine_block = raw.get("engine", {})
        config_data["engine_name"] = engine_block.get("name", "SOC Vocabulary Engine")
        config_data["version"] = engine_block.get("version", "1.0.0")
        config_data["log_level"] = engine_block.get("log_level", "INFO")
        config_data["data_dir"] = engine_block.get("data_dir", "./data")
        config_data["cache_enabled"] = engine_block.get("cache_enabled", True)
        config_data["cache_ttl_seconds"] = engine_block.get("cache_ttl_seconds", 3600)

        # Tokenizers
        if "tokenizers" in raw:
            config_data["tokenizers"] = {
                k: TokenizerConfig(**v) for k, v in raw["tokenizers"].items()
            }

        # Agents
        if "agents" in raw:
            config_data["agents"] = {
                k: AgentProfile(**v) for k, v in raw["agents"].items()
            }

        # Chatbot
        if "chatbot" in raw:
            config_data["chatbot"] = AgentProfile(**raw["chatbot"])

        # Other sections
        if "corpus" in raw:
            c = raw["corpus"]
            aug = c.pop("augmentation", {})
            config_data["corpus"] = CorpusConfig(
                augmentation_enabled=aug.get("enabled", True),
                synonym_replacement=aug.get("synonym_replacement", True),
                abbreviation_expansion=aug.get("abbreviation_expansion", True),
                case_variation=aug.get("case_variation", True),
                **c,
            )

        if "evaluation" in raw:
            config_data["evaluation"] = EvaluationConfig(**raw["evaluation"])

        if "api" in raw:
            api_raw = raw["api"]
            rl = api_raw.pop("rate_limit", {})
            config_data["api"] = APIConfig(
                rate_limit_rpm=rl.get("requests_per_minute", 120),
                rate_limit_burst=rl.get("burst", 20),
                **api_raw,
            )

        if "redis" in raw:
            config_data["redis"] = RedisConfig(**raw["redis"])

        if "metrics" in raw:
            config_data["metrics"] = MetricsConfig(**raw["metrics"])

    return EngineSettings(**config_data)


# Global singleton
_config: Optional[EngineSettings] = None


def get_config(config_path: Optional[str] = None) -> EngineSettings:
    """Get or create global configuration singleton."""
    global _config
    if _config is None:
        _config = load_config(config_path)
    return _config


def reset_config() -> None:
    """Reset global configuration (for testing)."""
    global _config
    _config = None
