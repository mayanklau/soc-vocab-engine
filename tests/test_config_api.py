"""
Tests for EngineSettings configuration and API endpoints.
"""

import pytest
from pathlib import Path

from src.core.config import EngineSettings, get_settings


class TestEngineSettings:
    """Tests for the configuration system."""

    def test_default_settings(self):
        """Should load default settings."""
        settings = EngineSettings()
        assert settings is not None

    def test_get_settings_singleton(self):
        """get_settings should return consistent instance."""
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2


class TestAPIModels:
    """Tests for API Pydantic models (import validation)."""

    def test_import_api_service(self):
        """Should import API service without errors."""
        from src.api.service import create_app
        app = create_app()
        assert app is not None

    def test_api_has_routes(self):
        """App should have registered routes."""
        from src.api.service import create_app
        app = create_app()
        routes = [r.path for r in app.routes]
        assert len(routes) > 0
