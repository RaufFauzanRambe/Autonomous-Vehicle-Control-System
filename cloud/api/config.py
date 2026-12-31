"""Runtime settings for the AVCS Cloud API service.

Settings are assembled from, in order of increasing precedence:

1. Built-in demo defaults (local development without any configuration).
2. ``cloud_config.yaml`` at the repository (``cloud/``) root — the same file
   that drives the data-pipeline services.
3. ``AVCS_*`` environment variables (see ``.env.example``); secrets are only
   ever injected through the environment, never stored in the YAML file.

The loader is cached with :func:`functools.lru_cache`, so every caller in the
process shares a single immutable :class:`Settings` instance.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

# Demo defaults applied when the matching environment variable is absent.
# Production deployments always inject real values via AVCS_API_KEY and
# AVCS_JWT_SECRET (see .env.example).
DEMO_API_KEY = "avcs-demo-api-key"
DEMO_JWT_SECRET = "avcs-demo-jwt-secret-0123456789abcdef"

# cloud_config.yaml's ``auth.jwt.algorithm`` value (RS256) is the production
# target: the auth service signs RS256 tokens and this API verifies them with a
# public key. The demo tier verifies HS256 MACs with the shared secret
# AVCS_JWT_SECRET instead, because no keypair is provisioned locally. See
# api/middleware/authentication.py.
DEMO_JWT_ALGORITHM = "HS256"

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://localhost:8080",
    "https://cloud.avcs.example.com",
)

# cloud_config.yaml lives one directory above the api/ package.
_CONFIG_PATH = Path(__file__).resolve().parent.parent / "cloud_config.yaml"


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for one API process."""

    service_name: str
    display_name: str
    version: str
    environment: str
    api_host: str
    api_port: int
    log_level: str
    cors_origins: tuple[str, ...]
    demo_mode: bool

    # Auth — mirrors the ``auth:`` section of cloud_config.yaml.
    api_key: str
    api_key_header: str
    api_key_env: str
    jwt_issuer: str
    jwt_audience: str
    jwt_algorithm: str
    jwt_secret: str
    rate_limit_requests_per_minute: int
    rate_limit_burst: int

    # Object-storage bucket names (documentation / response metadata only).
    buckets: Mapping[str, str] = field(default_factory=dict)


def _env_str(name: str, default: str | None = None) -> str | None:
    """Read a string environment variable, falling back to a default."""
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable; malformed values use default."""
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable ('1', 'true', 'yes', 'on')."""
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_cors_origins() -> tuple[str, ...]:
    """Read AVCS_CORS_ORIGINS (comma-separated) or fall back to defaults."""
    raw = os.environ.get("AVCS_CORS_ORIGINS")
    if raw:
        return tuple(origin.strip() for origin in raw.split(",") if origin.strip())
    return DEFAULT_CORS_ORIGINS


def _read_config_file() -> dict[str, Any]:
    """Load cloud_config.yaml; missing or invalid files degrade to defaults."""
    if not _CONFIG_PATH.is_file():
        return {}
    with _CONFIG_PATH.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    return loaded if isinstance(loaded, dict) else {}


def _section(mapping: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Return a YAML sub-section as a dict (empty when absent or malformed)."""
    value = mapping.get(key)
    return value if isinstance(value, dict) else {}


@functools.lru_cache(maxsize=1)
def load_settings() -> Settings:
    """Build the effective settings: YAML file values + AVCS_* env overrides."""
    raw = _read_config_file()
    system = _section(raw, "system")
    logging_cfg = _section(raw, "logging")
    auth = _section(raw, "auth")
    jwt_cfg = _section(auth, "jwt")
    api_key_cfg = _section(auth, "api_key")
    rate_limit = _section(auth, "rate_limit")
    api_gateway = _section(_section(raw, "services"), "api_gateway")
    buckets = _section(_section(raw, "storage"), "buckets")

    api_key_env = api_key_cfg.get("env", "AVCS_API_KEY")
    api_key = os.environ.get(api_key_env) or DEMO_API_KEY
    environment = _env_str("AVCS_ENV", system.get("environment", "development")) or "development"

    return Settings(
        service_name=str(system.get("name", "avcs-cloud")),
        display_name=str(system.get("display_name", "AVCS Cloud API")),
        version=str(system.get("version", "1.0.0")),
        environment=environment,
        api_host=_env_str("AVCS_API_HOST", api_gateway.get("host", "0.0.0.0")) or "0.0.0.0",
        api_port=_env_int("AVCS_API_PORT", int(api_gateway.get("port", 8000))),
        log_level=(_env_str("AVCS_LOG_LEVEL", logging_cfg.get("level", "INFO")) or "INFO").upper(),
        cors_origins=_env_cors_origins(),
        demo_mode=_env_bool("AVCS_DEMO_MODE", api_key == DEMO_API_KEY),
        api_key=api_key,
        api_key_header=str(api_key_cfg.get("header", "X-API-Key")),
        api_key_env=api_key_env,
        jwt_issuer=_env_str("AVCS_JWT_ISSUER", jwt_cfg.get("issuer", "https://auth.avcs.example.com")) or "",
        jwt_audience=_env_str("AVCS_JWT_AUDIENCE", jwt_cfg.get("audience", "avcs-cloud")) or "",
        jwt_algorithm=_env_str("AVCS_JWT_ALGORITHM", DEMO_JWT_ALGORITHM) or DEMO_JWT_ALGORITHM,
        jwt_secret=os.environ.get("AVCS_JWT_SECRET") or DEMO_JWT_SECRET,
        rate_limit_requests_per_minute=int(rate_limit.get("requests_per_minute", 600)),
        rate_limit_burst=int(rate_limit.get("burst", 100)),
        buckets={str(key): str(value) for key, value in buckets.items()},
    )
