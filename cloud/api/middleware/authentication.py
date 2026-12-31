"""API authentication middleware: X-API-Key or Bearer JWT.

Every request must present either:

* the ``X-API-Key`` header (header name from cloud_config.yaml
  ``auth.api_key.header``), compared against the effective key in constant
  time via :func:`hmac.compare_digest`, or
* an ``Authorization: Bearer <jwt>`` token verified with PyJWT — issuer and
  audience come from cloud_config.yaml ``auth.jwt``, and the demo tier
  verifies HS256 signatures with AVCS_JWT_SECRET.

Production note: cloud_config.yaml declares ``algorithm: RS256`` — there the
auth service signs with an RSA private key and this middleware verifies with
the public key (via JWKS); the shared-secret HS256 path exists so the demo
works without provisioning a keypair. In both modes the resolved identity is
attached to ``request.state.principal`` as ``{"sub", "role", "auth_type"}``.

Health probes and API documentation stay credential-free.
"""

from __future__ import annotations

import hmac
from typing import Any, Awaitable, Callable

import jwt
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from api.config import Settings, load_settings
from api.schemas.response_schema import error_payload

# Paths reachable without credentials: health probes, docs UIs, OpenAPI schema.
_PUBLIC_PATHS = frozenset({"/openapi.json", "/redoc", "/favicon.ico"})


class Principal(BaseModel):
    """Authenticated caller identity attached to request.state."""

    sub: str = Field(description="Subject identifier (API client or JWT 'sub').")
    role: str = Field(description="Coarse authorization role.")
    auth_type: str = Field(description="Mechanism used: 'api_key' or 'jwt'.")


def _is_exempt(path: str) -> bool:
    """Health probes (/health/*) and documentation paths are public."""
    if path in _PUBLIC_PATHS:
        return True
    return path == "/health" or path.startswith("/health/") or path == "/docs" or path.startswith("/docs/")


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Enforces API-key or JWT authentication on all non-exempt paths."""

    def __init__(self, app: ASGIApp, settings: Settings | None = None) -> None:
        super().__init__(app)
        self._settings = settings if settings is not None else load_settings()

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if _is_exempt(request.url.path):
            return await call_next(request)

        principal, failure = self._authenticate(request)
        if principal is None:
            return self._unauthorized(request, failure or "authentication failed")
        request.state.principal = principal.model_dump()
        return await call_next(request)

    def _authenticate(self, request: Request) -> tuple[Principal | None, str | None]:
        """Resolve the caller; returns (principal, None) or (None, reason)."""
        settings = self._settings

        api_key = request.headers.get(settings.api_key_header)
        if api_key is not None:
            expected = settings.api_key.encode()
            if hmac.compare_digest(api_key.encode(), expected):
                return Principal(sub="api-client", role="service", auth_type="api_key"), None
            return None, f"invalid {settings.api_key_header} credential"

        authorization = request.headers.get("authorization")
        if authorization is not None and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
            try:
                claims: dict[str, Any] = jwt.decode(
                    token,
                    settings.jwt_secret,
                    algorithms=[settings.jwt_algorithm],
                    issuer=settings.jwt_issuer,
                    audience=settings.jwt_audience,
                )
            except jwt.PyJWTError as exc:
                return None, f"invalid bearer token ({exc.__class__.__name__})"
            subject = claims.get("sub")
            if not isinstance(subject, str) or not subject:
                return None, "invalid bearer token: missing 'sub' claim"
            return Principal(sub=subject, role=str(claims.get("role", "vehicle")), auth_type="jwt"), None

        return None, "missing credentials: provide X-API-Key or Authorization: Bearer"

    def _unauthorized(self, request: Request, message: str) -> JSONResponse:
        """401 error envelope (with the request id assigned by logging middleware)."""
        scheme = "ApiKey realm=\"avcs-cloud\"" if "X-API-Key" in message else "Bearer realm=\"avcs-cloud\""
        request_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=401,
            content=error_payload("unauthorized", message, request_id=request_id),
            headers={"WWW-Authenticate": scheme},
        )
