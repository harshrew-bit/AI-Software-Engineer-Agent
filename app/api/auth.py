"""Authentication, provisioned credential verification, and HS256 access tokens."""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import logging
import os
import secrets
import threading
import time
from typing import Deque, Dict, Literal, Optional, Sequence, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from app.config.settings import (
    MAX_PBKDF2_ITERATIONS,
    MIN_PBKDF2_ITERATIONS,
    ProvisionedCredential,
    Settings,
    get_settings,
)

logger = logging.getLogger(__name__)

PBKDF2_SCHEME = "pbkdf2_sha256"
DEFAULT_PBKDF2_ITERATIONS = 600_000
MAX_API_KEY_LENGTH = 1024
MAX_TOKEN_LIFETIME_SECONDS = 3600
MAX_IAT_FUTURE_SKEW_SECONDS = 5
AUTH_VERIFY_MAX_WORKERS = 4
AUTH_VERIFY_MAX_INFLIGHT = 4
_AUTH_VERIFY_EXECUTOR = ThreadPoolExecutor(
    max_workers=AUTH_VERIFY_MAX_WORKERS,
    thread_name_prefix="auth-pbkdf2",
)


class AuthAdmissionController:
    """Fixed-capacity admission gate for offloaded PBKDF2 verification jobs."""

    def __init__(self, max_inflight: int = AUTH_VERIFY_MAX_INFLIGHT) -> None:
        if max_inflight < 1:
            raise ValueError("max_inflight must be >= 1")
        self._max_inflight = max_inflight
        self._lock = threading.Lock()
        self._inflight = 0

    @property
    def inflight(self) -> int:
        with self._lock:
            return self._inflight

    def try_acquire(self) -> bool:
        with self._lock:
            if self._inflight >= self._max_inflight:
                return False
            self._inflight += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._inflight > 0:
                self._inflight -= 1


_AUTH_ADMISSION = AuthAdmissionController(max_inflight=AUTH_VERIFY_MAX_INFLIGHT)
_AUTH_HEADER_SCHEME = HTTPBearer(auto_error=False)


class AuthenticatedPrincipal(BaseModel):
    """Server-verified caller identity."""

    model_config = ConfigDict(frozen=True)

    principal_id: str
    is_admin: bool = False


class TokenRequest(BaseModel):
    """Credential exchange request for POST /api/v1/auth/token."""

    model_config = ConfigDict(extra="forbid")

    api_key: SecretStr = Field(..., min_length=1, max_length=MAX_API_KEY_LENGTH)


class TokenResponse(BaseModel):
    """Short-lived Bearer access token response."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    principal_id: str


def hash_api_credential(
    api_key: str,
    *,
    iterations: int = DEFAULT_PBKDF2_ITERATIONS,
) -> str:
    """Hash a provisioned API credential with a random 16-byte salt and PBKDF2-SHA256."""
    if not isinstance(api_key, str) or not api_key:
        raise ValueError("api_key must be a non-empty string")
    if len(api_key) > MAX_API_KEY_LENGTH:
        raise ValueError(f"api_key must be at most {MAX_API_KEY_LENGTH} characters")
    if iterations < MIN_PBKDF2_ITERATIONS or iterations > MAX_PBKDF2_ITERATIONS:
        raise ValueError(
            f"iterations must be between {MIN_PBKDF2_ITERATIONS} and {MAX_PBKDF2_ITERATIONS}"
        )
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", api_key.encode("utf-8"), salt, iterations)
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    digest_b64 = base64.urlsafe_b64encode(digest).decode("ascii")
    return f"{PBKDF2_SCHEME}${iterations}${salt_b64}${digest_b64}"


def verify_api_credential(api_key: str, secret_hash: str) -> bool:
    """Verify an API credential against a stored PBKDF2-SHA256 hash in constant time."""
    if (
        not isinstance(api_key, str)
        or not api_key
        or len(api_key) > MAX_API_KEY_LENGTH
        or not isinstance(secret_hash, str)
    ):
        return False
    parts = secret_hash.split("$")
    if len(parts) != 4 or parts[0] != PBKDF2_SCHEME or not parts[1].isdigit():
        return False
    try:
        iterations = int(parts[1])
        salt = base64.urlsafe_b64decode(parts[2].encode("ascii"))
        expected_digest = base64.urlsafe_b64decode(parts[3].encode("ascii"))
    except (ValueError, UnicodeEncodeError, binascii.Error):
        return False
    if (
        iterations < MIN_PBKDF2_ITERATIONS
        or iterations > MAX_PBKDF2_ITERATIONS
        or len(salt) < 16
        or len(expected_digest) != 32
    ):
        return False
    computed = hashlib.pbkdf2_hmac("sha256", api_key.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(computed, expected_digest)


def authenticate_provisioned_credential(
    api_key: str,
    credentials: Sequence[ProvisionedCredential],
) -> Optional[AuthenticatedPrincipal]:
    """Authenticate an API key against all provisioned credentials without early exit."""
    if not isinstance(api_key, str) or not api_key or len(api_key) > MAX_API_KEY_LENGTH:
        return None
    matched: Optional[AuthenticatedPrincipal] = None
    for cred in credentials:
        if verify_api_credential(api_key, cred.secret_hash) and matched is None:
            matched = AuthenticatedPrincipal(
                principal_id=cred.principal_id,
                is_admin=cred.is_admin,
            )
    return matched


async def authenticate_provisioned_credential_async(
    api_key: str,
    credentials: Sequence[ProvisionedCredential],
) -> Optional[AuthenticatedPrincipal]:
    """Offload synchronous PBKDF2 credential verification with bounded admission control."""
    if not _AUTH_ADMISSION.try_acquire():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is busy. Please try again later.",
            headers={"Retry-After": "1"},
        )

    release_lock = threading.Lock()
    released = False

    def _release_once() -> None:
        nonlocal released
        with release_lock:
            if released:
                return
            released = True
        _AUTH_ADMISSION.release()

    def _run_in_worker() -> Optional[AuthenticatedPrincipal]:
        try:
            return authenticate_provisioned_credential(api_key, credentials)
        finally:
            _release_once()

    try:
        cf_future = _AUTH_VERIFY_EXECUTOR.submit(_run_in_worker)
    except Exception:
        _release_once()
        raise

    cf_future.add_done_callback(lambda _fut: _release_once())
    loop = asyncio.get_running_loop()
    return await asyncio.wrap_future(cf_future, loop=loop)


class CredentialRateLimiter:
    """Bounded in-memory sliding-window rate limiter with shared overflow bucket."""

    def __init__(self, max_buckets: int = 10_000) -> None:
        if max_buckets < 1:
            raise ValueError("max_buckets must be >= 1")
        self._max_buckets = max_buckets
        self._attempts: Dict[str, Deque[float]] = {}
        self._overflow_bucket: Deque[float] = deque()

    @staticmethod
    def _prune_deque(bucket: Deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _prune_bucket(self, key: str, cutoff: float) -> Optional[Deque[float]]:
        bucket = self._attempts.get(key)
        if bucket is None:
            return None
        self._prune_deque(bucket, cutoff)
        if not bucket:
            del self._attempts[key]
            return None
        return bucket

    def check_and_record(
        self,
        client_key: str,
        *,
        max_attempts: int,
        window_seconds: int,
        now: Optional[float] = None,
    ) -> None:
        """Record an attempt and raise HTTP 429 if the window limit is exceeded."""
        current = time.monotonic() if now is None else now
        cutoff = current - float(window_seconds)

        self._prune_deque(self._overflow_bucket, cutoff)
        bucket = self._prune_bucket(client_key, cutoff)
        if bucket is None:
            if self._overflow_bucket:
                # Keep routing unseen keys through overflow until its active window expires.
                bucket = self._overflow_bucket
            else:
                if len(self._attempts) >= self._max_buckets:
                    for stale_key in list(self._attempts.keys()):
                        self._prune_bucket(stale_key, cutoff)
                if len(self._attempts) < self._max_buckets:
                    bucket = deque()
                    self._attempts[client_key] = bucket
                else:
                    # Never evict active buckets; route unseen keys into a bounded shared overflow bucket.
                    bucket = self._overflow_bucket

        if len(bucket) >= max_attempts:
            retry_after = max(1, int(bucket[0] + float(window_seconds) - current) + 1)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many authentication attempts. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(current)

    def reset(self) -> None:
        """Clear recorded attempts (for test isolation)."""
        self._attempts.clear()
        self._overflow_bucket.clear()


_token_rate_limiter = CredentialRateLimiter()


def get_auth_settings(request: Request) -> Settings:
    """Resolve app-scoped Settings, falling back to global settings."""
    app_settings = getattr(request.app.state, "settings", None)
    return app_settings if isinstance(app_settings, Settings) else get_settings()


def _require_signing_secret(settings: Settings) -> str:
    secret = (
        settings.auth_secret_key.get_secret_value()
        if settings.auth_secret_key is not None
        else ""
    )
    if len(secret.encode("utf-8")) < 32:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication signing key is not configured.",
        )
    return secret


def issue_access_token(
    principal: AuthenticatedPrincipal,
    settings: Settings,
    *,
    now: Optional[int] = None,
) -> Tuple[str, int]:
    """Issue a short-lived HS256 JWT access token for a verified principal."""
    secret = _require_signing_secret(settings)
    issued_at = int(time.time()) if now is None else int(now)
    ttl = min(int(settings.auth_token_ttl_seconds), MAX_TOKEN_LIFETIME_SECONDS)
    expires_at = issued_at + ttl
    payload = {
        "sub": principal.principal_id,
        "adm": bool(principal.is_admin),
        "typ": "access",
        "iat": issued_at,
        "exp": expires_at,
        "jti": secrets.token_urlsafe(16),
    }
    token = jwt.encode(payload, secret, algorithm="HS256")
    return token, ttl


def _unauthorized(detail: str = "Invalid or expired authentication token") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


_ALLOWED_JWT_CLAIMS = frozenset({"sub", "adm", "typ", "iat", "exp", "jti", "nbf"})


def verify_access_token(
    token: str,
    settings: Settings,
    *,
    now: Optional[int] = None,
) -> AuthenticatedPrincipal:
    """Verify an HS256 JWT access token and validate all required claims."""
    if not isinstance(token, str) or not token.strip():
        raise _unauthorized()
    secret = (
        settings.auth_secret_key.get_secret_value()
        if settings.auth_secret_key is not None
        else ""
    )
    if len(secret.encode("utf-8")) < 32:
        raise _unauthorized()

    try:
        header = jwt.get_unverified_header(token)
        if header.get("alg") != "HS256":
            raise _unauthorized()
        if header.get("typ") not in (None, "JWT"):
            raise _unauthorized()
        if set(header.keys()) - {"alg", "typ"}:
            raise _unauthorized()
        payload = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            options={
                "require": ["sub", "adm", "typ", "iat", "exp", "jti"],
                "verify_signature": True,
                "verify_exp": False,
                "verify_iat": False,
                "verify_nbf": False,
            },
        )
    except jwt.PyJWTError as exc:
        raise _unauthorized() from exc

    if not isinstance(payload, dict) or set(payload.keys()) - _ALLOWED_JWT_CLAIMS:
        raise _unauthorized()

    current = int(time.time()) if now is None else int(now)
    typ = payload.get("typ")
    sub = payload.get("sub")
    adm = payload.get("adm")
    jti = payload.get("jti")
    iat = payload.get("iat")
    exp = payload.get("exp")
    nbf = payload.get("nbf")

    if typ != "access":
        raise _unauthorized()
    if not isinstance(sub, str) or not sub.strip() or sub.strip() == "legacy":
        raise _unauthorized()
    if type(adm) is not bool:
        raise _unauthorized()
    if not isinstance(jti, str) or not jti.strip():
        raise _unauthorized()
    if type(iat) is not int or type(exp) is not int:
        raise _unauthorized()
    max_ttl = min(int(settings.auth_token_ttl_seconds), MAX_TOKEN_LIFETIME_SECONDS)
    if exp <= iat or (exp - iat) > max_ttl:
        raise _unauthorized()
    if iat > current + MAX_IAT_FUTURE_SKEW_SECONDS:
        raise _unauthorized()
    if current >= exp:
        raise _unauthorized()
    if "nbf" in payload:
        if type(nbf) is not int or current < nbf:
            raise _unauthorized()

    return AuthenticatedPrincipal(principal_id=sub.strip(), is_admin=adm)


async def require_auth(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_AUTH_HEADER_SCHEME),
    settings: Settings = Depends(get_auth_settings),
) -> AuthenticatedPrincipal:
    """FastAPI dependency enforcing Bearer JWT auth (with explicit dev-only bypass)."""
    if not settings.auth_enabled:
        if settings.app_env != "development":
            raise _unauthorized("Authentication required")
        logger.warning(
            "SECURITY WARNING: auth_enabled=False in development; "
            "authenticating request as non-admin 'dev-local' principal."
        )
        return AuthenticatedPrincipal(principal_id="dev-local", is_admin=False)

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        raise _unauthorized("Authentication required")

    return verify_access_token(credentials.credentials, settings)


auth_router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@auth_router.post(
    "/token",
    response_model=TokenResponse,
    summary="Exchange a provisioned API credential for a short-lived Bearer access token",
)
async def exchange_credential_for_token(
    request: Request,
    body: TokenRequest,
    settings: Settings = Depends(get_auth_settings),
) -> TokenResponse:
    """Authenticate a provisioned API key and issue a short-lived HS256 access token."""
    limiter = getattr(request.app.state, "auth_rate_limiter", None)
    if not isinstance(limiter, CredentialRateLimiter):
        limiter = _token_rate_limiter

    client_host = request.client.host if request.client and request.client.host else "unknown"
    limiter.check_and_record(
        client_host,
        max_attempts=settings.auth_rate_limit_max_attempts,
        window_seconds=settings.auth_rate_limit_window_seconds,
    )

    if not settings.api_credentials:
        raise _unauthorized("Invalid authentication credentials")

    principal = await authenticate_provisioned_credential_async(
        body.api_key.get_secret_value(),
        settings.api_credentials,
    )
    if principal is None:
        raise _unauthorized("Invalid authentication credentials")

    access_token, expires_in = issue_access_token(principal, settings)
    return TokenResponse(
        access_token=access_token,
        expires_in=expires_in,
        principal_id=principal.principal_id,
    )
