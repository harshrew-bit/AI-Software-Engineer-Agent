"""Unit tests for authentication foundation, credential hashing, JWTs, CORS, and rate limiting."""

import logging
import time

from fastapi import Depends
from httpx import ASGITransport, AsyncClient
import jwt
from pydantic import SecretStr, ValidationError
import pytest

from app.api.auth import (
    AuthenticatedPrincipal,
    MAX_TOKEN_LIFETIME_SECONDS,
    hash_api_credential,
    issue_access_token,
    require_auth,
    verify_access_token,
    verify_api_credential,
)
from app.config.settings import ProvisionedCredential, Settings
from app.main import create_app


TEST_SECRET = "0123456789abcdef0123456789abcdef0123456789abcdef_secret"


def _make_settings(tmp_path, **overrides) -> Settings:
    defaults = dict(
        app_env="testing",
        debug=False,
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        auth_enabled=True,
        auth_secret_key=SecretStr(TEST_SECRET),
        api_credentials=[
            ProvisionedCredential(
                principal_id="alice",
                secret_hash=hash_api_credential("alice-secret-key", iterations=100_000),
                is_admin=False,
            ),
            ProvisionedCredential(
                principal_id="admin-user",
                secret_hash=hash_api_credential("admin-secret-key", iterations=100_000),
                is_admin=True,
            ),
        ],
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_credential_hashing_and_verification():
    """Salted PBKDF2 hashing produces distinct hashes and verifies in constant time."""
    h1 = hash_api_credential("my-secret", iterations=100_000)
    h2 = hash_api_credential("my-secret", iterations=100_000)
    assert h1 != h2
    assert h1.startswith("pbkdf2_sha256$100000$")
    assert verify_api_credential("my-secret", h1) is True
    assert verify_api_credential("wrong-secret", h1) is False
    assert verify_api_credential("", h1) is False
    assert verify_api_credential("my-secret", "plaintext-not-allowed") is False
    assert verify_api_credential("my-secret", "pbkdf2_sha256$1000$short$bad") is False


def test_provisioned_credential_rejects_plaintext_or_legacy():
    """ProvisionedCredential rejects plaintext secrets, low iterations, and 'legacy' principal."""
    with pytest.raises(ValidationError):
        ProvisionedCredential(principal_id="alice", secret_hash="plaintext-secret")
    with pytest.raises(ValidationError):
        ProvisionedCredential(
            principal_id="legacy",
            secret_hash=hash_api_credential("secret", iterations=100_000),
        )
    with pytest.raises(ValidationError):
        ProvisionedCredential(
            principal_id="alice",
            secret_hash="pbkdf2_sha256$1000$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        )


def test_production_settings_fail_closed(tmp_path):
    """Production rejects disabled auth, weak/missing secret, missing creds, debug=True, and wildcard CORS."""
    valid_cred = ProvisionedCredential(
        principal_id="prod-user",
        secret_hash=hash_api_credential("prod-secret", iterations=100_000),
    )
    base = dict(
        app_env="production",
        debug=False,
        workspaces_root=tmp_path / "workspaces",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        auth_enabled=True,
        auth_secret_key=SecretStr(TEST_SECRET),
        api_credentials=[valid_cred],
        cors_allowed_origins=["https://app.example.com"],
    )
    assert Settings(**base).app_env == "production"

    with pytest.raises(ValidationError, match="auth_enabled=False"):
        Settings(**{**base, "auth_enabled": False})

    with pytest.raises(ValidationError, match="debug=True"):
        Settings(**{**base, "debug": True})

    with pytest.raises(ValidationError, match="auth_secret_key"):
        Settings(**{**base, "auth_secret_key": None})

    with pytest.raises(ValidationError, match="auth_secret_key"):
        Settings(**{**base, "auth_secret_key": SecretStr("too-short")})

    with pytest.raises(ValidationError, match="api_credentials"):
        Settings(**{**base, "api_credentials": []})

    with pytest.raises(ValidationError, match="Wildcard"):
        Settings(**{**base, "cors_allowed_origins": ["*"]})

    with pytest.raises(ValidationError, match="cors_allow_credentials"):
        Settings(
            app_env="development",
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            cors_allow_credentials=True,
            cors_allowed_origins=["*"],
        )

    with pytest.raises(ValidationError, match="auth_enabled=False"):
        Settings(
            app_env="testing",
            workspaces_root=tmp_path / "workspaces",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
            auth_enabled=False,
        )


def test_token_issuance_and_claim_validation(tmp_path):
    """HS256 token verification rejects expired, forged, tampered, bad-alg, and bad-claim tokens."""
    settings = _make_settings(tmp_path)
    principal = AuthenticatedPrincipal(principal_id="alice", is_admin=False)
    now = int(time.time())
    token, ttl = issue_access_token(principal, settings, now=now)
    assert ttl == settings.auth_token_ttl_seconds

    resolved = verify_access_token(token, settings, now=now + 10)
    assert resolved == principal

    # Expired
    with pytest.raises(Exception) as exc_exp:
        verify_access_token(token, settings, now=now + ttl)
    assert getattr(exc_exp.value, "status_code", None) == 401

    # Forged with wrong secret
    forged = jwt.encode(
        {"sub": "alice", "adm": False, "typ": "access", "iat": now, "exp": now + 600, "jti": "j1"},
        "wrong-secret-012345678901234567890123456789",
        algorithm="HS256",
    )
    with pytest.raises(Exception) as exc_forge:
        verify_access_token(forged, settings, now=now)
    assert getattr(exc_forge.value, "status_code", None) == 401

    # Tampered payload
    header_b64, _, sig_b64 = token.split(".")
    import base64
    import json

    tampered_payload = base64.urlsafe_b64encode(
        json.dumps(
            {"sub": "alice", "adm": True, "typ": "access", "iat": now, "exp": now + 600, "jti": "j1"}
        ).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    with pytest.raises(Exception) as exc_tamp:
        verify_access_token(f"{header_b64}.{tampered_payload}.{sig_b64}", settings, now=now)
    assert getattr(exc_tamp.value, "status_code", None) == 401

    # Invalid algorithm (none / HS384)
    none_tok = jwt.encode(
        {"sub": "alice", "adm": False, "typ": "access", "iat": now, "exp": now + 600, "jti": "j1"},
        None,
        algorithm="none",
    )
    hs384_tok = jwt.encode(
        {"sub": "alice", "adm": False, "typ": "access", "iat": now, "exp": now + 600, "jti": "j1"},
        TEST_SECRET,
        algorithm="HS384",
    )
    for bad_alg_tok in (none_tok, hs384_tok, "not-a-jwt"):
        with pytest.raises(Exception) as exc_alg:
            verify_access_token(bad_alg_tok, settings, now=now)
        assert getattr(exc_alg.value, "status_code", None) == 401

    # Invalid claims: wrong typ, legacy sub, non-bool adm, excessive lifetime, future iat
    bad_payloads = [
        {"sub": "alice", "adm": False, "typ": "refresh", "iat": now, "exp": now + 600, "jti": "j1"},
        {"sub": "legacy", "adm": False, "typ": "access", "iat": now, "exp": now + 600, "jti": "j1"},
        {"sub": "alice", "adm": 1, "typ": "access", "iat": now, "exp": now + 600, "jti": "j1"},
        {
            "sub": "alice",
            "adm": False,
            "typ": "access",
            "iat": now,
            "exp": now + MAX_TOKEN_LIFETIME_SECONDS + 10,
            "jti": "j1",
        },
        {"sub": "alice", "adm": False, "typ": "access", "iat": now + 60, "exp": now + 600, "jti": "j1"},
    ]
    for bad in bad_payloads:
        tok = jwt.encode(bad, TEST_SECRET, algorithm="HS256")
        with pytest.raises(Exception) as exc_claim:
            verify_access_token(tok, settings, now=now)
        assert getattr(exc_claim.value, "status_code", None) == 401


@pytest.mark.asyncio
async def test_token_endpoint_and_principal_resolution(tmp_path, caplog):
    """POST /api/v1/auth/token is public for valid credentials, rejects invalid, and never logs secrets."""
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings)

    @app.get("/_test/protected")
    async def _protected(principal: AuthenticatedPrincipal = Depends(require_auth)):
        return {"principal_id": principal.principal_id, "is_admin": principal.is_admin}

    with caplog.at_level(logging.DEBUG):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Missing auth on protected route
            r_no_auth = await client.get("/_test/protected")
            assert r_no_auth.status_code == 401

            # Missing/malformed body on /auth/token
            r_missing = await client.post("/api/v1/auth/token", json={})
            assert r_missing.status_code == 422
            r_extra = await client.post(
                "/api/v1/auth/token",
                json={"api_key": "alice-secret-key", "unexpected": "x"},
            )
            assert r_extra.status_code == 422

            # Invalid credential
            r_bad = await client.post("/api/v1/auth/token", json={"api_key": "wrong-key"})
            assert r_bad.status_code == 401

            # Valid credential (no prior access token required)
            r_ok = await client.post("/api/v1/auth/token", json={"api_key": "alice-secret-key"})
            assert r_ok.status_code == 200
            body = r_ok.json()
            assert body["token_type"] == "bearer"
            assert body["principal_id"] == "alice"
            token = body["access_token"]

            # Protected route accepts issued token
            r_prot = await client.get(
                "/_test/protected",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert r_prot.status_code == 200
            assert r_prot.json() == {"principal_id": "alice", "is_admin": False}

    # Verify secrets and tokens never appear in logs or settings repr
    log_text = caplog.text
    assert "alice-secret-key" not in log_text
    assert "wrong-key" not in log_text
    assert token not in log_text
    assert TEST_SECRET not in repr(settings)
    assert "alice-secret-key" not in repr(settings)


@pytest.mark.asyncio
async def test_token_endpoint_rate_limiting(tmp_path):
    """Repeated attempts against POST /api/v1/auth/token trigger 429 rate limiting."""
    settings = _make_settings(
        tmp_path,
        auth_rate_limit_max_attempts=3,
        auth_rate_limit_window_seconds=60,
    )
    app = create_app(settings=settings)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for _ in range(3):
            resp = await client.post("/api/v1/auth/token", json={"api_key": "wrong"})
            assert resp.status_code == 401
        blocked = await client.post("/api/v1/auth/token", json={"api_key": "alice-secret-key"})
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers


@pytest.mark.asyncio
async def test_development_auth_bypass_is_explicit_and_non_admin(tmp_path, caplog):
    """auth_enabled=False in development yields non-admin 'dev-local' with a warning."""
    dev_settings = _make_settings(tmp_path, app_env="development", auth_enabled=False)
    app = create_app(settings=dev_settings)

    @app.get("/_test/protected")
    async def _protected(principal: AuthenticatedPrincipal = Depends(require_auth)):
        return {"principal_id": principal.principal_id, "is_admin": principal.is_admin}

    with caplog.at_level(logging.WARNING, logger="app.api.auth"):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/_test/protected")
            assert resp.status_code == 200
            assert resp.json() == {"principal_id": "dev-local", "is_admin": False}

    assert any("SECURITY WARNING" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_cors_allows_configured_origin_and_blocks_wildcard_credentials(tmp_path):
    """CORS allows configured origins with allow_credentials=False and omits untrusted origins."""
    settings = _make_settings(
        tmp_path,
        cors_allowed_origins=["https://trusted.example.com"],
        cors_allow_credentials=False,
    )
    app = create_app(settings=settings)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        ok = await client.options(
            "/api/v1/auth/token",
            headers={
                "Origin": "https://trusted.example.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,Content-Type",
            },
        )
        assert ok.headers.get("access-control-allow-origin") == "https://trusted.example.com"
        assert ok.headers.get("access-control-allow-credentials") != "true"

        evil = await client.options(
            "/api/v1/auth/token",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in evil.headers


def test_duplicate_principal_id_rejected(tmp_path):
    """Settings rejects duplicate principal_id entries in api_credentials."""
    with pytest.raises(ValidationError, match="Duplicate principal_id"):
        _make_settings(
            tmp_path,
            api_credentials=[
                ProvisionedCredential(
                    principal_id="alice",
                    secret_hash=hash_api_credential("key-1", iterations=100_000),
                ),
                ProvisionedCredential(
                    principal_id="alice",
                    secret_hash=hash_api_credential("key-2", iterations=100_000),
                ),
            ],
        )


def test_cors_origin_normalization_and_malformed_wildcards(tmp_path):
    """CORS origins are stripped and whitespace-padded or malformed wildcards are rejected."""
    normalized = _make_settings(
        tmp_path,
        cors_allowed_origins=["  https://app.example.com  "],
    )
    assert normalized.cors_allowed_origins == ["https://app.example.com"]

    with pytest.raises(ValidationError, match="Wildcard"):
        _make_settings(tmp_path, app_env="production", cors_allowed_origins=[" * "])

    with pytest.raises(ValidationError, match="cors_allow_credentials"):
        _make_settings(
            tmp_path,
            cors_allow_credentials=True,
            cors_allowed_origins=[" * "],
        )

    for bad_origin in ("", "   ", "https://*", "https://*.example.com"):
        with pytest.raises(ValidationError):
            _make_settings(tmp_path, cors_allowed_origins=[bad_origin])


def test_rate_limiter_prunes_expired_and_uses_overflow_bucket():
    """CredentialRateLimiter prunes expired buckets, preserves active buckets, and enforces shared overflow."""
    from fastapi import HTTPException
    from app.api.auth import CredentialRateLimiter

    limiter = CredentialRateLimiter(max_buckets=3)
    limiter.check_and_record("ip-1", max_attempts=2, window_seconds=10, now=0.0)
    limiter.check_and_record("ip-2", max_attempts=2, window_seconds=10, now=1.0)
    limiter.check_and_record("ip-3", max_attempts=2, window_seconds=10, now=2.0)
    assert len(limiter._attempts) == 3

    # Expired bucket cleanup: ip-1 and ip-2 expire before t=11.5, freeing slots for ip-4
    limiter.check_and_record("ip-4", max_attempts=2, window_seconds=10, now=11.5)
    assert "ip-1" not in limiter._attempts
    assert "ip-2" not in limiter._attempts
    assert "ip-3" in limiter._attempts
    assert "ip-4" in limiter._attempts

    # Fill remaining capacity with ip-5; max_attempts for ip-3 (2nd attempt) is preserved
    limiter.check_and_record("ip-5", max_attempts=2, window_seconds=10, now=11.6)
    assert set(limiter._attempts.keys()) == {"ip-3", "ip-4", "ip-5"}

    # Unseen keys when at capacity route to shared overflow bucket without evicting active keys
    limiter.check_and_record("ip-new-1", max_attempts=2, window_seconds=10, now=11.7)
    limiter.check_and_record("ip-new-2", max_attempts=2, window_seconds=10, now=11.8)
    assert set(limiter._attempts.keys()) == {"ip-3", "ip-4", "ip-5"}
    assert len(limiter._overflow_bucket) == 2

    # Introducing another new client key cannot bypass rate limiting
    with pytest.raises(HTTPException) as overflow_exc:
        limiter.check_and_record("ip-new-3", max_attempts=2, window_seconds=10, now=11.9)
    assert overflow_exc.value.status_code == 429
    assert "Retry-After" in overflow_exc.value.headers

    # Active bucket ip-3 was never evicted and still enforces its own remaining limit (1 -> 2 -> 429)
    limiter.check_and_record("ip-3", max_attempts=2, window_seconds=10, now=11.95)
    with pytest.raises(HTTPException) as active_exc:
        limiter.check_and_record("ip-3", max_attempts=2, window_seconds=10, now=11.99)
    assert active_exc.value.status_code == 429
    assert "Retry-After" in active_exc.value.headers

    # After window expires for overflow bucket, new overflow attempts are permitted again
    limiter.check_and_record("ip-new-4", max_attempts=2, window_seconds=10, now=22.5)
    assert len(limiter._attempts) <= 3


def test_rate_limiter_overflow_client_does_not_escape_when_dedicated_slot_frees():
    """An overflow client keeps using overflow until overflow's window expires, even if a slot frees."""
    from fastapi import HTTPException
    from app.api.auth import CredentialRateLimiter

    limiter = CredentialRateLimiter(max_buckets=2)
    # 1. Dedicated capacity (2) is reached: ip-1 expires at t=10.0, ip-2 expires at t=15.0
    limiter.check_and_record("ip-1", max_attempts=2, window_seconds=10, now=0.0)
    limiter.check_and_record("ip-2", max_attempts=2, window_seconds=10, now=5.0)

    # 2. At t=6.0, both are active; new client ip-overflow enters shared overflow bucket (1/2)
    limiter.check_and_record("ip-overflow", max_attempts=2, window_seconds=10, now=6.0)
    assert "ip-overflow" not in limiter._attempts
    assert len(limiter._overflow_bucket) == 1

    # 3. At t=11.0, ip-1's dedicated bucket has expired, freeing dedicated capacity
    # 4. ip-overflow makes a 2nd and 3rd request at t=11.0 and t=11.1; must stay in overflow and hit 429
    limiter.check_and_record("ip-overflow", max_attempts=2, window_seconds=10, now=11.0)
    assert "ip-overflow" not in limiter._attempts
    assert len(limiter._overflow_bucket) == 2

    with pytest.raises(HTTPException) as exc:
        limiter.check_and_record("ip-overflow", max_attempts=2, window_seconds=10, now=11.1)
    assert exc.value.status_code == 429
    assert "Retry-After" in exc.value.headers

    # 5. After overflow window expires (t=22.0 > 11.0 + 10), dedicated bucket allocation resumes
    limiter.check_and_record("ip-overflow", max_attempts=2, window_seconds=10, now=22.0)
    assert "ip-overflow" in limiter._attempts
    assert len(limiter._overflow_bucket) == 0


def test_jwt_strict_nbf_ttl_types_and_unexpected_claims(tmp_path):
    """JWT verification enforces nbf, strict int types, exp > iat, configured TTL, and strict claim/header sets."""
    settings = _make_settings(tmp_path, auth_token_ttl_seconds=300)
    now = int(time.time())

    # Valid nbf in the past/present succeeds
    valid_nbf = jwt.encode(
        {"sub": "alice", "adm": False, "typ": "access", "iat": now, "nbf": now, "exp": now + 300, "jti": "j1"},
        TEST_SECRET,
        algorithm="HS256",
    )
    assert verify_access_token(valid_nbf, settings, now=now).principal_id == "alice"

    invalid_tokens = [
        # Future nbf
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": now, "nbf": now + 30, "exp": now + 300, "jti": "j1"},
            TEST_SECRET,
            algorithm="HS256",
        ),
        # Non-int nbf (bool / float)
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": now, "nbf": True, "exp": now + 300, "jti": "j1"},
            TEST_SECRET,
            algorithm="HS256",
        ),
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": now, "nbf": float(now), "exp": now + 300, "jti": "j1"},
            TEST_SECRET,
            algorithm="HS256",
        ),
        # Non-int iat / exp (bool / float)
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": True, "exp": now + 300, "jti": "j1"},
            TEST_SECRET,
            algorithm="HS256",
        ),
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": now, "exp": float(now + 300), "jti": "j1"},
            TEST_SECRET,
            algorithm="HS256",
        ),
        # exp <= iat
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": now, "exp": now, "jti": "j1"},
            TEST_SECRET,
            algorithm="HS256",
        ),
        # Exceeds configured auth_token_ttl_seconds (300s) even though <= 3600s
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": now, "exp": now + 600, "jti": "j1"},
            TEST_SECRET,
            algorithm="HS256",
        ),
        # Unexpected claim
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": now, "exp": now + 300, "jti": "j1", "scope": "admin"},
            TEST_SECRET,
            algorithm="HS256",
        ),
        # Unexpected header field
        jwt.encode(
            {"sub": "alice", "adm": False, "typ": "access", "iat": now, "exp": now + 300, "jti": "j1"},
            TEST_SECRET,
            algorithm="HS256",
            headers={"kid": "evil-key"},
        ),
    ]
    for tok in invalid_tokens:
        with pytest.raises(Exception) as exc:
            verify_access_token(tok, settings, now=now)
        assert getattr(exc.value, "status_code", None) == 401


@pytest.mark.asyncio
async def test_api_key_length_bounds_and_non_leakage(tmp_path, monkeypatch, caplog):
    """API keys > 1024 chars are rejected by TokenRequest, hash_api_credential, and verify_api_credential without logging."""
    from app.api.auth import MAX_API_KEY_LENGTH, TokenRequest

    max_key = "k" * MAX_API_KEY_LENGTH
    oversized_key = "x" * (MAX_API_KEY_LENGTH + 1)

    max_hash = hash_api_credential(max_key, iterations=100_000)
    assert verify_api_credential(max_key, max_hash) is True
    assert TokenRequest(api_key=max_key).api_key.get_secret_value() == max_key

    with pytest.raises(ValueError, match="at most"):
        hash_api_credential(oversized_key, iterations=100_000)

    called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("pbkdf2_hmac must not be called for oversized api_key")

    monkeypatch.setattr("app.api.auth.hashlib.pbkdf2_hmac", _fail_if_called)
    assert verify_api_credential(oversized_key, max_hash) is False
    assert called is False
    monkeypatch.undo()

    settings = _make_settings(
        tmp_path,
        api_credentials=[ProvisionedCredential(principal_id="max-user", secret_hash=max_hash)],
    )
    app = create_app(settings=settings)
    with caplog.at_level(logging.DEBUG):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            ok_resp = await client.post("/api/v1/auth/token", json={"api_key": max_key})
            assert ok_resp.status_code == 200
            bad_resp = await client.post("/api/v1/auth/token", json={"api_key": oversized_key})
            assert bad_resp.status_code == 422

    assert oversized_key not in caplog.text
    assert max_key not in caplog.text


def test_pbkdf2_iteration_bounds(monkeypatch):
    """PBKDF2 iterations enforce [MIN_PBKDF2_ITERATIONS, MAX_PBKDF2_ITERATIONS] before hashing."""
    from app.config.settings import MAX_PBKDF2_ITERATIONS, MIN_PBKDF2_ITERATIONS

    assert MAX_PBKDF2_ITERATIONS == 2_000_000
    assert MIN_PBKDF2_ITERATIONS == 100_000

    # Valid lower boundary and valid upper boundary format in ProvisionedCredential
    low_hash = hash_api_credential("secret", iterations=MIN_PBKDF2_ITERATIONS)
    ProvisionedCredential(principal_id="u-low", secret_hash=low_hash)
    high_format_hash = f"pbkdf2_sha256${MAX_PBKDF2_ITERATIONS}$" + low_hash.split("$", 2)[2]
    ProvisionedCredential(principal_id="u-high", secret_hash=high_format_hash)

    # Reject below min and above max in ProvisionedCredential & hash_api_credential
    for bad_iters in (MIN_PBKDF2_ITERATIONS - 1, MAX_PBKDF2_ITERATIONS + 1, 10_000_000):
        with pytest.raises(ValueError):
            hash_api_credential("secret", iterations=bad_iters)
        with pytest.raises(ValidationError):
            ProvisionedCredential(
                principal_id="u-bad",
                secret_hash=f"pbkdf2_sha256${bad_iters}$" + low_hash.split("$", 2)[2],
            )

    # verify_api_credential must reject out-of-range or non-digit iterations BEFORE calling pbkdf2_hmac
    pbkdf2_called = False

    def _fail_pbkdf2(*args, **kwargs):
        nonlocal pbkdf2_called
        pbkdf2_called = True
        raise AssertionError("pbkdf2_hmac must not be invoked for invalid iteration counts")

    monkeypatch.setattr("app.api.auth.hashlib.pbkdf2_hmac", _fail_pbkdf2)
    for bad_iter_str in (
        str(MIN_PBKDF2_ITERATIONS - 1),
        str(MAX_PBKDF2_ITERATIONS + 1),
        "+100000",
        "100_000",
    ):
        bad_hash = f"pbkdf2_sha256${bad_iter_str}$" + low_hash.split("$", 2)[2]
        assert verify_api_credential("secret", bad_hash) is False
    assert pbkdf2_called is False


@pytest.mark.asyncio
async def test_token_endpoint_offloads_to_bounded_executor(tmp_path, monkeypatch):
    """POST /api/v1/auth/token offloads PBKDF2 verification onto bounded worker threads without early exit."""
    import asyncio
    import threading
    from app.api.auth import AUTH_VERIFY_MAX_WORKERS, _AUTH_VERIFY_EXECUTOR
    import app.api.auth as auth_mod

    assert _AUTH_VERIFY_EXECUTOR._max_workers == AUTH_VERIFY_MAX_WORKERS

    observed_threads: list[str] = []
    verified_hashes: list[str] = []
    orig_verify = auth_mod.verify_api_credential

    def _spy_verify(api_key: str, secret_hash: str) -> bool:
        observed_threads.append(threading.current_thread().name)
        verified_hashes.append(secret_hash)
        return orig_verify(api_key, secret_hash)

    monkeypatch.setattr(auth_mod, "verify_api_credential", _spy_verify)
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings)
    main_thread_name = threading.current_thread().name

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        responses = await asyncio.gather(
            *[
                client.post("/api/v1/auth/token", json={"api_key": "alice-secret-key"})
                for _ in range(AUTH_VERIFY_MAX_WORKERS)
            ]
        )

    assert all(r.status_code == 200 for r in responses)
    assert all(name.startswith("auth-pbkdf2") and name != main_thread_name for name in observed_threads)
    # 4 requests x 2 configured credentials = 8 checks (no early exit on first match)
    assert len(verified_hashes) == 8


@pytest.mark.asyncio
async def test_auth_admission_rejects_excess_concurrent_requests_with_503(tmp_path, monkeypatch):
    """At most 4 PBKDF2 jobs run concurrently; a 5th fails immediately with 503 and capacity recovers."""
    import asyncio
    import threading
    from app.api.auth import AUTH_VERIFY_MAX_INFLIGHT, _AUTH_ADMISSION
    import app.api.auth as auth_mod

    assert AUTH_VERIFY_MAX_INFLIGHT == 4
    entered_count = 0
    count_lock = threading.Lock()
    all_four_entered = threading.Event()
    release_workers = threading.Event()
    orig_auth = auth_mod.authenticate_provisioned_credential

    def _blocking_auth(api_key, credentials):
        nonlocal entered_count
        with count_lock:
            entered_count += 1
            if entered_count == AUTH_VERIFY_MAX_INFLIGHT:
                all_four_entered.set()
        release_workers.wait(timeout=5.0)
        return orig_auth(api_key, credentials)

    monkeypatch.setattr(auth_mod, "authenticate_provisioned_credential", _blocking_auth)
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        inflight_tasks = [
            asyncio.create_task(client.post("/api/v1/auth/token", json={"api_key": "alice-secret-key"}))
            for _ in range(AUTH_VERIFY_MAX_INFLIGHT)
        ]
        try:
            assert await asyncio.to_thread(all_four_entered.wait, 5.0)
            assert _AUTH_ADMISSION.inflight == AUTH_VERIFY_MAX_INFLIGHT

            rejected = await client.post("/api/v1/auth/token", json={"api_key": "alice-secret-key"})
            assert rejected.status_code == 503
            assert "Retry-After" in rejected.headers
        finally:
            release_workers.set()

        responses = await asyncio.gather(*inflight_tasks)
        assert all(r.status_code == 200 for r in responses)
        assert _AUTH_ADMISSION.inflight == 0

        after_resp = await client.post("/api/v1/auth/token", json={"api_key": "alice-secret-key"})
        assert after_resp.status_code == 200
        assert _AUTH_ADMISSION.inflight == 0


@pytest.mark.asyncio
async def test_auth_admission_releases_capacity_after_exception(tmp_path, monkeypatch):
    """Admission slot is released when worker verification raises an exception."""
    from app.api.auth import _AUTH_ADMISSION, authenticate_provisioned_credential_async
    import app.api.auth as auth_mod

    def _boom(api_key, credentials):
        raise RuntimeError("unexpected crypto failure")

    monkeypatch.setattr(auth_mod, "authenticate_provisioned_credential", _boom)
    settings = _make_settings(tmp_path)
    assert _AUTH_ADMISSION.inflight == 0

    with pytest.raises(RuntimeError, match="unexpected crypto failure"):
        await authenticate_provisioned_credential_async("alice-secret-key", settings.api_credentials)

    assert _AUTH_ADMISSION.inflight == 0


@pytest.mark.asyncio
async def test_auth_admission_cancellation_holds_slot_until_worker_exits(tmp_path, monkeypatch):
    """Cancelling the awaiting task does not release capacity while PBKDF2 continues running."""
    import asyncio
    import threading
    from app.api.auth import _AUTH_ADMISSION, authenticate_provisioned_credential_async
    import app.api.auth as auth_mod

    worker_started = threading.Event()
    allow_finish = threading.Event()
    worker_finished = threading.Event()
    orig_auth = auth_mod.authenticate_provisioned_credential

    def _slow_auth(api_key, credentials):
        worker_started.set()
        allow_finish.wait(timeout=5.0)
        try:
            return orig_auth(api_key, credentials)
        finally:
            worker_finished.set()

    monkeypatch.setattr(auth_mod, "authenticate_provisioned_credential", _slow_auth)
    settings = _make_settings(tmp_path)

    task = asyncio.create_task(
        authenticate_provisioned_credential_async("alice-secret-key", settings.api_credentials)
    )
    try:
        assert await asyncio.to_thread(worker_started.wait, 5.0)
        assert _AUTH_ADMISSION.inflight == 1

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Worker is still blocked; admission slot MUST remain held
        assert not worker_finished.is_set()
        assert _AUTH_ADMISSION.inflight == 1
    finally:
        allow_finish.set()

    assert await asyncio.to_thread(worker_finished.wait, 5.0)
    # Give worker's finally block a brief moment to execute after setting worker_finished
    for _ in range(50):
        if _AUTH_ADMISSION.inflight == 0:
            break
        await asyncio.sleep(0.01)
    assert _AUTH_ADMISSION.inflight == 0
