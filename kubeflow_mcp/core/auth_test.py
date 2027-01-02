# Copyright The Kubeflow Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for core/auth.py — API key verifier, auth provider builder, JWT checks."""

from __future__ import annotations

import time
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from fastmcp.server.auth import RemoteAuthProvider
from fastmcp.server.auth.providers.jwt import JWTVerifier
from joserfc import jwk, jwt
from starlette.testclient import TestClient

from kubeflow_mcp.core.auth import (
    APIKeyVerifier,
    AuthContext,
    StrictJWTVerifier,
    build_auth_provider,
)
from kubeflow_mcp.core.config import AuthConfig
from kubeflow_mcp.core.server import create_server

ISSUER = "https://idp.example.com"
AUDIENCE = "kubeflow-mcp"
PUBLIC_URL = "https://mcp.example.com"
METADATA_PATH = "/.well-known/oauth-protected-resource/mcp"
SIGNING_KEY = jwk.RSAKey.generate_key(2048, parameters={"kid": "test-key"})
OTHER_KEY = jwk.RSAKey.generate_key(2048, parameters={"kid": "test-key"})

# Tokens the server must refuse even though the JWKS key signed them.
REJECTED_CLAIMS = [
    pytest.param({"aud": "grafana"}, id="issued-for-another-app"),
    pytest.param({"aud": None}, id="no-audience"),
    pytest.param({"iss": "https://other-tenant.example.com"}, id="other-issuer"),
    pytest.param({"iss": None}, id="no-issuer"),
    pytest.param({"exp": None}, id="no-expiry"),
    pytest.param({"exp": int(time.time()) - 600}, id="expired"),
    pytest.param({"nbf": int(time.time()) + 3600}, id="not-yet-valid"),
    pytest.param({"iat": int(time.time()) + 3600}, id="issued-in-the-future"),
]


def _token(key: jwk.RSAKey = SIGNING_KEY, **claims: object) -> str:
    """RS256 token for ISSUER/AUDIENCE; a claim set to None is left out."""
    now = int(time.time())
    body = {"sub": "alice", "iss": ISSUER, "aud": AUDIENCE, "iat": now, "exp": now + 300}
    body.update(claims)
    body = {k: v for k, v in body.items() if v is not None}
    return jwt.encode({"alg": "RS256", "kid": "test-key"}, body, key, algorithms=["RS256"])


@pytest.fixture
def jwt_verifier():
    """The verifier build_auth_provider returns, with the JWKS fetch stubbed out."""
    provider = build_auth_provider(
        AuthConfig(jwks_uri="https://idp.example.com/jwks", issuer=ISSUER, audience=AUDIENCE)
    )
    public_pem = SIGNING_KEY.as_pem(private=False)
    with patch.object(provider, "_get_verification_key", AsyncMock(return_value=public_pem)):
        yield provider


class TestAPIKeyVerifier:
    async def test_accepts_valid_token(self):
        verifier = APIKeyVerifier(expected_token="test-secret")
        result = await verifier.verify_token("test-secret")
        assert result is not None
        assert result.client_id == "api-key"

    async def test_rejects_invalid_token(self):
        verifier = APIKeyVerifier(expected_token="test-secret")
        result = await verifier.verify_token("wrong-token")
        assert result is None

    async def test_rejects_non_ascii_token(self):
        verifier = APIKeyVerifier(expected_token="test-secret")
        result = await verifier.verify_token("café")
        assert result is None

    async def test_accepts_valid_non_ascii_token(self):
        verifier = APIKeyVerifier(expected_token="café")
        result = await verifier.verify_token("café")
        assert result is not None
        assert result.client_id == "api-key"

    async def test_rejects_mismatched_non_ascii_token(self):
        verifier = APIKeyVerifier(expected_token="café")
        result = await verifier.verify_token("fancé")
        assert result is None

    async def test_constant_time_comparison(self):
        verifier = APIKeyVerifier(expected_token="correct-token")
        result = await verifier.verify_token("wrong-length")
        assert result is None

    async def test_empty_token_rejection(self):
        verifier = APIKeyVerifier(expected_token="test-secret")
        result = await verifier.verify_token("")
        assert result is None

    @patch("hmac.compare_digest", return_value=True)
    async def test_timing_safe_comparison(self, mock_compare):
        verifier = APIKeyVerifier(expected_token="test-secret")
        await verifier.verify_token("test-secret")
        mock_compare.assert_called_once_with(b"test-secret", b"test-secret")


class TestBuildAuthProvider:
    def test_returns_none_when_no_auth(self):
        config = AuthConfig()
        assert build_auth_provider(config) is None

    def test_returns_api_key_verifier(self):
        config = AuthConfig(auth_token="my-token")
        provider = build_auth_provider(config)
        assert isinstance(provider, APIKeyVerifier)

    def test_returns_jwt_verifier(self):
        config = AuthConfig(
            jwks_uri="https://example.com/jwks.json", issuer=ISSUER, audience=AUDIENCE
        )
        provider = build_auth_provider(config)

        assert isinstance(provider, StrictJWTVerifier)
        assert isinstance(provider, JWTVerifier)
        assert provider.jwks_uri == "https://example.com/jwks.json"
        assert provider.issuer == ISSUER
        assert provider.audience == AUDIENCE

    def test_jwks_uri_takes_precedence(self):
        config = AuthConfig(
            auth_token="my-token",
            jwks_uri="https://example.com/jwks.json",
            issuer=ISSUER,
            audience=AUDIENCE,
        )
        provider = build_auth_provider(config)

        assert isinstance(provider, JWTVerifier)

    @pytest.mark.parametrize(
        ("issuer", "audience"),
        [
            pytest.param(None, None, id="neither"),
            pytest.param(ISSUER, None, id="no-audience"),
            pytest.param(None, AUDIENCE, id="no-issuer"),
            pytest.param("", "", id="empty-strings"),
        ],
    )
    def test_jwks_without_issuer_and_audience_is_refused(self, issuer, audience):
        config = AuthConfig(
            jwks_uri="https://example.com/jwks.json", issuer=issuer, audience=audience
        )

        with pytest.raises(ValueError, match="KUBEFLOW_MCP_JWT_AUDIENCE") as exc:
            build_auth_provider(config)
        assert "KUBEFLOW_MCP_JWT_ISSUER" in str(exc.value)

    def test_public_url_publishes_the_issuer_and_keeps_strict_checks(self):
        config = AuthConfig(
            jwks_uri="https://example.com/jwks.json",
            issuer=ISSUER,
            audience=AUDIENCE,
            public_url=PUBLIC_URL,
        )
        provider = build_auth_provider(config)

        assert isinstance(provider, RemoteAuthProvider)
        assert isinstance(provider.token_verifier, StrictJWTVerifier)
        assert [str(s).rstrip("/") for s in provider.authorization_servers] == [ISSUER]

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(AuthConfig(public_url=PUBLIC_URL), id="no-auth"),
            pytest.param(AuthConfig(auth_token="t", public_url=PUBLIC_URL), id="api-key"),
        ],
    )
    def test_public_url_without_jwt_is_refused(self, config):
        with pytest.raises(ValueError, match="KUBEFLOW_MCP_PUBLIC_URL"):
            build_auth_provider(config)

    @pytest.mark.parametrize(
        "url",
        [
            pytest.param(f"{PUBLIC_URL}/mcp", id="mcp"),
            pytest.param(f"{PUBLIC_URL}/mcp/", id="mcp-slash"),
            pytest.param(f"{PUBLIC_URL}/prefix", id="path-prefix"),
            pytest.param(f"{PUBLIC_URL}/mcp?x=1", id="query"),
            pytest.param(f"{PUBLIC_URL}?", id="empty-query"),
            pytest.param(f"{PUBLIC_URL}#frag", id="fragment"),
            pytest.param("https://user:hunter2@mcp.example.com", id="credentials"),
            pytest.param("mcp.example.com", id="no-scheme"),
        ],
    )
    def test_public_url_with_more_than_an_origin_is_refused(self, url):
        config = AuthConfig(
            jwks_uri="https://example.com/jwks.json",
            issuer=ISSUER,
            audience=AUDIENCE,
            public_url=url,
        )
        with pytest.raises(ValueError, match="only the scheme, host and port") as exc:
            build_auth_provider(config)
        assert "hunter2" not in str(exc.value)

    @pytest.mark.parametrize(
        "url", [f"{PUBLIC_URL}/", "http://localhost:8000", "http://[::1]:8000"]
    )
    def test_public_url_with_only_an_origin_is_accepted(self, url):
        config = AuthConfig(
            jwks_uri="https://example.com/jwks.json",
            issuer=ISSUER,
            audience=AUDIENCE,
            public_url=url,
        )
        assert isinstance(build_auth_provider(config), RemoteAuthProvider)


DISCOVERY_URL = f"{ISSUER}/.well-known/openid-configuration"
DISCOVERED_JWKS = f"{ISSUER}/protocol/openid-connect/certs"


def _discovery(doc: object = None, error: Exception | None = None) -> MagicMock:
    """A stand-in for httpx2.get that serves one OpenID configuration document."""
    response = MagicMock()
    if error is not None:
        response.raise_for_status.side_effect = error
    response.json.return_value = (
        {"issuer": ISSUER, "jwks_uri": DISCOVERED_JWKS} if doc is None else doc
    )
    return MagicMock(return_value=response)


class TestOIDCDiscovery:
    """An issuer without jwks_uri reads the JWKS location from the issuer, or refuses to start."""

    def test_issuer_without_jwks_uri_discovers_it(self):
        get = _discovery()
        with patch("kubeflow_mcp.core.auth.httpx2.get", get):
            provider = build_auth_provider(AuthConfig(issuer=ISSUER, audience=AUDIENCE))

        assert isinstance(provider, StrictJWTVerifier)
        assert provider.jwks_uri == DISCOVERED_JWKS
        get.assert_called_once()
        assert get.call_args.args[0] == DISCOVERY_URL

    def test_issuer_that_ends_in_a_slash_is_discovered(self):
        get = _discovery({"issuer": f"{ISSUER}/", "jwks_uri": DISCOVERED_JWKS})
        with patch("kubeflow_mcp.core.auth.httpx2.get", get):
            provider = build_auth_provider(AuthConfig(issuer=f"{ISSUER}/", audience=AUDIENCE))

        assert provider.jwks_uri == DISCOVERED_JWKS
        assert provider.issuer == f"{ISSUER}/"
        assert get.call_args.args[0] == DISCOVERY_URL

    @pytest.mark.parametrize(
        ("configured", "named"), [(f"{ISSUER}/", ISSUER), (ISSUER, f"{ISSUER}/")]
    )
    def test_trailing_slash_mismatch_refuses_to_start(self, configured, named):
        # The verifier compares ``iss`` exactly, so this server would reject every token.
        get = _discovery({"issuer": named, "jwks_uri": DISCOVERED_JWKS})
        with (
            patch("kubeflow_mcp.core.auth.httpx2.get", get),
            pytest.raises(ValueError, match="names issuer"),
        ):
            build_auth_provider(AuthConfig(issuer=configured, audience=AUDIENCE))

    def test_explicit_jwks_uri_skips_discovery(self):
        get = _discovery()
        config = AuthConfig(
            jwks_uri="https://example.com/jwks.json", issuer=ISSUER, audience=AUDIENCE
        )
        with patch("kubeflow_mcp.core.auth.httpx2.get", get):
            provider = build_auth_provider(config)

        assert provider.jwks_uri == "https://example.com/jwks.json"
        get.assert_not_called()

    def test_issuer_without_audience_is_refused_before_any_request(self):
        get = _discovery()
        with (
            patch("kubeflow_mcp.core.auth.httpx2.get", get),
            pytest.raises(ValueError, match="KUBEFLOW_MCP_JWT_AUDIENCE"),
        ):
            build_auth_provider(AuthConfig(issuer=ISSUER))
        get.assert_not_called()

    def test_issuer_wins_over_api_key_like_jwks_uri_does(self):
        with patch("kubeflow_mcp.core.auth.httpx2.get", _discovery()):
            provider = build_auth_provider(
                AuthConfig(auth_token="t", issuer=ISSUER, audience=AUDIENCE)
            )

        assert isinstance(provider, StrictJWTVerifier)

    def test_public_url_works_with_a_discovered_jwks(self):
        config = AuthConfig(issuer=ISSUER, audience=AUDIENCE, public_url=PUBLIC_URL)
        with patch("kubeflow_mcp.core.auth.httpx2.get", _discovery()):
            provider = build_auth_provider(config)

        assert isinstance(provider, RemoteAuthProvider)
        assert provider.token_verifier.jwks_uri == DISCOVERED_JWKS

    @pytest.mark.parametrize(
        ("get", "reason"),
        [
            pytest.param(
                MagicMock(side_effect=httpx2.ConnectError("connection refused")),
                "connection refused",
                id="unreachable",
            ),
            pytest.param(
                _discovery(error=httpx2.HTTPError("404 Not Found")), "404", id="http-error"
            ),
            pytest.param(
                _discovery(error=ValueError("Expecting value")), "Expecting value", id="not-json"
            ),
            pytest.param(_discovery(["not", "an", "object"]), "not a JSON object", id="list"),
            pytest.param(
                _discovery({"issuer": "https://evil.example.com", "jwks_uri": DISCOVERED_JWKS}),
                "evil.example.com",
                id="other-issuer",
            ),
            pytest.param(_discovery({"jwks_uri": DISCOVERED_JWKS}), "names issuer", id="no-issuer"),
            pytest.param(_discovery({"issuer": ISSUER}), "no valid jwks_uri", id="no-jwks-uri"),
            pytest.param(
                _discovery({"issuer": ISSUER, "jwks_uri": "file:///etc/keys"}),
                "no valid jwks_uri",
                id="non-http-jwks-uri",
            ),
        ],
    )
    def test_discovery_failure_refuses_to_start(self, get, reason):
        with (
            patch("kubeflow_mcp.core.auth.httpx2.get", get),
            pytest.raises(ValueError, match="OIDC discovery failed") as exc,
        ):
            build_auth_provider(AuthConfig(issuer=ISSUER, audience=AUDIENCE))

        assert reason in str(exc.value)
        assert "KUBEFLOW_MCP_JWKS_URI" in str(exc.value)

    def test_malformed_issuer_url_refuses_to_start(self):
        # Not mocked: httpx2 rejects the URL before it opens a connection.
        with pytest.raises(ValueError, match="OIDC discovery failed.*Invalid port"):
            build_auth_provider(
                AuthConfig(issuer="https://keycloak.example.com:notaport", audience=AUDIENCE)
            )


class TestJWTVerification:
    async def test_accepts_token_issued_for_this_server(self, jwt_verifier):
        access = await jwt_verifier.verify_token(_token())

        assert access is not None
        assert access.subject == "alice"

    @pytest.mark.parametrize("claims", REJECTED_CLAIMS)
    async def test_rejects(self, jwt_verifier, claims):
        assert await jwt_verifier.verify_token(_token(**claims)) is None

    async def test_rejects_token_signed_by_another_key(self, jwt_verifier):
        assert await jwt_verifier.verify_token(_token(key=OTHER_KEY)) is None

    async def test_allows_small_clock_skew_on_nbf(self, jwt_verifier):
        token = _token(nbf=int(time.time()) + 30)

        assert await jwt_verifier.verify_token(token) is not None


class TestJWTOverHTTP:
    """The same checks as an MCP client sees them, through the server's HTTP app."""

    @pytest.fixture
    def client(self, jwt_verifier):
        mcp = create_server(auth_provider=jwt_verifier)
        with TestClient(mcp.http_app(transport="streamable-http")) as client:
            yield client

    @staticmethod
    def _initialize(client: TestClient, token: str | None):
        headers = {"Accept": "application/json, text/event-stream"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        return client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "auth-test", "version": "0"},
                },
            },
        )

    def test_token_issued_for_this_server_is_served(self, client):
        response = self._initialize(client, _token())

        assert response.status_code == 200
        assert '"serverInfo"' in response.text

    @pytest.mark.parametrize("claims", REJECTED_CLAIMS)
    def test_rejected_token_gets_401(self, client, claims):
        response = self._initialize(client, _token(**claims))

        assert response.status_code == 401
        assert response.headers["www-authenticate"].startswith("Bearer")
        assert "serverInfo" not in response.text

    def test_token_signed_by_another_key_gets_401(self, client):
        assert self._initialize(client, _token(key=OTHER_KEY)).status_code == 401

    def test_request_without_a_token_gets_401(self, client):
        assert self._initialize(client, None).status_code == 401

    def test_probes_stay_open(self, client):
        assert client.get("/health").status_code == 200

    def test_no_metadata_without_public_url(self, client):
        assert client.get(METADATA_PATH).status_code == 404
        assert "resource_metadata" not in self._initialize(client, None).headers["www-authenticate"]


class TestProtectedResourceMetadata:
    """With public_url set, MCP clients can find the issuer and still face the same checks."""

    @pytest.fixture
    def client(self) -> Iterator[TestClient]:
        provider = build_auth_provider(
            AuthConfig(
                jwks_uri="https://idp.example.com/jwks",
                issuer=ISSUER,
                audience=AUDIENCE,
                public_url=PUBLIC_URL,
            )
        )
        public_pem = SIGNING_KEY.as_pem(private=False)
        with patch.object(
            provider.token_verifier,
            "_get_verification_key",
            AsyncMock(return_value=public_pem),
        ):
            mcp = create_server(auth_provider=provider)
            with TestClient(mcp.http_app(transport="streamable-http")) as client:
                yield client

    def test_metadata_names_the_resource_and_the_issuer(self, client):
        response = client.get(METADATA_PATH)

        assert response.status_code == 200
        body = response.json()
        assert body["resource"] == f"{PUBLIC_URL}/mcp"
        assert [s.rstrip("/") for s in body["authorization_servers"]] == [ISSUER]

    def test_401_points_to_the_metadata(self, client):
        response = TestJWTOverHTTP._initialize(client, None)

        assert response.status_code == 401
        assert (
            f'resource_metadata="{PUBLIC_URL}{METADATA_PATH}"'
            in response.headers["www-authenticate"]
        )

    def test_token_issued_for_this_server_is_served(self, client):
        response = TestJWTOverHTTP._initialize(client, _token())

        assert response.status_code == 200
        assert '"serverInfo"' in response.text

    @pytest.mark.parametrize("claims", REJECTED_CLAIMS)
    def test_rejected_token_still_gets_401(self, client, claims):
        assert TestJWTOverHTTP._initialize(client, _token(**claims)).status_code == 401

    def test_probes_stay_open(self, client):
        assert client.get("/health").status_code == 200


class TestAuthContext:
    def test_defaults(self):
        ctx = AuthContext()
        assert ctx.user is None
        assert ctx.groups is None
        assert ctx.impersonate is None
