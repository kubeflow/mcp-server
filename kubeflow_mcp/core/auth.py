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

"""HTTP transport authentication for kubeflow-mcp.

Two modes, selected by config:

1. **API key** (``auth_token``): Simple bearer token comparison for dev/staging.
   Set via ``--auth-token``, ``KUBEFLOW_MCP_AUTH_TOKEN``, or config file.

2. **JWT** (``issuer`` + ``audience``): Production-grade JWT verification via
   FastMCP's ``JWTVerifier``. Checks the signature against the JWKS, the issuer,
   the audience, and that the token carries an ``exp`` that has not passed.
   ``issuer`` and ``audience`` are always required: without them every token
   the identity provider signs, for any application, would be accepted. The
   JWKS comes from ``jwks_uri`` when set, otherwise from the issuer's OpenID
   configuration, read once at startup; if that fails the server refuses to
   start rather than run without the checks. With ``public_url`` also set, the
   server publishes OAuth Protected Resource Metadata (RFC 9728) naming ``issuer`` as its
   authorization server, and points to it from every 401, so MCP clients can
   find the identity provider and sign the user in themselves.

Ignored when ``transport=stdio`` (stdio inherits OS-level security).
"""

from __future__ import annotations

import hmac
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx2
from fastmcp.server.auth import AccessToken, AuthProvider, RemoteAuthProvider, TokenVerifier
from fastmcp.server.auth.providers.jwt import JWTVerifier
from joserfc.errors import JoseError
from joserfc.jwt import JWTClaimsRegistry

if TYPE_CHECKING:
    from kubeflow_mcp.core.config import AuthConfig

logger = logging.getLogger(__name__)

# FastMCP checks ``exp`` only when the token has one and never looks at ``nbf``,
# so a token without ``exp`` would never expire. Allow a minute of clock skew.
_TIME_CLAIMS = JWTClaimsRegistry(leeway=60, exp={"essential": True})

# Bounds how long startup waits on a slow or unreachable identity provider.
_DISCOVERY_TIMEOUT_SECONDS = 10

# Scheme, host and optional port only. Anything after them would end up inside the
# published resource URL, which then matches no client request.
_PUBLIC_URL = re.compile(r"https?://[^\s/?#@\\]+/?", re.IGNORECASE)


def discover_jwks_uri(issuer: str) -> str:
    """Read ``jwks_uri`` from the issuer's OpenID configuration (OIDC Discovery 1.0).

    Raises:
        ValueError: the document cannot be read, names a different issuer, or has no
            ``jwks_uri``. The server then refuses to start instead of running without
            the JWT checks the operator asked for.
    """
    url = f"{issuer.rstrip('/')}/.well-known/openid-configuration"
    hint = "Set KUBEFLOW_MCP_JWKS_URI to skip discovery, or check KUBEFLOW_MCP_JWT_ISSUER."
    try:
        response = httpx2.get(url, timeout=_DISCOVERY_TIMEOUT_SECONDS)
        response.raise_for_status()
        doc = response.json()
    except (httpx2.HTTPError, httpx2.InvalidURL, ValueError) as e:
        raise ValueError(f"OIDC discovery failed: could not read {url} ({e}). {hint}") from e

    if not isinstance(doc, dict):
        raise ValueError(f"OIDC discovery failed: {url} is not a JSON object. {hint}")
    # OIDC Discovery requires an exact match, and so does the verifier's ``iss`` check:
    # tolerating a trailing slash here would start a server that rejects every token.
    if doc.get("issuer") != issuer:
        raise ValueError(
            f"OIDC discovery failed: {url} names issuer {doc.get('issuer')!r}, "
            f"not {issuer!r}. {hint}"
        )
    jwks_uri = doc.get("jwks_uri")
    if not isinstance(jwks_uri, str) or not jwks_uri.startswith(("https://", "http://")):
        raise ValueError(f"OIDC discovery failed: {url} has no valid jwks_uri. {hint}")
    return jwks_uri


@dataclass
class AuthContext:
    """Authentication context for requests."""

    user: str | None = None
    groups: list[str] | None = None
    impersonate: str | None = None


class APIKeyVerifier(TokenVerifier):
    """Simple bearer token verifier for dev/staging deployments.

    Compares the incoming ``Authorization: Bearer <token>`` header against
    a pre-shared secret using constant-time comparison.
    """

    def __init__(self, expected_token: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._expected = expected_token

    async def verify_token(self, token: str) -> AccessToken | None:
        if hmac.compare_digest(token.encode(), self._expected.encode()):
            return AccessToken(
                token=token,
                client_id="api-key",
                scopes=[],
                claims={"auth_method": "api_key"},
            )
        return None


class StrictJWTVerifier(JWTVerifier):
    """``JWTVerifier`` that also rejects tokens with no ``exp``, or before ``nbf``/``iat``."""

    async def load_access_token(self, token: str) -> AccessToken | None:
        access = await super().load_access_token(token)
        if access is None:
            return None
        try:
            _TIME_CLAIMS.validate(access.claims)
        except JoseError as e:
            logger.warning(
                "Bearer token rejected for client %s: %s",
                access.client_id,
                e.description or e.error,
            )
            return None
        return access


def build_auth_provider(auth_config: AuthConfig) -> AuthProvider | None:
    """Build the appropriate auth provider from config, or None if auth is disabled.

    Raises:
        ValueError: ``jwks_uri`` or ``issuer`` is set without both ``issuer`` and
            ``audience``, OIDC discovery of the JWKS fails, or ``public_url`` is set
            without JWT auth or is more than a scheme, host and port.
    """
    if auth_config.public_url and not _PUBLIC_URL.fullmatch(auth_config.public_url):
        # The value is left out of the message because it may contain credentials.
        raise ValueError(
            "KUBEFLOW_MCP_PUBLIC_URL (auth.public_url) must be only the scheme, host and port "
            "clients use (for example https://mcp.example.com), without a path, query, fragment "
            "or credentials: the server appends /mcp itself."
        )
    # Setting either one asks for JWT auth. Before discovery, an issuer without a
    # jwks_uri was ignored and the server could start with no auth at all.
    jwt_requested = bool(auth_config.jwks_uri or auth_config.issuer)
    if auth_config.public_url and not jwt_requested:
        raise ValueError(
            "KUBEFLOW_MCP_PUBLIC_URL (auth.public_url) only works with JWT auth: it publishes "
            "the JWT issuer as the server's authorization server. Set KUBEFLOW_MCP_JWT_ISSUER "
            "and KUBEFLOW_MCP_JWT_AUDIENCE, or unset it."
        )

    if jwt_requested:
        if not (auth_config.issuer and auth_config.audience):
            raise ValueError(
                "JWT auth needs an issuer and an audience: set KUBEFLOW_MCP_JWT_ISSUER and "
                "KUBEFLOW_MCP_JWT_AUDIENCE (or auth.issuer and auth.audience in the config "
                "file). Without them the server accepts any token the JWKS signs, including "
                "tokens issued to other applications."
            )

        # An explicit jwks_uri wins, so deployments that set one make no new request.
        jwks_uri = auth_config.jwks_uri or discover_jwks_uri(auth_config.issuer)
        logger.info(
            "HTTP auth: JWT verification via %s (issuer=%s, audience=%s%s)",
            jwks_uri,
            auth_config.issuer,
            auth_config.audience,
            "" if auth_config.jwks_uri else ", discovered from the issuer",
        )
        verifier = StrictJWTVerifier(
            jwks_uri=jwks_uri,
            issuer=auth_config.issuer,
            audience=auth_config.audience,
        )
        if not auth_config.public_url:
            return verifier
        logger.info(
            "HTTP auth: publishing OAuth protected resource metadata for %s",
            auth_config.public_url,
        )
        # Token checks stay in StrictJWTVerifier; this only adds the metadata route and the
        # resource_metadata hint on 401 responses.
        return RemoteAuthProvider(
            token_verifier=verifier,
            authorization_servers=[auth_config.issuer],
            base_url=auth_config.public_url,
        )

    if auth_config.auth_token:
        logger.info("HTTP auth: API key verification enabled")
        return APIKeyVerifier(expected_token=auth_config.auth_token)

    return None
