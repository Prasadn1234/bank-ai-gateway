"""Workload and on-behalf-of user tokens.

Demo tokens are HMAC-signed JSON. In production these would be JWTs from the bank's
identity provider (workload identity for services, OIDC token exchange for users).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass

SECRET = os.environ.get("GATEWAY_DEMO_SECRET", "demo-only-not-a-secret").encode()


class AuthError(Exception):
    pass


@dataclass(frozen=True)
class Principal:
    sub: str
    typ: str
    entitlements: frozenset[str]


def make_token(sub: str, typ: str, entitlements: list[str] | None = None, ttl_s: int = 3600) -> str:
    body = json.dumps({"sub": sub, "typ": typ, "ent": entitlements or [], "exp": int(time.time()) + ttl_s})
    b = base64.urlsafe_b64encode(body.encode()).decode().rstrip("=")
    sig = hmac.new(SECRET, b.encode(), hashlib.sha256).hexdigest()
    return f"{b}.{sig}"


def verify(token: str | None, expected_typ: str) -> Principal:
    if not token:
        raise AuthError(f"missing {expected_typ} token")
    try:
        b, sig = token.rsplit(".", 1)
    except ValueError:
        raise AuthError("malformed token") from None
    good = hmac.new(SECRET, b.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, good):
        raise AuthError("bad signature")
    claims = json.loads(base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)))
    if claims["exp"] < time.time():
        raise AuthError("token expired")
    if claims["typ"] != expected_typ:
        raise AuthError(f"expected a {expected_typ} token")
    return Principal(claims["sub"], claims["typ"], frozenset(claims["ent"]))
