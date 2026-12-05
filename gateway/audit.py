"""Two sinks with different purposes.

AuditStore: the regulator-facing record. Full payload and every version needed to
reconstruct the decision. In production: encrypted with a KMS envelope key, written to
WORM storage, retained per policy, readable only by audit roles.

Observability: operational telemetry (OpenTelemetry in production). Hashes and metrics
only, never the payload.
"""
from __future__ import annotations

import hashlib
import json
import logging

log = logging.getLogger("gateway")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class AuditStore:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def write(self, record: dict) -> None:
        self.records.append(record)


class Observability:
    def __init__(self) -> None:
        self.spans: list[dict] = []

    def emit(self, span: dict) -> None:
        self.spans.append(span)
        log.info(json.dumps(span))
