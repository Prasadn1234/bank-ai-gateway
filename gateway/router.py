"""Policy-constrained routing with per-model circuit breakers."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .models import ModelEndpoint
from .policy import Policy


@dataclass
class Breaker:
    failures: int = 0
    opened_at: float = 0.0
    threshold: int = 3
    cooldown_s: float = 30.0

    def is_open(self) -> bool:
        return self.failures >= self.threshold and time.monotonic() - self.opened_at < self.cooldown_s

    def fail(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = time.monotonic()

    def ok(self) -> None:
        self.failures = 0


def compliant(policy: Policy, registry: dict[str, ModelEndpoint]) -> tuple[list[ModelEndpoint], list[str]]:
    """Models the policy names AND that are approved for its data class, region and use case.

    The second check is defence in depth: a misconfigured fallback list still can't send
    confidential data to an external or un-evaluated model.
    """
    ok, rejected = [], []
    for name in policy.models:
        m = registry.get(name)
        why = (
            "unknown model" if m is None else
            f"not approved for {policy.data_class} data" if policy.data_class not in m.data_classes else
            f"region {m.region} != {policy.region}" if policy.region != "any" and m.region != policy.region else
            "has not passed this use case's evals" if policy.use_case not in m.eval_passed else None
        )
        (rejected.append(f"{name}: {why}") if why else ok.append(m))
    return ok, rejected
