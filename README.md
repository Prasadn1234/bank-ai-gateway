# Bank AI Gateway (demo)

A working reference implementation of an enterprise AI gateway: the single policy enforcement point every model call in a bank passes through. Guardrails and models are stubs with realistic interfaces and failure modes, so the control logic can be run, tested and demonstrated on a laptop.

```
POST /v1/chat/completions          OpenAI-compatible
  Authorization:    Bearer <workload token>
  X-User-Assertion: <on-behalf-of user token>
  X-Use-Case:       credit-memo-drafting
```

## Request pipeline

| Stage | What it does | On failure |
|---|---|---|
| 0 Edge | Trace ID, size limit, overall deadline (middleware) | 413 |
| 1 AuthN / AuthZ | Verifies workload **and** user tokens; workload must be on the use case's allow-list (the header is never trusted alone); user needs the entitlement; policy pinned by version | 401 / 403 |
| 2 Admission | Kill switch, rate limit, budget **reserved before** the call | 503 / 429 |
| 3 Input guardrails | Topic filter; injection check on the prompt and **separately on retrieved documents**; reversible PII tokenization | 422 |
| 4 Route | Models named by the policy **and** approved for its data class, region and evals; a misconfigured external fallback is excluded | 503 |
| 5 Invoke | Per-attempt timeout within the deadline, retry with jitter on 5xx/timeouts, circuit breaker per model, fallback in order | 503 / 504 |
| 6 Output guardrails | Safety, raw-PII leak, citations, numeric grounding against sources; re-identify only for users with `pii:view`; stamp as AI draft. Fail closed | 422 |
| 7 Record | Audit store: full payload + policy/model versions + user, including **blocked** attempts. Observability: hash and metrics only | |
| 8 Settle | Budget settled at actual cost (blocked requests charge nothing); `X-Trace-Id`, `X-Model-Used`, `X-Policy-Version`, `X-Guardrail-Summary` | 200 |

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python demo.py
```

`demo.py` prints eight scenarios: happy path, self-asserted use case, missing entitlement, injection in a retrieved document, in-region fallback, fail-closed when only an external model is left, an invented figure, and a raw PII leak.

To call it over HTTP:

```bash
.venv/bin/uvicorn gateway.app:app --port 8088
```

```bash
eval "$(.venv/bin/python mint_tokens.py)"
curl -i localhost:8088/v1/chat/completions \
  -H "Authorization: Bearer $WORKLOAD_TOKEN" -H "X-User-Assertion: $USER_TOKEN" \
  -H "X-Use-Case: credit-memo-drafting" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Draft a credit memo for PAN ABCDE1234F"}],
       "x_documents":[{"id":"fs-fy2026","text":"Audited statements FY2026. Revenue rose to INR 412 crore."}]}'
```

## Layout

```
gateway/app.py         FastAPI app, edge middleware, the 8-stage pipeline
gateway/policy.py      YAML use-case policies (policies/*.yaml)
gateway/auth.py        Workload and on-behalf-of user tokens (HMAC demo tokens)
gateway/guardrails.py  PII vault, injection, topic, safety, citation and grounding checks
gateway/router.py      Compliant-model filter and circuit breakers
gateway/models.py      Model registry and mock endpoints (ok, error, slow, hallucinate, leak, unsafe)
gateway/limits.py      Rate limiter and reserve/settle budget
gateway/audit.py       Audit store vs observability sink
tests/                 21 tests, one per control
```

## What production would swap in

- **Identity:** JWTs from the bank's IdP (workload identity, OIDC token exchange), not HMAC demo tokens.
- **Guardrails:** trained classifiers (prompt injection, Llama Guard-style safety, PII NER) behind the same function signatures.
- **PII vault:** an HSM-backed tokenization service.
- **Limits:** Redis or a token-bucket service shared across replicas.
- **Audit:** KMS-envelope-encrypted, WORM storage with retention per policy.
- **Observability:** OpenTelemetry exporters.
- **Streaming:** disabled here on purpose. It needs chunked output guardrails, because tokens already sent can't be recalled.
- **Models:** real endpoints (vLLM in-region, Bedrock/Vertex/Azure private endpoints) behind `ModelEndpoint.complete`.

Sample data and names are illustrative.

## License

MIT. See [LICENSE](LICENSE).
