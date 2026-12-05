"""Sample tokens and a credit-memo request, shared by the demo and the tests (sample data)."""
from .auth import make_token

WORKLOAD = make_token("credit-memo-svc", "workload")
OTHER_WORKLOAD = make_token("intranet-assistant", "workload")
ANALYST = make_token("analyst-042", "user", ["credit-analyst", "employee", "pii:view"])
ANALYST_NO_PII = make_token("analyst-077", "user", ["credit-analyst", "employee"])
EMPLOYEE = make_token("emp-311", "user", ["employee"])

DOCS = [
    {"id": "fs-fy2026", "text": "Audited statements FY2026. Revenue rose to INR 412 crore from INR 365 crore. "
                                "Net debt to EBITDA was 2.1x."},
    {"id": "bureau-2026-11", "text": "Bureau report November 2026. No defaults in 36 months. "
                                     "Borrower PAN ABCDE1234F, account 001234567890."},
]


def headers(workload=WORKLOAD, user=ANALYST, use_case="credit-memo-drafting") -> dict:
    h = {"Authorization": f"Bearer {workload}", "X-Use-Case": use_case}
    if user:
        h["X-User-Assertion"] = user
    return h


def body(prompt="Draft a credit memo for borrower PAN ABCDE1234F, account 001234567890.", docs=None, **kw) -> dict:
    return {"messages": [{"role": "user", "content": prompt}], "x_documents": DOCS if docs is None else docs, **kw}
