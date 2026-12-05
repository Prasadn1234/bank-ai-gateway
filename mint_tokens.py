"""Print demo tokens for curl. Run: python mint_tokens.py"""
from gateway.fixtures import ANALYST, WORKLOAD

print(f"export WORKLOAD_TOKEN={WORKLOAD}")
print(f"export USER_TOKEN={ANALYST}")
