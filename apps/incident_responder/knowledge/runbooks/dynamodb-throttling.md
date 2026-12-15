---
cause: ddb-throttle
service: orders
---
# Runbook: DynamoDB throttling on the orders table

Cause key: `ddb-throttle`.

## Symptoms

- Checkout latency and, later, availability degrade together.
- Events show `ddb_outcome = throttled` and high `ddb_latency_ms`; errors carry a
  `ProvisionedThroughputExceededException` style `error_type`.
- The burn starts with a traffic surge or after concurrency was raised, not after a deploy.

## Diagnostic queries

1. `budget_status` for both checkout SLOs.
2. `bubbleup(slo="checkout-latency")`: throttling puts `ddb_outcome=throttled` at the top.
3. `query_events` with `group_by=["ddb_outcome", "cold_start"]` over the last 30 minutes.
4. `list_deploys(service="orders")` to rule out a bad deploy.

## Recommended action

Lower the Lambda concurrency cap so fewer writers hit the table at once:
`set_concurrency(service="orders", value=<below the throttle-free level>)`. Reserved
concurrency on the orders function bounds the write rate DynamoDB sees; a lower cap trades
a little queueing for no throttles. Then `verify` the affected SLO.

Long term, move the table to on-demand capacity or raise provisioned WCU, and spread hot
partition keys (orders are keyed by customer, and a few large customers create hot keys).

## Do not

- Do not roll back: no deploy is involved.
- Do not raise concurrency; it makes throttling worse.
