---
cause: bad-deploy
service: orders
---
# Runbook: roll back a bad deploy of orders

Cause key: `bad-deploy`.

## Symptoms

- The checkout-availability SLO burns fast (1 h and 5 min burn rate at or above 14.4) shortly after a release.
- 5xx errors on `POST /checkout` concentrate on one `build_id`, often for a single `customer_tier`.
- Latency and DynamoDB outcomes look normal; `ddb_outcome` stays `ok`.

## Diagnostic queries

1. `budget_status(slo="checkout-availability")` to confirm the burn and the budget left.
2. `list_deploys(service="orders")` and compare the newest deploy time with the burn start.
3. `bubbleup(slo="checkout-availability")`: a bad deploy shows `build_id` of the new release at the top with lift near 1.
4. `query_events` over the last 30 minutes with `filters={"status": "500"}` and `group_by=["build_id", "error_type"]` to read the error signature.

## Recommended action

Roll back the bad deploy: `rollback(service="orders")`. On AWS Lambda a rollback moves the
`live` alias back to the previous published function version, so it takes effect within
seconds and needs no rebuild. Rolling back the alias is the fastest, safest mitigation for a
bad deploy; do not try to fix forward during an active fast burn.

After the rollback, freeze deploys (`deploy_freeze(service="orders", on=true)`) until the
faulty build is fixed, then run `verify(slo="checkout-availability", since=<rollback time>)`.
The rollback is verified when the post-action 5-minute burn rate is below 6.

## Do not

- Do not toggle feature flags or change concurrency for a bad deploy; neither touches the faulty code.
- Do not roll back twice in a row without checking which build is now serving.
