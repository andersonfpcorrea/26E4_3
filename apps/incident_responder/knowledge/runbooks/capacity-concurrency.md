---
cause: capacity
service: orders
---
# Runbook: Lambda capacity and concurrency limits

Cause key: `capacity`.

## Symptoms

- Requests fail fast with throttling at the Lambda layer (HTTP 429 or 503 from API Gateway)
  rather than at DynamoDB; `ddb_outcome` stays `ok`.
- `cold_start = true` is over-represented: new execution environments are being created
  as fast as the account allows.
- The burn follows a traffic peak such as a promotion, not a deploy or flag change.

## Diagnostic queries

1. `query_metrics(slo="checkout-availability")` to see the request volume in the 5 min and 1 h windows.
2. `bubbleup(slo="checkout-availability")`: capacity issues lift `cold_start` and `error_type`, not `build_id`.
3. `query_events` with `group_by=["status", "cold_start"]`.

## Recommended action

Check the cap before changing it. If the reserved concurrency of orders is below the peak,
raise it with `set_concurrency(service="orders", value=<new cap>)`, staying under the
account limit and the DynamoDB throttle-free level (see the DynamoDB throttling runbook).
Prefer provisioned concurrency on the `live` alias for planned peaks to remove cold starts.

Verify with `verify` on the affected SLO. If raising concurrency starts DynamoDB throttles,
step back to the previous cap: the two limits must be tuned together.

## Do not

- Do not roll back or toggle flags for a pure capacity problem.
