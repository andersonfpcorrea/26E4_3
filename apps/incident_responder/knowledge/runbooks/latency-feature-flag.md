---
cause: latency-flag
service: orders
---
# Runbook: latency caused by a feature flag

Cause key: `latency-flag`.

## Symptoms

- The checkout-latency SLO (300 ms threshold) burns while availability stays healthy.
- Slow requests carry a value in `fault_flags`, for example `slow_inventory`, and are spread across every build and tier.
- No deploy lines up with the start of the burn; a flag change does.

## Diagnostic queries

1. `budget_status(slo="checkout-latency")`.
2. `get_flags(service="orders")` and look for a flag that was turned on recently.
3. `bubbleup(slo="checkout-latency")`: a flag-driven regression puts `fault_flags` at the top while `build_id` shows no lift.
4. `query_events` with `group_by=["fault_flags"]` for the last 30 minutes to measure the share of slow requests per flag.

## Recommended action

Turn the offending flag off: `set_flag(service="orders", flag="<flag>", value=false)`. Flags
in orders are read on every invocation from AWS AppConfig, so the change applies to the next
request without a deploy. Then `verify(slo="checkout-latency", since=<change time>)`.

If several flags changed together, turn off the most recent one first and verify before
touching the next. Record the flag, owner and time in the incident channel.

## Do not

- Do not roll back the deploy: the code is fine, the flag path is slow.
- Do not raise concurrency to hide latency; it increases DynamoDB pressure.
