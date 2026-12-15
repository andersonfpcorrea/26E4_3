---
service: orders
---
# Runbook: alarm triage and the core analysis loop

Use this runbook first for any orders alarm. It decides whether there is an incident and
which cause runbook applies. Canonical cause keys: `bad-deploy`, `latency-flag`,
`ddb-throttle`, `capacity`, `no-incident`, `unknown`.

## 1. Is it real?

Run `budget_status` for the alarming SLO. If neither fast burn nor slow burn is active, the
alarm is noise: cause `no-incident`. Close it, note the trigger and tune the alarm; take no
remediation action.

## 2. The core analysis loop

Debug from the data, not from guesses:

1. Start from the symptom: the bad events of the alarming SLO in the last 30 minutes.
2. `bubbleup(slo=<name>)` compares them with the baseline before and ranks the dimensions
   that differ most (`build_id`, `customer_tier`, `fault_flags`, `ddb_outcome`, `cold_start`).
3. Form a hypothesis from the top contributions, then test it with a focused
   `query_events` (filter on the suspect value, group by another dimension).
4. Repeat until one hypothesis explains most of the bad events.

## 3. Map to a cause

- `build_id` of the newest deploy at the top: `bad-deploy`, use the rollback runbook.
- `fault_flags` at the top, no build lift: `latency-flag`, use the feature flag runbook.
- `ddb_outcome=throttled` at the top: `ddb-throttle`, use the DynamoDB runbook.
- `cold_start` and Lambda throttles: `capacity`, use the concurrency runbook.
- Nothing explains the bad events: `unknown`. Escalate to the on-call engineer with the
  evidence gathered; do not guess an action.

## 4. Act and verify

Apply one mitigation at a time and run `verify` before the next one.
