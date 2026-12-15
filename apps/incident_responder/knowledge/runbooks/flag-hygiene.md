---
service: orders
---
# Runbook: feature flag hygiene

Feature flags in orders live in AWS AppConfig and are read on every Lambda invocation. They
let us ship code dark and turn behaviour on gradually, but stale or unowned flags cause
incidents (cause key `latency-flag` is the most common one).

## Rules

1. Every flag has an owner, a ticket and an expiry date recorded in its description.
2. Turn new flags on gradually: internal customers, then 5%, 25% and 100%, checking the
   checkout-latency and checkout-availability SLOs at each step.
3. Never turn on a flag during an active incident or deploy freeze.
4. Remove a flag and its dead code path within two sprints of reaching 100%.
5. Flags that call new dependencies (inventory, pricing) must have a timeout below the
   300 ms latency SLO threshold.

## During an incident

- `get_flags(service="orders")` lists the current values. Compare them with the flag change
  history in AppConfig to find recent changes.
- `bubbleup` on the latency SLO highlights `fault_flags` when a flag path is slow.
- Turning a flag off with `set_flag(service="orders", flag=<name>, value=false)` is the
  standard mitigation; it is reversible and needs no deploy.

## Review

The service owner reviews the flag list monthly and removes expired flags. A flag that
caused an incident gets a postmortem action item to add a timeout or remove it.
