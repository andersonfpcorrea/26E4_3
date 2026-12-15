---
synthetic: true
cause: latency-flag
date: 2026-05-04
service: orders
impact: 20% of checkouts took over 600 ms for 52 minutes; latency budget down to 61%
---
# Postmortem: slow checkouts after enabling slow_inventory

Cause key: `latency-flag`. Synthetic example written for training the responder.

## Impact

One in five checkouts exceeded the 300 ms latency objective for 52 minutes. No errors were
returned; availability stayed within objective.

## Timeline (UTC)

- 09:30 Flag `slow_inventory` turned on for 100% of traffic to test real-time stock checks.
- 09:41 Slow-burn alert on checkout-latency, later fast burn.
- 10:05 First responder suspected the 09:15 deploy and prepared a rollback.
- 10:14 BubbleUp on the latency SLO showed `fault_flags=slow_inventory` at the top and no
  `build_id` lift; rollback cancelled.
- 10:22 Flag turned off; latency recovered on the next requests.

## Root cause

The inventory service called synchronously behind `slow_inventory` has a p50 of 450 ms. The
flag went from 0% to 100% in one step, skipping the gradual rollout.

## Actions

- Enforce gradual flag rollouts in AppConfig deployment strategies.
- Add a 150 ms timeout and fallback to the inventory call.
- Check recent flag changes before suspecting a deploy (alarm triage runbook).
