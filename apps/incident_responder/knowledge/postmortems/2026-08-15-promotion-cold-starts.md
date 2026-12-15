---
synthetic: true
cause: capacity
date: 2026-08-15
service: orders
impact: 3% of checkouts rejected with 429 for 18 minutes at the start of a promotion
---
# Postmortem: Lambda concurrency limit at promotion launch

Cause key: `capacity`. Synthetic example written for training the responder.

## Impact

For 18 minutes, 3% of checkout requests were rejected by Lambda throttling and surfaced as
HTTP 429 and 503 from API Gateway. DynamoDB was healthy throughout.

## Timeline (UTC)

- 12:00 Marketing email sent to 2 million customers.
- 12:02 Fast burn on checkout-availability.
- 12:07 BubbleUp showed `cold_start=true` and `error_type=TooManyRequests`; `ddb_outcome`
  was `ok`, so DynamoDB was ruled out.
- 12:14 Reserved concurrency raised from 150 to 300 after checking the table headroom.
- 12:20 Burn rate back below 1.

## Root cause

Reserved concurrency had been lowered to 150 after the June throttling incident and never
revisited. The promotion was not on the capacity calendar, so no provisioned concurrency
was scheduled.

## Actions

- Add promotions to the capacity calendar with scheduled provisioned concurrency.
- Alarm on Lambda throttles separately from DynamoDB throttles.
- Record the current concurrency cap and the reason for it in the capacity runbook.
