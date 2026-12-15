---
synthetic: true
cause: ddb-throttle
date: 2026-06-20
service: orders
impact: checkout latency and 2% errors for 35 minutes during a flash sale
---
# Postmortem: DynamoDB throttling during the June flash sale

Cause key: `ddb-throttle`. Synthetic example written for training the responder.

## Impact

During the flash sale, checkout requests waited on DynamoDB retries; 2% failed after retries
were exhausted. Both checkout SLOs burned fast for 35 minutes.

## Timeline (UTC)

- 18:00 Flash sale started; traffic tripled.
- 18:03 Reserved concurrency of orders raised from 200 to 600 to absorb the peak.
- 18:06 Fast burn on checkout-latency, then checkout-availability.
- 18:15 BubbleUp showed `ddb_outcome=throttled` with lift 0.8; no build or flag lift.
- 18:31 Concurrency lowered to 250; throttles stopped within a minute.
- 18:41 Burn rate below 6 on both SLOs.

## Root cause

The orders table used provisioned capacity sized for normal peaks. Raising Lambda
concurrency multiplied concurrent writers, exceeded write capacity and concentrated load on
hot partitions of large customers.

## Actions

- Switch the orders table to on-demand capacity.
- Tune Lambda concurrency and DynamoDB capacity together; document the throttle-free level.
- Add `ddb_outcome` to the default checkout dashboards.
