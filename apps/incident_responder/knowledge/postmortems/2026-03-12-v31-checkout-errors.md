---
synthetic: true
cause: bad-deploy
date: 2026-03-12
service: orders
impact: 4.1% of pro-tier checkouts failed for 47 minutes; 38% of the monthly availability budget spent
---
# Postmortem: checkout errors after release v31

Cause key: `bad-deploy`. Synthetic example written for training the responder.

## Impact

Pro-tier customers saw HTTP 500 on `POST /checkout` for 47 minutes. Free and enterprise
tiers were unaffected. The checkout-availability SLO burned at about 15x.

## Timeline (UTC)

- 14:02 v31 published and the `live` alias moved to it.
- 14:09 Fast-burn page for checkout-availability.
- 14:21 BubbleUp showed `build_id=v31` and `customer_tier=pro` with lift above 0.9.
- 14:44 Decision to roll back after a failed attempt to fix forward.
- 14:49 Alias rolled back to v30; burn rate fell below 1 within five minutes.

## Root cause

v31 changed the discount calculation for pro plans and dereferenced a missing pricing field
for customers on legacy contracts, raising an unhandled exception.

## What went well / badly

The data pointed at the build within 12 minutes. We lost 23 minutes trying to fix forward
during a fast burn.

## Actions

- Roll back first, fix forward later: added to the bad deploy runbook.
- Canary new versions on 5% of traffic with automatic alias rollback on 5xx.
- Contract test for legacy pricing records.
