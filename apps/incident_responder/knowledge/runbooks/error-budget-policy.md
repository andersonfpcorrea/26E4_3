---
service: orders
---
# Runbook: error budget policy for orders

The orders service has two SLOs over a 30-day window: checkout-availability (99.9% of
`POST /checkout` requests succeed without a 5xx) and checkout-latency (99% complete within
300 ms). The error budget is the allowed share of bad requests: 0.1% and 1%.

## Alerting

We page on burn rate, not on raw error counts, following the multi-window, multi-burn-rate
approach of the Google SRE workbook:

- Fast burn: burn rate at or above 14.4 over both the last 1 hour and the last 5 minutes.
  At this rate 2% of the monthly budget goes in one hour. Page immediately.
- Slow burn: burn rate at or above 6 over both the last 6 hours and the last 30 minutes.
  Open a ticket and page during working hours.

`budget_status(slo=<name>)` reports both flags, the budget remaining and hours to exhaustion.

## Policy

- Budget above 25%: normal release cadence.
- Budget under 25% while burning fast: the incident is urgent. The gateway may allow
  medium-risk mitigations without notification; every action is still recorded.
- Budget exhausted: deploy freeze for orders (see the deploy freeze policy) except for
  reliability fixes, until the budget recovers above zero.

## Verification

A mitigation is verified when the burn rate over the 5 minutes after the action is below the
slow-burn threshold of 6 (`verify(slo=<name>, since=<action time>)`).
