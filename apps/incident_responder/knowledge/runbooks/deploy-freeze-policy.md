---
service: orders
---
# Runbook: deploy freeze policy

A deploy freeze blocks new releases of a service while an incident is open or while its
error budget is exhausted. It is a low-risk, reversible control:
`deploy_freeze(service="orders", on=true)` blocks the pipeline and
`deploy_freeze(service="orders", on=false)` lifts the block.

## When to freeze

- Immediately after rolling back a bad deploy (cause key `bad-deploy`), so the faulty build
  is not redeployed by an automatic pipeline.
- When the error budget of any orders SLO is exhausted (budget remaining at 0), per the error
  budget policy.
- During an active fast burn whose cause is still unknown, to keep changes from confounding
  the investigation.

## When not to freeze

- For a pure capacity or DynamoDB throttling incident when the fix is a configuration change
  that does not go through the deploy pipeline.
- When the fix itself is a deploy: freeze everything else, but let the fix through with an
  explicit exception approved by the on-call engineer.

## Lifting the freeze

Lift the freeze when the incident is resolved, the fix is deployed and verified, and the
error budget is above zero again. Record who lifted it and why. Security patches may bypass
the freeze with approval of the on-call engineer and the service owner.

## Diagnostic queries

`list_deploys(service="orders")` shows what is serving; `budget_status` for each SLO shows
whether the budget policy requires a freeze.
