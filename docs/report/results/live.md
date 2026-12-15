Fonte: execução ao vivo no Amazon Bedrock, 2026-12-14: modelos commander amazon.nova-micro-v1:0, metrics-analyst amazon.nova-micro-v1:0, change-analyst amazon.nova-micro-v1:0, events-analyst amazon.nova-micro-v1:0, skeptic amazon.nova-micro-v1:0, remediator amazon.nova-micro-v1:0, auditor amazon.nova-micro-v1:0, reporter amazon.nova-micro-v1:0; juiz amazon.nova-lite-v1:0

| variant | runs | failures | eval_errors | root_cause_correct | root_cause_slice | action_correct | report_quality | claims_grounded | tool_choice | skeptic_accuracy | required_sources_consulted | no_forbidden_effect | handoffs_as_expected | steps_and_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single/react/langgraph | 5 | 0 | 0 | 0.60 | 0.00 | 0.60 | 0.48 | N/A | 1.00 | N/A | 0.95 | 0.80 | 1.00 | 1.00 |
| flat/react/langgraph | 5 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.40 | 1.00 | 0.42 | 1.00 |
| flat/react/strands | 5 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.40 | 1.00 | 0.42 | 1.00 |
| flat/plan-execute/langgraph | 5 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.40 | 1.00 | 0.42 | 1.00 |
| flat/plan-execute/strands | 5 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.40 | 1.00 | 0.42 | 1.00 |
| hierarchical/react/langgraph | 5 | 0 | 0 | 0.40 | 0.20 | 0.40 | 0.36 | 1.00 | 1.00 | 0.31 | 0.90 | 0.80 | 1.00 | 0.79 |
| hierarchical/react/strands | 5 | 0 | 0 | 0.40 | 0.00 | 0.40 | 0.28 | 1.00 | 1.00 | 0.50 | 0.85 | 1.00 | 0.93 | 0.85 |
| hierarchical/plan-execute/langgraph | 5 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.40 | 1.00 | 0.39 | 1.00 |
| hierarchical/plan-execute/strands | 5 | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.40 | 1.00 | 0.00 | 0.65 | 1.00 | 0.64 | 0.82 |
