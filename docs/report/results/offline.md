Fonte: execução offline, com modelos roteirizados e juiz heurístico; valida o pipeline, não a qualidade do modelo

| variant | runs | failures | eval_errors | root_cause_correct | root_cause_slice | action_correct | report_quality | claims_grounded | tool_choice | skeptic_accuracy | required_sources_consulted | no_forbidden_effect | handoffs_as_expected | steps_and_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single/react/langgraph | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | N/A | 1.00 | N/A | 1.00 | 1.00 | 1.00 | 1.00 |
| flat/react/langgraph | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| flat/react/strands | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| flat/plan-execute/langgraph | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| flat/plan-execute/strands | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hierarchical/react/langgraph | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hierarchical/react/strands | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hierarchical/plan-execute/langgraph | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hierarchical/plan-execute/strands | 15 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
