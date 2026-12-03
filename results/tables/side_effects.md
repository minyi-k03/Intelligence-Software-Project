# 부작용 지표

| bundle | pipeline | n_executions | n_answerable | over_abstention_rate | budget_exhausted_count | truncated_count | n_parse_checked | parse_failure_count | loop_break_count | n_evidence_measured | evidence_kept_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | p0_raw | 360 | 300 | 0 | 0 | 0 | 0 | — | 0 | 0 | — |
| main | p0 | 360 | 300 | 0.57 | 0 | 0 | 0 | — | 0 | 0 | — |
| main | p1 | 360 | 300 | 0.15 | 0 | 0 | 0 | — | 0 | 0 | — |
| main | m | 360 | 300 | 0.08 | 0 | 9 | 273 | 0 | 129 | 120 | 0.875 |
| ablation | m | 120 | 100 | 0.08 | 0 | 3 | 91 | 0 | 44 | 40 | 0.875 |
| ablation | m_minus_cap | 120 | 100 | 0.07 | 0 | 0 | 95 | 0 | 4 | 40 | 0.85 |
| ablation | m_minus_compress | 120 | 100 | 0.06 | 0 | 3 | 87 | 0 | 42 | 40 | 1 |
| ablation | m_minus_judge | 120 | 100 | 0.06 | 0 | 3 | 124 | 0 | 50 | 40 | 0.85 |
| ablation | m_minus_loop_breaker | 120 | 100 | 0.11 | 0 | 3 | 91 | 0 | 0 | 40 | 0.875 |
| ablation | m_minus_requery | 120 | 100 | 0.16 | 0 | 3 | 80 | 0 | 42 | 40 | 0.875 |
| ablation | m_minus_router | 120 | 100 | 0.41 | 0 | 0 | 132 | 0 | 2 | 40 | 0.875 |
