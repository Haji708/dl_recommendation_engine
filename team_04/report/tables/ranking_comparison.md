# Ranking Comparison (val)

| Run | Family | Objective / Loss | MAP@12 | NDCG@12 | Recall@12 | Train (s) | Predict (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| blend_rrf_locked | ensemble | rrf(w=0.80) | 0.03059 | 0.04466 | 0.06052 | 0.0 | 0.0 |
| lgbm_lambdarank | lightgbm | lambdarank | 0.03047 | 0.04449 | 0.06052 | 44.6 | 23.5 |
| neural_listnet | neural | listnet | 0.02926 | 0.04305 | 0.05914 | 88.0 | 11.2 |

## MAP@12 by User Activity & Cold-Start Slice

| Run | 0 (cold) | 1-4 | 5-19 | 20+ | is_cold_user=true | is_cold_user=false |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blend_rrf_locked | 0.00883 | 0.03972 | 0.03262 | 0.03162 | 0.00883 | 0.03235 |
| lgbm_lambdarank | 0.00802 | 0.03859 | 0.03249 | 0.03167 | 0.00802 | 0.03229 |
| neural_listnet | 0.00824 | 0.03781 | 0.03183 | 0.03009 | 0.00824 | 0.03096 |

## Top-12 Agreement (LightGBM vs Neural)

| Model A | Model B | Users | Mean Jaccard@12 | Overlap@12 | Top-1 Agreement |
| --- | --- | ---: | ---: | ---: | ---: |
| lgbm_lambdarank | neural_listnet | 72,019 | 0.4158 | 0.5739 | 0.4770 |
