# Evaluation results

| Model | Split | Stage | Users | MAP@12 | NDCG@12 | Recall@12 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| popularity_1w | val | rerank | 72,019 | 0.00660 | 0.01260 | 0.02091 |
| popularity_26w | val | rerank | 72,019 | 0.00270 | 0.00532 | 0.00791 |
| recent | val | rerank | 72,019 | 0.02430 | 0.03363 | 0.04440 |

## MAP@12 by user group

| Model | Split | activity_bucket=0 | activity_bucket=1-4 | activity_bucket=5-19 | activity_bucket=20+ | is_cold_user=true | is_cold_user=false | is_cold_user_window=true | is_cold_user_window=false |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| popularity_1w | val | 0.00639 (n=5,395) | 0.00798 (n=4,271) | 0.00853 (n=14,465) | 0.00593 (n=47,888) | 0.00639 (n=5,395) | 0.00662 (n=66,624) | 0.00739 (n=12,094) | 0.00644 (n=59,925) |
| popularity_26w | val | 0.00316 (n=5,395) | 0.00290 (n=4,271) | 0.00270 (n=14,465) | 0.00263 (n=47,888) | 0.00316 (n=5,395) | 0.00266 (n=66,624) | 0.00310 (n=12,094) | 0.00262 (n=59,925) |
| recent | val | 0.00639 (n=5,395) | 0.03279 (n=4,271) | 0.02421 (n=14,465) | 0.02559 (n=47,888) | 0.00639 (n=5,395) | 0.02575 (n=66,624) | 0.00626 (n=12,094) | 0.02794 (n=59,925) |
