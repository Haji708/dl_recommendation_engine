# Data module (owner: Xizri Saxrayev)

Dataset: H&M Personalized Fashion Recommendations (Kaggle, 2022). Licence: Kaggle competition
data terms, non-commercial use and academic research. Images are not used.

## Build

```bash
make data-download   # needs a Kaggle token + accepted competition rules
make test            # pipeline tests on synthetic data (seconds)
make data-dev        # 5% customer sample -> data/dev/   (use this while prototyping)
make data            # full data -> data/
make eda             # split table + figures -> report/tables, report/figures
```

## Split protocol (no leakage)

| Split | Target week (7 days) | Use |
|---|---|---|
| `ranker_train` | 2020-09-02 .. 09-08 | labels for training the reranker |
| `val` | 2020-09-09 .. 09-15 | all tuning and model selection |
| `test` | 2020-09-16 .. 09-22 | final numbers only, touched once |
| `serve` | features as of 2020-09-23 | demo / API, no targets |

For a split with cutoff C, every input (history, features, sequences) uses only `t_dat < C`.

### Two-stage protocol (agree on this as a team)

| Target week | Retriever trained on | Candidates for | Reranker |
|---|---|---|---|
| `ranker_train` | `load_history("ranker_train")` | ranker_train customers | **fit** on these labels |
| `val` | `load_history("val")` | val customers | evaluate; tune hyper-parameters |
| `test` | `load_history("test")` | test customers | refit on `val` labels with the chosen hyper-parameters, evaluate once |

A retriever trained on `load_history("val")` must never generate candidates for
`ranker_train`: the ranker_train week is inside its training data, so recall looks
too good and the reranker learns to over-trust the retrieval score.
`api.check_fit(train_split, eval_split)` raises if a model would be used on an
earlier week than the one it was trained for.
`load_history(split)` returns the last `history_weeks` (default 26) weeks before C;
user/item statistics use all history before C. Dates live in `configs/data.yaml`.

## Using it

```python
from src.data import api

hist    = api.load_history("ranker_train")     # t_dat, customer_idx, article_idx, price, sales_channel_id, tx_id
targets = api.load_targets("val")              # customer_idx, articles (list), n_items, n_cold_items,
                                               # n_hist_purchases(_window), activity_bucket,
                                               # is_cold_user, is_cold_user_window
pairs   = api.load_target_pairs("val")         # customer_idx, article_idx, is_cold_item(_window)
users   = api.load_user_features("val")
items   = api.load_item_features("val")
seqs    = api.load_user_sequences("val")       # seq = last 50 article_idx, most recent LAST
X       = api.pad_sequences(seqs["seq"].to_list(), 50)   # left-padded with 0
vocab   = api.load_vocab()                     # nn.Embedding sizes, e.g. vocab["article_idx"]
cmap, amap = api.load_maps()                   # hashed IDs <-> integer indices (for the API/demo)
```

`RECSYS_DATA=dev python ...` switches every loader to the dev sample.

## Conventions

- `customer_idx`, `article_idx` and every `*_code` start at 1; **0 = padding/unknown**
  (`nn.Embedding(vocab[col], d, padding_idx=0)`). Dev and full share the same indices.
- `article_id` is a 10-character string with a leading zero (`0108775015`); never parse it as int.
- Ground truth is deduplicated: buying 2 units of an item = one relevant pair.
- Evaluation users = customers with ≥1 purchase in the target week (rows of `targets`).
- Cold user: no purchase before the cutoff. Cold item: never sold before the cutoff.
  The `*_window` variants (`is_cold_user_window`, `is_cold_item_window`) use only the
  last `history_weeks`, i.e. what the retriever actually sees. Report both.
  `activity_bucket` (0 / 1-4 / 5-19 / 20+ past purchases) is for per-group results.
- Counts are 0 without history; `days_since_*` is -1 when the event never happened.
- `item_features.sales_hist` = sales in the `history_weeks` window, for popularity-based
  negative sampling.
- Prices are already normalised by H&M (not real currency).

## Item feature columns
`article_idx`, 11 `*_code` columns (product type, group, appearance, colour ×3, department,
index, index group, section, garment group), `sales_1w`, `sales_4w`, `sales_hist`, `buyers_4w`,
`mean_price`, `days_since_first_sale`, `days_since_last_sale`, `is_cold_item`.

## User feature columns
`customer_idx`, `age_bucket`, `age` (median-filled), `FN`, `Active`, `club_member_status_code`,
`fashion_news_frequency_code`, `n_purchases`, `n_purchases_4w`, `n_distinct_articles`,
`mean_price`, `online_ratio`, `fav_index_group_no_code`, `days_since_last_purchase`, `is_cold_user`.
