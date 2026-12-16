# music_research

Behavioral modeling of music listening on the **Yambda** streaming logs (Yandex Music). It asks two questions:

1. **What does a skip mean?** How skips relate to later listening, by familiarity, source (recommended or organic) and how much of the track was played, and whether that helps a recommender.
2. **How does repeat listening change over time?** How completion changes with repeated plays and breaks between them.

## Where it stands

- **Skipped tracks are returned to less often** than completed ones at the same familiarity. This held in about 71,000 new users (E07 Q1).
- **The tested skip penalties did not improve recommendations.** They slightly lowered discovery Recall (E06a), and penalising tracks similar to recent skips did not help order tracks the recommender had already picked (E07 metric test).
- **Skipped tracks are still better candidates than matched tracks the user has never heard**, and so, by a small margin, are unheard tracks similar to them (E07 Q2). This could explain why penalising them hurt. It does not show that skips are weak positives: the skipped tracks had already reached the user, and the check meant to separate "similar to a skip" from "similar to whatever was playing" failed its balance test.
- **Open:** whether that small advantage has anything to do with the skip itself.

These are associations in one platform's log. The project does **not** separate the reasons for a skip (taste, context, satiation or browsing).

Every experiment, including nulls, is logged in [EXPERIMENTS.md](EXPERIMENTS.md).

## Setup

Heavy notebooks run on Kaggle (fetching `yandex/yambda` from Hugging Face on the worker so large datasets never sit locally).

```sh
uv sync
uv run pytest -q
uv run python scripts/kaggle_run.py run notebooks/01_yambda_diagnostics.ipynb
```

## Layout

| Path | What it is |
|---|---|
| `src/musicbehav/data.py` | Yambda loader (Hugging Face / local cache) + deterministic synthetic generator for unit/smoke tests |
| `src/musicbehav/skips.py` | Sessionization, prior-history enrichment, skip and familiarity buckets, future outcomes, and repeat-satiation trajectories |
| `src/musicbehav/evaluate.py` | User-clustered and paired bootstrap CIs |
| `src/musicbehav/benchmark.py`, `models.py`, `gpu_models.py` | Temporal splits, ranking metrics, ItemKNN and ALS |
| `src/musicbehav/skip_models.py`, `provenance.py` | Skip penalties, candidate pools and provenance audits (E05–E06) |
| `src/musicbehav/returns.py`, `metric_test.py` | E07 replication and within-user AUC test |
| `scripts/kaggle_run.py` | Uploads `src/musicbehav` as a fingerprinted private Kaggle dataset and executes notebooks remotely |
| `notebooks/` | Numbered research notebooks with their Kaggle outputs |
| `EXPERIMENTS.md` | Running log of hypotheses, protocols, results, and conclusions |

## Dataset

`yandex/yambda` (Yandex Music, 2025), about 10 months of logs. E01–E05 use **Yambda-50M** (~47.8M events, 10,000 users). E04b onwards use **Yambda-500M** (~480M events, 100,000 users), with the 50M users left out of confirmatory results. `500m` files have the same layout:
- `flat/50m/multi_event.parquet` — `uid`, `item_id`, `timestamp` (seconds, in 5-second bins; marks when playback ended), `is_organic`, `played_ratio_pct`, `track_length_seconds`, `event_type` (`listen`, `like`, `unlike`, `dislike`, `undislike`)
- `artist_item_mapping.parquet` — `artist_id`, `item_id`
- `embeddings.parquet` — precomputed audio embeddings (used in Phase 2+ via filtered track subset)
