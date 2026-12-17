# music_research

> **North star:** listeners finding music they love, and smaller artists being heard.

Behavioral modeling of music listening on the **Yambda** streaming logs (Yandex Music). It asks two questions:

1. **What does a skip mean?** How skips relate to later listening, by familiarity, source (recommended or organic) and how much of the track was played, and whether that helps a recommender.
2. **How does repeat listening change over time?** How completion changes with repeated plays and breaks between them.

## Where it stands

- **Skipped tracks are returned to less often** than completed ones at the same familiarity. This held in about 71,000 new users (E07 Q1).
- **The tested skip penalties did not improve recommendations.** They slightly lowered discovery Recall (E06a), and penalising tracks similar to recent skips did not help order tracks the recommender had already picked (E07 metric test).
- **Skipped tracks are more likely to be completed later than matched tracks the user has never heard.** Unheard tracks similar to them are slightly more likely to be discovered than others the model ranks equally (E07 Q2). That may be why the penalties did not help, but we cannot say the skip is the reason: the skipped tracks had already reached the user, and skips may simply point to longer-term taste.
- **Unresolved:** whether that small advantage holds near the top of the list. It is clear below rank 100, but at ranks 1–100 only 26–36% of tracks could be matched and the two kinds of skip gave different readings. Whether it has anything to do with the skip itself is also open.

**Discovery (E08):** a discovery model judged on *loved discoveries*: new artists a listener comes back to by choice. It must not win at smaller artists' expense. Step 1 found about 79,000 of them in two weeks of listening, 29% by smaller artists, and nearly all of them reachable by today's models. Step 3 compared simple methods on fresh listeners. Going back to artists a listener had sampled but never finished a track by did as well as the best standard model, and far better for smaller artists. The two methods mostly find different things: second chances with sampled artists, and first meetings with unheard ones. A simple mix of them found 26–27% more loved discoveries than either alone, all of the gain from second chances. First meetings with smaller artists are still mostly missed: three models' first 500 suggestions together hold only a quarter of them. Asking one model for smaller artists only raises that to 38%, while adding artists that sound similar lowers it. A ranking model that chooses among all these sources found 45% more loved discoveries than the simple mix in validation, and 53% more by smaller artists. How a listener skipped an artist helps it choose second chances. **The final test confirmed it** on 140,891 listeners set aside from the start, in a later period: 38% more loved discoveries than the mix, and 2.5 times as many by smaller artists. Lists are more alike than the mix's, and only a live test could show whether people would respond to them this way.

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
| `src/musicbehav/discovery.py` | Loved discoveries, artist size and what a model could reach (E08) |
| `src/musicbehav/fresh.py` | Fresh Yambda-5B users: the fixed validation/final split and their play histories (E08) |
| `src/musicbehav/artist_lists.py` | Lists of 20 new artists: simple baselines, fallback, places for smaller artists, hits (E08) |
| `src/musicbehav/audio_search.py` | Artists who sound like a listener's recent favourites (E08) |
| `src/musicbehav/ranker.py` | Candidates, inputs and lists for the ranking model (E08) |
| `scripts/kaggle_run.py` | Uploads `src/musicbehav` as a fingerprinted private Kaggle dataset and executes notebooks remotely |
| `notebooks/` | Numbered research notebooks with their Kaggle outputs |
| `docs/article.md` | Draft article for general readers: what skips say, and how smaller artists can be heard more |
| `EXPERIMENTS.md` | Running log of hypotheses, protocols, results, and conclusions |

## Dataset

`yandex/yambda` (Yandex Music, 2025), about 10 months of logs. E01–E05 use **Yambda-50M** (~47.8M events, 10,000 users). E04b onwards use **Yambda-500M** (~480M events, 100,000 users), with the 50M users left out of confirmatory results. `500m` files have the same layout:
- `flat/50m/multi_event.parquet` — `uid`, `item_id`, `timestamp` (seconds, in 5-second bins; marks when playback ended), `is_organic`, `played_ratio_pct`, `track_length_seconds`, `event_type` (`listen`, `like`, `unlike`, `dislike`, `undislike`)
- `artist_item_mapping.parquet` — `artist_id`, `item_id`
- `embeddings.parquet` — precomputed audio embeddings (used in Phase 2+ via filtered track subset)

## Licence

The code and text are under the [MIT licence](LICENSE). The Yambda data is not included here and has its own licence (Apache 2.0, from Yandex).
