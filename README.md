# music_research

Music-specific behavioral modeling on streaming interaction logs (**Yambda-50M**), unifying two phenomena that standard e-commerce recommenders flatten away:

1. **Skip disentanglement** — separating *taste mismatch*, *context/vibe mismatch*, *satiation/fatigue*, and *organic browsing* skips using `played_ratio_pct`, `track_length_seconds`, `is_organic`, repeat history, artist structure, and audio embeddings, validated against explicit `dislike` events and future re-completions.
2. **Satiation & rediscovery dynamics** — measuring how playback depth (`played_ratio_pct`, including `>100%` looping/rewinding) decays across repeated exposures into dormancy, and what predicts when a dormant favourite returns.

Every experiment and its falsifiable findings are logged in [EXPERIMENTS.md](EXPERIMENTS.md).

## Setup

Heavy notebooks run on Kaggle (fetching `yandex/yambda` `flat/50m` from Hugging Face on the worker so large datasets never sit locally).

```sh
uv sync
uv run pytest -q
uv run python scripts/kaggle_run.py run notebooks/01_yambda_diagnostics.ipynb
```

## Layout

| Path | What it is |
|---|---|
| `src/musicbehav/data.py` | Yambda-50M loader (Hugging Face / local cache) + deterministic synthetic generator for unit/smoke tests |
| `src/musicbehav/skips.py` | Sessionization, prior-history enrichment, skip taxonomy, future-outcome calibration, and repeat-satiation trajectories |
| `src/musicbehav/evaluate.py` | User-clustered bootstrap CIs, paired CIs, and temporal split utilities |
| `scripts/kaggle_run.py` | Uploads `src/musicbehav` as a fingerprinted private Kaggle dataset and executes notebooks remotely |
| `notebooks/` | Numbered research notebooks, starting with Phase 1 falsifiable diagnostics |
| `EXPERIMENTS.md` | Running log of hypotheses, protocols, results, and conclusions |

## Dataset

**Yambda-50M** (`yandex/yambda`, Yandex Music, 2025; ~47.8M multi-event interactions from 10,000 users over ~11 months):
- `flat/50m/multi_event.parquet` — `uid`, `item_id`, `timestamp` (5s units), `is_organic`, `played_ratio_pct`, `track_length_seconds`, `event_type` (`listen`, `like`, `unlike`, `dislike`, `undislike`)
- `artist_item_mapping.parquet` — `artist_id`, `item_id`
- `embeddings.parquet` — precomputed audio embeddings (used in Phase 2+ via filtered track subset)
