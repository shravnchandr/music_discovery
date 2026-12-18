# A Skip Is Not a No

**Helping listeners find music they love, and smaller artists be heard.**

Should a music app ever show you an artist again after you skip them? This project tests that on public listening logs from Yandex Music, and builds a recommender that gives skipped artists a second chance.

**Read the article: [A Skip Is Not a No](docs/article.md)**

## What it found

The goal is **loved discoveries**: someone chooses a song by an artist they had never finished a song by, then comes back to that artist by choice on at least two later days. **Smaller artists** are those outside the group that takes 80% of plays.

In one final test on 140,891 listeners kept aside from the start, the model found **38% more loved discoveries** than a simple mix of two baselines, and **2.5 times as many by smaller artists**.

Part of that second figure is a choice: the model gives smaller artists a fixed boost, and the simple mix does not. Without the boost, the model still finds more of both:

| Share of loved discoveries found | All artists | Smaller artists |
|---|---|---|
| Simple mix | 11.2% | 4.2% |
| Model, no boost | 15.9% (+42%) | 6.7% (+58%) |
| **Model, with boost** | **15.4% (+38%)** | **10.6% (2.5 times)** |

In a later, exploratory check on other listeners, I compared the model with simple mixes that give smaller artists a similar share of places. It still found roughly 40% to 90% more by smaller artists, depending on the mix, and about half as much again overall.

![Share of loved discoveries found in a list of 20 artists, for all artists and for smaller artists. The new model finds 15.4% and 10.6%; the simple mix finds 11.2% and 4.2%.](docs/final_test.svg)

- **Artists people skipped are good candidates.** Simply showing the artists a listener had recently sampled, but never finished a song by, matched the best standard model in an early comparison.
- **How they skipped matters.** How far they got, how often they tried and who chose the song add 6% to what the timing alone gives.
- **Penalising skips didn't help.** It made recommendations very slightly worse.

## What it doesn't show

- It looks back at what people did. Only a live test could show that these lists would *cause* more discoveries.
- It covers one service over about ten months, and was not compared with Yandex's own recommender.
- The model's lists are more alike than the simple mix's, and the smallest artists are still hard to reach.
- It cannot say *why* someone skipped.

## How it got here

The project began with a different question: what does a skip mean, and how does repeat listening change over time? Skipped songs were returned to less often than finished ones, so the obvious step was to penalise them. That failed. Looking into why showed that skipped songs do better than similar songs the listener has never heard, and that led to the discovery work.

A later follow-up asked whether an artist's sound alone could find listeners before anyone has played them. A small network that learns which sounds each listener likes helped a little, but found about a seventh of what listening data finds, and nothing extra for the very newest artists ([E09](docs/experiments/e09-new-artists.md)). Among real artists with almost no plays, sound found close to none of those people came to love, and each place given to them cost about 3% of loved discoveries of smaller artists ([E10](docs/experiments/e10-mixing-new-artists.md)).

The earlier code and notebooks are kept because the result builds on them. **[EXPERIMENTS.md](EXPERIMENTS.md) summarises every experiment, including the ones that failed.** [Related work](docs/related_work.md) covers what others had already shown.

## Running it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The tests use made-up data, so they need no download:

```sh
uv sync
uv run pytest -q
```

The full notebooks run on Kaggle with your own account, because the data is too large for most laptops. The worker downloads it from Hugging Face. To repeat the final test (about two hours on a GPU):

```sh
uv run python scripts/kaggle_run.py run notebooks/23_e08_final_test.ipynb --gpu
```

The executed notebook is saved over the local copy.

## Layout

| Path | What it is |
|---|---|
| `src/music_discovery/data.py` | Yambda loader (Hugging Face / local cache) + deterministic synthetic generator for unit/smoke tests |
| `src/music_discovery/skips.py` | Sessionization, prior-history enrichment, skip and familiarity buckets, future outcomes, and repeat-satiation trajectories |
| `src/music_discovery/evaluate.py` | User-clustered and paired bootstrap CIs |
| `src/music_discovery/benchmark.py`, `models.py`, `gpu_models.py` | Temporal splits, ranking metrics, ItemKNN and ALS |
| `src/music_discovery/skip_models.py`, `provenance.py` | Skip penalties, candidate pools and provenance audits (E05–E06) |
| `src/music_discovery/returns.py`, `metric_test.py` | E07 replication and within-user AUC test |
| `src/music_discovery/matching.py`, `outcomes.py` | Matching skipped tracks to never-heard ones, and comparing what happened to them later (E07 Q2) |
| `src/music_discovery/discovery.py` | Loved discoveries, artist size and what a model could reach (E08) |
| `src/music_discovery/fresh.py` | Fresh Yambda-5B users: the fixed validation/final split and their play histories (E08) |
| `src/music_discovery/artist_lists.py` | Lists of 20 new artists: simple baselines, fallback, places for smaller artists, hits (E08) |
| `src/music_discovery/audio_search.py` | Artists who sound like a listener's recent favourites (E08) |
| `src/music_discovery/ranker.py` | Candidates, inputs and lists for the ranking model (E08) |
| `src/music_discovery/new_artists.py` | Hidden artists, and maps from sound to taste (E09) |
| `src/music_discovery/mixing.py` | New and known artists in one list: one score scale or fixed places (E10) |
| `scripts/kaggle_run.py` | Uploads `src/music_discovery` as a fingerprinted private Kaggle dataset and executes notebooks remotely |
| `notebooks/` | Numbered research notebooks with their Kaggle outputs |
| `EXPERIMENTS.md` | Summary of every experiment, and the standard setup |
| `docs/experiments/` | The full log: plans, tables, conclusions and limits |
| `docs/article.md` | Article for general readers |
| `docs/related_work.md` | How the discovery work compares with earlier studies |
| `docs/literature_review.md` | Earlier, wider review, written for the project's first direction |

## Data

[Yambda](https://huggingface.co/datasets/yandex/yambda) (Yandex Music, 2025): about ten months of anonymised listening. It comes in three sizes, and each part of the project uses a different one:

| Sample | Users | Used for |
|---|---|---|
| Yambda-50M | 10,000 | First look, controlled comparisons and audits (E01–E05) |
| Yambda-500M | 100,000 | Skip penalties (E04b–E07), and E08's first counts and baseline models |
| Yambda-5B | 1 million | Training, validating and testing on other listeners in E08 |

Files used:
- `flat/<size>/multi_event.parquet`: `uid`, `item_id`, `timestamp` (seconds, in 5-second steps; marks when playback ended), `is_organic`, `played_ratio_pct`, `track_length_seconds`, `event_type` (`listen`, `like`, `unlike`, `dislike`, `undislike`)
- `artist_item_mapping.parquet`: `artist_id`, `item_id`
- `embeddings.parquet`: audio embeddings

## Licence

The code and text are under the [MIT licence](LICENSE). The Yambda data is not included here and has its own licence (Apache 2.0, from Yandex).
