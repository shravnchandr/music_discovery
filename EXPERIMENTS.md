# Experiments

Every experiment in this project, including the ones that failed. From E03 on, plans were written here before each run and results were judged against them, except where an entry is marked exploratory.

This page has a summary of each result and the standard setup. The full entries, with plans, tables and limits, are in these files:

| File | What it covers |
|---|---|
| [E01–E03](docs/experiments/e01-e03-what-a-skip-means.md) | What a skip means, and repeat listening |
| [E04–E06](docs/experiments/e04-e06-skip-penalties.md) | Baselines, audits, and whether penalising skips helps |
| [E07](docs/experiments/e07-why-penalties-did-not-help.md) | Why the penalties didn't help |
| [E08](docs/experiments/e08-loved-discoveries.md) | Loved discoveries and smaller artists, up to the final test |
| [E09](docs/experiments/e09-new-artists.md) | Brand-new artists: finding listeners from sound alone |
| [E10](docs/experiments/e10-mixing-new-artists.md) | Mixing new artists with known ones: one score scale or fixed places |

The log was one file until December 2026, so notebooks, code and older commits that mention an entry in `EXPERIMENTS.md` mean the entry of the same name in these files. The entries were moved without changes, apart from the commit codes below.

## Results at a glance

**How the direction changed:** the project began by asking what a skip means and how repeat listening changes over time (E01–E03). It then tested whether penalising skips improves recommendations (E04–E06). It didn't, and E07 looked into why. E08 turned to a different goal: artists people come back to, and a fair share for smaller ones.

| Experiment | Notebook | Result | Status |
|---|---|---|---|
| E01 · First look | 01 | Early patterns, with flaws in how groups were compared | **Superseded** by E02–E03; don't cite |
| E02 · Controlled comparisons | 02 | Skipped tracks are returned to less than completed ones at the same familiarity. Audio did not separate kinds of skip | Exploratory; one claim corrected by E07 |
| E03 · Confound checks | 03 | The skip result holds. Faster boredom with recommended tracks, and a "nostalgia" return after long breaks, were not established | Pre-registered |
| E04 · Baselines, 50M | 04 | ItemKNN passed its check and ALS did not; the sample was too small for the planned test | Replaced by E04b |
| E05 · Audits | 05 | 36% of organic discoveries came after the recommender had played the artist. Runs of skips gave opposite signs by source | Pre-registered; no-go for session models |
| E04b · Baselines, 500M | 06, 07 | Both models pass once recent plays count for more | Pre-registered |
| E06a · Skip penalties | 08, 09 | **No-go.** Penalties made discovery lists slightly worse | Pre-registered, tested once |
| E07 Q1 · Replication | 10 | Skipped tracks are returned to less, confirmed in new users | Pre-registered |
| E07 · Metric test | 11 | Penalties don't help order tracks already played either | Pre-registered |
| E07 Q2 · Skipped vs never heard | 12–14 | Skipped tracks are completed later **more** often than matched tracks never heard | Pre-registered |
| E07 Q2 · Rank split | 15 | Unresolved near the top of the list | Exploratory |
| E08 step 1 · Counting | 16 | Loved discoveries are common enough to study; 29% are by smaller artists | Pre-registered |
| E08 step 2 · Feasibility | 17 | Fresh Yambda-5B listeners can be scored on Kaggle | Pre-registered |
| E08 step 3 · Simple baselines | 18 | Artists a listener had sampled do as well as the best model, and far better for smaller artists | Pre-registered |
| E08 step 3b · Second chances | 19 | The two lists find different things; a simple mix finds 26–27% more than either | Pre-registered |
| E08 step 4 · Artist-level models | 20 | Small gain, for bigger artists only | Pre-registered |
| E08 step 5 · Audio | 21 | Asking for smaller artists more than doubles how many are in reach; audio does not pass | Pre-registered |
| E08 step 6 · Ranking model | 22 | 45% more loved discoveries than the mix, in validation | Pre-registered |
| **E08 step 7 · Final test** | 23 | **38% more than the mix, and 2.5 times as many by smaller artists** (58% more without the model's boost for them). Knowing how an artist was skipped helps | **Pre-registered, run once** |
| E08 step 8 · A fairer mix | 24 | Against mixes that give smaller artists a similar share of places, the model still finds roughly 40–90% more by them | Exploratory |
| E09 · Brand-new artists | 25 | A small network that learns which sounds each listener likes beats plain audio similarity by 40% for artists with no plays, but finds about a seventh of what listening data does, and nothing extra for artists under 5 listeners | Pre-registered, test artists scored once |
| E10 · Mixing new artists | 26 | Sound alone finds almost none of the real new artists people came to love, however they are mixed in; each place given to them costs about 3% of loved discoveries of smaller artists. One scale loses less than fixed places (+4.7%, under the 5% bar), only by placing them where known options are weak | Exploratory, planned before the run |

E06b, and E07's Q3 and Q4, were planned but not run. The users set aside for the final test have now been used, so any later idea needs other data for a fresh test.

**Which data:** E01–E05 use Yambda-50M. E04b to E07 use Yambda-500M. E08 counts loved discoveries and fits its baseline models on the 500M users, then validates and tests on other listeners from Yambda-5B. The setup below was checked on the 50M sample; E08's own definitions are in [its file](docs/experiments/e08-loved-discoveries.md).

## Standard setup (verified in E01–E02)

- **Dataset:** Yambda-50M (`yandex/yambda`, `flat/50m/multi_event.parquet` + `artist_item_mapping.parquet` + `embeddings.parquet`).
  - 47,790,449 total events: 46,467,212 `listen`, 881,456 `like`, 312,972 `unlike`, 107,776 `dislike`, 21,033 `undislike`.
  - 9,238 listening users, 877,168 unique tracks; `artist_item_mapping.parquet` covers 99.36% of unique tracks (1-to-1 primary artist); `embeddings.parquet` (128-d L2-normalized CNN audio spectrogram embeddings) covers 93.42% of unique tracks and 96.90% of listen events.
- **Timestamps:** Strictly in **seconds** binned to 5-second intervals (`min = 0`, `max = 26,000,000`, `diff_gcd = 5`, span **300.9 days**), verified by assertion (`data.verify_timestamps_seconds`). Each listen's timestamp marks **when playback ended**, not started.
- **`played_ratio_pct`:** Integer `0..159` (`0%` = 7.45%, `100%` = 53.23%, `>100%` = 0.47% from rewinding/replaying sections—too sparse for standalone loop modeling).
- **Warm-up & skew:** 43.8% of users start after day 30 and 30.3% after day 100. From E02 onward, all observation windows enforce a **per-user** 30-day warm-up (`timestamp >= user_first_ts + 30d`) plus a uniform 30-day forward lookahead (`timestamp <= ts_max - 30d`), and `prior_completions == 0` is termed **"unseen in log"** rather than "novel".
- **User concentration & `is_organic`:** Top 10% of users produce 35.8% of listens; 42.6% of users emit zero dislikes and top 10% produce 81.2% of all dislikes. `is_organic = 0` covers personalised feed and personalised playlists only (editorial charts and non-personalised surfaces count as `is_organic = 1`).
- **Uncertainty:** Report **both** event-pooled ratio-of-means (user-clustered bootstrap 95% CI) and **equal-weight per-user / paired within-user** bootstrap 95% CIs (`paired_user_ci`), 1,000 resamples. Primary future outcome is **30-day organic return** (`future_organic_complete`) to avoid recommender self-return bias.

## The package's old name

The package was called `musicbehav` until 18 December 2026, when it was renamed `music_discovery` to match the repository. The code in notebooks was renamed too, but what they printed was not: paths such as `/tmp/pkg/musicbehav/` in outputs come from the old name. The Kaggle code dataset (`musicbehav-src`) and runs (`musicbehav-NN-…`) keep the old name, so later notebooks can still find earlier runs. The code fingerprints in the log were taken before the rename.

## Commit codes in older notebooks

The commit codes changed in December 2026, when an email address was removed from the history before publishing. Dates, files and messages stayed the same. The log uses the new codes. Notebooks 06 to 10 and a comment in `skip_models.py` keep the old ones, as they were when the notebooks ran:

| Old | New |
|---|---|
| `2058842` | `9a4d45d` |
| `3a5d076` | `4f1928c` |
| `4972f38` | `2d5dff7` |
| `4c921e0` | `443d51f` |
| `7fbc969` | `6e39035` |
| `a663839` | `02ac855` |
| `ad7e189` | `c5adce6` |
| `e57b27c` | `c477799` |
