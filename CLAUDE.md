# CLAUDE.md

`music_discovery`: what skips say about the music people come to love, and how smaller artists can be heard more,
studied on the Yambda logs (Yandex Music). The project began with skips and repeat listening (E01–E07) and moved
to loved discoveries (E08), whose final test is done; its final-test users are used up. Python 3.12 with `uv`;
package in `src/music_discovery/`, numbered notebooks in `notebooks/`. `EXPERIMENTS.md` has the summary table and
standard setup; full entries are in `docs/experiments/`.

## North star

**Listeners finding music they love, and smaller artists being heard.** Every new experiment should serve this; say
how in its log entry. A model wins only if it improves loved discoveries without lowering those from
smaller artists (definitions in E08).

## Ground rules

- **Verify the behavioral phenomenon before building an architecture.**
- **Pre-register before running.** Write the hypothesis, the exact comparison, the primary estimate and
  the stop/go criteria into the log (`docs/experiments/`) *before* the Kaggle run. Judge results against them, and
  label anything not pre-registered as exploratory. Don't write conclusions into plot titles or
  markdown before the outputs exist.
- **Log every experiment in `docs/experiments/`**, with one line in the `EXPERIMENTS.md` table: hypothesis, dataset/window definitions, tables with
  CIs, and honest conclusions, including nulls. Mark entries that later work supersedes.
- **Describe associations, not causes.** This is an observational log and the recommender decides
  what users see. Say "is associated with" unless the design actually identifies an effect.
- **Report effect sizes, not just significance.** With ~8,000 users almost every CI excludes zero;
  say whether a difference is large enough to matter.
- **Never commit `data/`, `build/`, or trained checkpoints.** Commit in small logical pieces, `src/`
  and tests before the notebooks that use them; commit a notebook only after its Kaggle run finishes.
- **Run `uv run pytest -q` after changing `src/`.** Tests use synthetic Yambda-schema data
  (`data.make_synthetic_yambda`), which checks code, never hypotheses. Add a test for every new
  feature or estimator, and check new history features against a brute-force recomputation on real data.
- For the modelling phase: tune on temporal validation only, test once, pre-register selection rules
  before sweeps, and average stochastic models over several seeds.

## Analysis rules (learned in E01–E02)

- **The user is the unit.** The primary estimate is the equal-weight per-user mean or the paired
  within-user difference, with a user-level bootstrap CI. Also report the event-pooled estimate, but
  heavy users dominate it and it can flip sign (E02 Test A). When the two disagree, the per-user one leads.
- **Compare within strata, not across them**, e.g. skip vs. completed play at the *same* familiarity.
  Report absolute differences next to ratios: a ratio drifts towards 1 as the baseline rises even
  when the gap stays the same.
- **Per-user 30-day warm-up** (`timestamp >= user_first_ts + 30d`) and a uniform 30-day lookahead.
  `prior_completions == 0` means "unseen in the log", not novel.
- **Split every result by `is_organic`**, and watch for context migration: about 40% of repeatedly
  played tracks switch between recommended and organic plays. Stratifying by the *current* play's
  context changes which tracks are in each group; use the first play's context or single-context tracks.
- **Primary return outcome is organic return** (`future_organic_complete`); other returns partly
  reflect the recommender serving the track again.
- **Dislikes:** ~43% of users never dislike and the top 10% make 81% of dislikes. Use active
  dislikers (≥5) and within-user contrasts.
- **History counts that include skips** (e.g. plays in the last 7 days) correlate with skipping
  mechanically. Count completions, or condition on the previous play's outcome.
- **Treat 0% plays separately** (7.5% of listens); they may never have been heard.
- **Audio similarity between consecutive tracks is confounded by same artist/album.** Control for it.
- **Generalisation:** one platform (Yandex Music) and 10k users. Treat claims about "music" as claims
  about this log unless checked elsewhere.

## Data facts that cause bugs

Full details live in `EXPERIMENTS.md` → Standard setup; read it before any new analysis.
- `timestamp` is in **seconds** (5-second bins, span ≈ 301 days), and a listen's timestamp marks when
  playback **ended**.
- `played_ratio_pct` runs 0–159: 53% are exactly 100, and only 0.5% exceed 100 (rewinding, not looping).
- `is_organic = 0` is only the personalised feed and personalised playlists; editorial and chart
  surfaces count as organic.

## Running

- **Full Yambda-50M runs go on Kaggle:** `uv run python scripts/kaggle_run.py run notebooks/NN_*.ipynb`
  (`--gpu` for neural training, `--no-sync` if `src/` is unchanged). The executed notebook is saved
  over the local file. Kaggle allows at most 5 jobs at once; the Kaggle CLI runs through `uvx`.
- **Caches go to `/kaggle/temp` or `/tmp`, never `/kaggle/working`**: Kaggle returns everything in
  `/kaggle/working` as output, and the runner downloads it to the laptop.
- **Local machine is an 8 GB M1.** Never keep the full dataset locally. For quick checks, read a few
  parquet row groups (files are sorted by `uid`, so each row group holds complete user histories) into
  a scratch directory outside the repo. Sample numbers are for smoke tests only. Notebooks also run
  on synthetic data with `NBxx_SYNTHETIC=1`.
