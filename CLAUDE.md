# CLAUDE.md

Music-specific behavioral modeling research (`musicbehav`). Python 3.12 with `uv`; package in `src/musicbehav/`, experiments in `notebooks/`.

## Ground rules

- **Verify the behavioral phenomenon before building an architecture.** Run a falsifiable descriptive diagnostic first, with pre-specified stop/go criteria.
- **Log every experiment in `EXPERIMENTS.md`**: hypothesis, exact dataset/split definitions, tables with user-clustered bootstrap 95% CIs, and honest conclusions (including null results).
- **Never commit `data/`**, `build/`, or trained checkpoints.
- **Run `uv run pytest -q` after changing `src/`.** Tests use deterministic synthetic Yambda data (`musicbehav.data.make_synthetic_yambda`) and run locally in under a second.
- **Tune on temporal validation only; test once.** Pre-register selection rules before sweeps.
- **Report uncertainty properly.** Always bootstrap over **users** (not raw events, which are correlated within user), and average over multiple seeds for stochastic models.
- **Separate organic vs. recommendation-driven behavior.** Always check results split by `is_organic`, and evaluate candidate models on `is_organic == 1` test targets alongside all-events targets so we don't just overfit the logging policy.
- **Run full Yambda-50M notebooks on Kaggle** via `uv run python scripts/kaggle_run.py run notebooks/NN_*.ipynb` (pass `--gpu` for neural training, `--no-sync` if `src/` is unchanged). Never leave multi-GB datasets on the local 8 GB M1.
