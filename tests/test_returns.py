import numpy as np
import polars as pl

from music_discovery import data, returns, skips

DAY = 86400


def _events(seed=3):
    return data.make_synthetic_yambda(n_users=60, n_items=80, days=150, seed=seed)[0]


def _e02_table(ev, outcome="future_organic_complete"):
    obs = skips.add_skip_buckets(skips.attach_future_outcomes(skips.prepare_listens(ev), ev))
    return skips.skip_vs_complete_table(obs, ["is_organic", "prior_bin"], outcome, n_boot=50)


def test_matches_e02_code_and_is_shard_invariant():
    ev = _events()
    uids = ev["uid"].unique().to_numpy()
    one = returns.sharded_return_stats(ev, uids, n_shards=1)
    assert one.equals(returns.sharded_return_stats(ev, uids, n_shards=7))

    for outcome in returns.OUTCOMES:
        ref = _e02_table(ev, outcome)
        new = returns.return_table(one, outcome, n_boot=50)
        j = ref.join(new, on=["is_organic", "prior_bin"], suffix="_new")
        assert j.height == ref.filter(pl.col("n_paired_users") > 0).height == 8
        for col in ("n_skip_events", "n_comp_events", "n_paired_users"):
            assert j[col].to_list() == j[f"{col}_new"].to_list()
        for a, b in (("user_comp", "user_comp_new"), ("user_skip", "user_skip_new"),
                     ("user_paired_diff", "gap"), ("user_ratio", "ratio"), ("pooled_ratio", "pooled_ratio_new")):
            assert np.allclose(j[a], j[b])


def test_t_stop_excludes_later_events_and_uid_filter_excludes_users():
    ev = _events()
    uids = np.sort(ev["uid"].unique().to_numpy())
    t_stop = int(ev["timestamp"].max()) - 14 * DAY
    kept = uids[::2]
    got = returns.sharded_return_stats(ev, kept, t_stop=t_stop, n_shards=4)
    # Same as physically deleting the late events and the other users first
    cut = ev.filter((pl.col("timestamp") < t_stop) & pl.col("uid").is_in(kept.tolist()))
    assert got.equals(returns.sharded_return_stats(cut, kept, n_shards=1))
    assert set(got["uid"].unique()) <= set(kept.tolist())


def test_return_flag_matches_brute_force():
    ev = _events(5)
    t_stop = int(ev["timestamp"].max()) - 14 * DAY
    got = returns.sharded_return_stats(ev, ev["uid"].unique().to_numpy(), t_stop=t_stop, n_shards=3)
    li = ev.filter((pl.col("event_type") == "listen") & (pl.col("timestamp") < t_stop))
    t_last = li["timestamp"].max()
    n = {"zero": 0, "s1_49": 0, "comp": 0}
    y = dict(n)
    for (_,), g in li.group_by("uid"):
        rows = list(g.select("item_id", "timestamp", "is_organic", "played_ratio_pct").iter_rows())
        start = min(r[1] for r in rows)
        back = {}
        for i, t, org, ratio in rows:
            if org == 1 and ratio >= 50:
                back.setdefault(i, []).append(t)
        for i, t, _, ratio in rows:
            if start + 30 * DAY <= t <= t_last - 30 * DAY:
                c = "zero" if ratio == 0 else "s1_49" if ratio < 50 else "comp"
                n[c] += 1
                y[c] += any(t + 3600 <= b <= t + 30 * DAY for b in back.get(i, []))
    for c in n:
        assert got[f"n_{c}"].sum() == n[c]
        assert got[f"future_organic_complete__{c}"].sum() == y[c]
    assert n["comp"] > 0 and y["comp"] > 0


def _stats(rates: dict[tuple[int, str], tuple[float, float]], n_users=400, n_ev=200):
    """Per-user counts with every user's rates equal to the given (skip, completion) rates."""
    rows = []
    for (org, prior), (s, c) in rates.items():
        for u in range(n_users):
            rows.append({"is_organic": org, "prior_bin": prior, "uid": u, "n_zero": 0, "n_s1_49": n_ev,
                         "n_comp": n_ev, "future_organic_complete__zero": 0,
                         "future_organic_complete__s1_49": round(s * n_ev),
                         "future_organic_complete__comp": round(c * n_ev)})
    return pl.DataFrame(rows)


def test_scales_and_source_rule():
    # Same ratio (0.5) in both sources, but a much larger absolute gap for organic plays
    st = _stats({(0, "0 (unseen)"): (0.05, 0.10), (1, "0 (unseen)"): (0.20, 0.40)})
    t = returns.return_table(st, n_boot=20)
    assert np.allclose(t["ratio"], 0.5) and np.allclose(t["gap"], [-0.05, -0.20])
    assert np.allclose(t["odds_ratio"], [(0.05 / 0.95) / (0.1 / 0.9), (0.2 / 0.8) / (0.4 / 0.6)])
    row = returns.source_contrast_table(st, n_boot=20).row(0, named=True)
    assert np.isclose(row["diff"], -0.15) and np.isclose(row["log_ratio"], 0.0)
    assert not row["all_scales_agree"]

    st = _stats({(0, "0 (unseen)"): (0.09, 0.10), (1, "0 (unseen)"): (0.10, 0.40)})
    assert returns.source_contrast_table(st, n_boot=20).row(0, named=True)["all_scales_agree"]


def test_skip_definitions_differ_only_by_zero_plays():
    ev = _events()
    st = returns.sharded_return_stats(ev, ev["uid"].unique().to_numpy())
    both = returns.return_table(st, skip="lt50", n_boot=10)["n_skip_events"].sum()
    only = returns.return_table(st, skip="1_49", n_boot=10)["n_skip_events"].sum()
    assert both - only == st["n_zero"].sum()
