from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from test_matching import result, world  # noqa: F401

from music_discovery import matching, outcomes

DAY = 86400


@pytest.fixture(scope="module")
def returned(world, result):  # noqa: F811
    ev, _, t0 = world
    s = result[0].split
    return outcomes.returned_pairs(ev.lazy(), s.user_ids, s.item_ids, t0)


@pytest.mark.parametrize("caliper", [0.2, 0.3])
@pytest.mark.parametrize("zero", [False, True])
def test_rates_match_brute_force(world, result, returned, caliper, zero):  # noqa: F811
    ev, _, t0 = world
    s = result[0].split
    back = {
        (u, i)
        for u, i, t, org, r, kind in ev.select(
            "uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "event_type"
        ).iter_rows()
        if kind == "listen" and t0 <= t < t0 + 30 * DAY and org == 1 and r >= 50
    }
    total = 0
    for m in result[3].values():
        per_user: dict[int, list] = {}
        for row in range(m.user.size):
            if m.zero[row] != zero:
                continue
            u = s.user_ids[m.user[row]]
            c = [s.item_ids[i] for i, d in zip(m.control[row], m.distance[row]) if i >= 0 and d <= caliper + 1e-9]
            if c:
                pair = ((u, s.item_ids[m.item[row]]) in back, np.mean([(u, i) in back for i in c]))
                per_user.setdefault(m.user[row], []).append(pair)
        r = outcomes.user_rates(m, returned, s.n_items, caliper, zero=zero)
        assert r.user.tolist() == sorted(per_user)
        want = np.array([np.mean(per_user[u], axis=0) for u in r.user]).reshape(-1, 2)
        assert np.allclose(np.column_stack([r.track_rate, r.control_rate]), want)
        b = matching.balance(m, caliper, zero=zero)
        assert r.tracks.sum() == b["matched_tracks"] and r.user.size == b["users"]
        total += want.sum()
    assert total > 0


def _hand():
    nan = np.full((3, 2), np.nan)
    return matching.Matches(
        user=np.array([0, 0, 1]), item=np.array([0, 1, 0]), zero=np.zeros(3, bool), known=np.zeros(3, bool),
        log_rank=np.zeros(3), log_listeners=np.zeros(3), control=np.array([[5, 6], [7, -1], [6, -1]]),
        distance=np.array([[0.1, 0.25], [0.25, np.inf], [0.2, np.inf]]), control_log_rank=nan, control_log_listeners=nan,
        sd={"log_rank": 1.0, "log_listeners": 1.0, "log_listeners_zero": 1.0},
    )  # fmt: skip


def test_controls_beyond_the_locked_caliper_are_ignored():
    back = np.array([0, 6, 7])  # user 0 came back to items 0, 6 and 7; user 1 to nothing
    r = outcomes.user_rates(_hand(), back, 10, 0.2)
    assert r.tracks.tolist() == [1, 1] and r.track_rate.tolist() == [1, 0] and r.control_rate.tolist() == [0, 0]
    r = outcomes.user_rates(_hand(), back, 10, 0.3)
    assert r.tracks.tolist() == [2, 1] and r.track_rate.tolist() == [0.5, 0] and r.control_rate.tolist() == [0.75, 0]
    # The fingerprint cannot tell the two apart, but the counts can
    a, b = (outcomes.lock_record(_hand(), c) for c in (0.2, 0.3))
    assert a["fingerprint"] == b["fingerprint"] and outcomes.mismatches({"x": a}, {"x": b})


def test_recomputed_ranks_equal_the_matching_ranks(result):  # noqa: F811
    h, knn, prof, res = result
    for m in res.values():
        got = outcomes.log_ranks(h.split.train_comp, knn, prof, m.user, np.column_stack([m.item, m.control]), batch=7)
        assert np.allclose(got[:, 0], m.log_rank, equal_nan=True)
        assert np.allclose(got[:, 1:], m.control_log_rank, equal_nan=True)


def test_balance_from_saved_matches_equals_the_matching_balance(result):  # noqa: F811
    h, knn, prof, res = result
    for key, m in res.items():
        if key[0] == "2a":
            continue
        none = np.empty(0)
        saved = replace(m, log_rank=none, log_listeners=none, control_log_rank=none, control_log_listeners=none, sd={})
        lr = outcomes.log_ranks(h.split.train_comp, knn, prof, m.user, np.column_stack([m.item, m.control]))
        full = outcomes.with_variables(saved, lr, h.listeners)
        for c in (0.2, 0.3):
            want = matching.balance(m, c)
            assert all(np.isclose(v, want[k], equal_nan=True) for k, v in matching.balance(full, c).items())
        top = full.log_rank <= np.log(30)
        part = matching.balance(outcomes.rows(full, top), 0.3)
        hit = top & (m.distance <= 0.3 * (1 + 1e-9)).any(axis=1)
        assert part["tracks"] == top.sum() and part["matched_tracks"] == hit.sum()


def test_balance_status():
    s = lambda matched, rank, listeners: outcomes.balance_status(
        {"matched": matched, "smd_log_rank": rank, "smd_log_listeners": listeners}
    )
    assert s(0.5, 0.09, -0.09) == "ok" and s(0.49, 0.0, 0.0) == "MATCHED TRACKS ONLY"
    assert {s(0.9, -0.1, 0.0), s(0.9, 0.0, 0.2), s(0.2, 0.3, 0.0), s(0.0, np.nan, np.nan)} == {"NO CONCLUSION (imbalance)"}


def test_keep_splits_the_tracks_without_losing_any(result, returned):  # noqa: F811
    h, _, _, res = result
    m = res[("2b", "organic")]
    top = m.log_rank <= np.log(30)
    a, b, both = (outcomes.user_rates(m, returned, h.split.n_items, 0.3, keep=k) for k in (top, ~top, None))
    assert min(a.tracks.sum(), b.tracks.sum()) > 0 and a.tracks.sum() + b.tracks.sum() == both.tracks.sum()
    total = np.zeros(h.split.n_users)
    for r in (a, b):
        total[r.user] += r.tracks * r.control_rate
    assert np.allclose(total[both.user], both.tracks * both.control_rate)


def test_lock_check_reports_every_kind_of_difference():
    m = _hand()
    lock = {"x": outcomes.lock_record(m, 0.2)}
    assert outcomes.mismatches({"x": outcomes.lock_record(m, 0.2)}, lock) == []
    moved = replace(m, control=np.array([[5, 6], [7, -1], [8, -1]]))
    assert outcomes.mismatches({"x": outcomes.lock_record(moved, 0.2)}, lock)
    assert outcomes.mismatches({}, lock) and outcomes.mismatches({**lock, "y": lock["x"]}, lock)


def test_outcome_window_and_filters():
    t0 = 100 * DAY
    rows = [
        (1, 10, t0, 1, 50, "listen"),  # counts: the window starts at t0
        (1, 11, t0 - 5, 1, 100, "listen"),
        (1, 12, t0 + 30 * DAY, 1, 100, "listen"),
        (1, 13, t0 + 5, 0, 100, "listen"),
        (1, 14, t0 + 5, 1, 49, "listen"),
        (1, 15, t0 + 5, 1, 100, "like"),
        (2, 15, t0 + 30 * DAY - 5, 1, 100, "listen"),  # counts
        (3, 10, t0 + 5, 1, 100, "listen"),  # unknown user
        (2, 99, t0 + 5, 1, 100, "listen"),  # unknown track
    ]
    ev = pl.DataFrame(
        rows, schema=["uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "event_type"], orient="row"
    )
    got = outcomes.returned_pairs(ev.lazy(), np.array([1, 2]), np.arange(10, 16), t0)
    assert got.tolist() == [0, 6 + 5]


def test_bootstrap_recomputes_both_means_and_keeps_users_with_no_returns():
    rng = np.random.default_rng(3)
    n = 400
    t, c = rng.binomial(5, 0.06, n) / 5, rng.binomial(5, 0.03, n) / 5
    assert ((t == 0) & (c == 0)).sum() > 200
    got = outcomes.compare(outcomes.UserRates(np.arange(n), np.full(n, 5), t, c), n_boot=300, seed=7)
    draw = np.random.default_rng(7)
    ratios = []
    for _ in range(300):
        idx = draw.integers(0, n, n)
        ratios.append(t[idx].mean() / c[idx].mean())
    assert got["users"] == n and np.isclose(got["ratio"][0], t.mean() / c.mean())
    assert np.allclose(got["ratio"][1:], np.quantile(ratios, [0.025, 0.975]))
    never = outcomes.compare(outcomes.UserRates(np.arange(5), np.ones(5, int), np.ones(5), np.zeros(5)), n_boot=20)
    assert outcomes.verdict(never["ratio"]) == "Inconclusive" and never["gap"][0] == 1


def test_verdict_bands():
    v = lambda lo, hi: outcomes.verdict((1.0, lo, hi))
    assert [v(1.11, 1.3), v(0.5, 0.89), v(0.9, 1.1), v(1.05, 1.2), v(0.85, 0.95), v(1.10, 1.2)] == [
        "Better", "Worse", "Practically the same", "Inconclusive", "Inconclusive", "Inconclusive",
    ]  # fmt: skip
    assert outcomes.final_verdict("Better", "Worse").startswith("No sign")
    assert outcomes.final_verdict("Better", "Inconclusive") == "Better"
