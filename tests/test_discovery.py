from collections import defaultdict

import numpy as np
import polars as pl
import pytest

from music_discovery import data, discovery

DAY = 86400
COLS = ["uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "event_type"]


@pytest.fixture(scope="module")
def world():
    ev, am, _ = data.make_synthetic_yambda(n_users=120, n_items=1200, n_artists=250, days=200, seed=3)
    ev = ev.select(COLS)
    # Synthetic users rarely replay new tracks, so add some artists that are found late and returned to
    rng = np.random.default_rng(0)
    rows = []
    for u in range(120):
        for i in rng.choice(1200, 25, replace=False):
            t = int(rng.integers(20 * DAY, 195 * DAY))
            for _ in range(rng.integers(1, 7)):
                rows.append((u, int(i), t // 5 * 5, int(rng.random() < 0.7), int(rng.choice([0, 20, 49, 50, 100])), "listen"))
                t += int(rng.integers(0, 6 * DAY))
    extra = pl.DataFrame(rows, schema=COLS, orient="row").select(pl.col(c).cast(ev.schema[c]) for c in COLS)
    ev = pl.concat([ev, extra]).filter(pl.col("timestamp") < 200 * DAY).sort("uid", "timestamp", maintain_order=True)
    am = am.filter(pl.col("item_id") % 50 != 0)  # some tracks have no known artist
    return ev, am, discovery.cutoffs(200 * DAY)


@pytest.fixture(scope="module")
def counts(world):
    ev, am, dates = world
    return discovery.count_discoveries(ev.lazy(), am.lazy(), dates, n_shards=3)


def _brute(ev, am, t0, key):
    """Discoveries from plain loops over each user's plays."""
    artist = dict(am.select("item_id", "artist_id").iter_rows())
    plays = defaultdict(list)
    for u, i, t, org, r, kind in ev.iter_rows():
        if kind == "listen":
            plays[u].append((t, i, org, r))
    out = {}
    for u, p in plays.items():
        if min(t for t, *_ in p) > t0 - 30 * DAY:
            continue
        known = {artist.get(i) for t, i, _, r in p if t < t0 and r >= 50}
        pick = (lambda i: artist[i]) if key == "artist_id" else (lambda i: i)
        org = sorted((t, i) for t, i, o, r in p if t >= t0 and o == 1 and r >= 50 and i in artist and artist[i] not in known)
        first = {}
        for t, i in org:
            first.setdefault(pick(i), (t, i))
        for k, (t1, i1) in first.items():
            if t1 >= t0 + 14 * DAY:
                continue
            days = {(t - t1) // DAY for t, i in org if pick(i) == k} & set(range(1, 30))
            before = [(t, o) for t, i, o, r in p if r >= 1 and t < t1 and i in artist and pick(i) == k]
            out[(u, k)] = (t1, i1, len(days), any(o == 0 for _, o in before), any(t < t0 for t, _ in before))
    return out


@pytest.mark.parametrize("key", ["artist_id", "item_id"])
def test_discoveries_match_brute_force(world, counts, key):
    ev, am, dates = world
    for d, t0 in dates.items():
        got = counts[d].artists if key == "artist_id" else counts[d].tracks
        cols = ["uid", key, "t1", "item_id", "return_days", "feed_before", "heard_before_t0"]
        found = {(r[0], r[1]): r[2:] for r in got.select([pl.col(c).alias(f"c{j}") for j, c in enumerate(cols)]).iter_rows()}
        assert found == _brute(ev, am, t0, key)
        for flag in (pl.col("return_days") >= 2, pl.col("return_days") == 0, pl.col("feed_before"), pl.col("heard_before_t0")):
            assert 0 < got.filter(flag).height < got.height


def test_catalogue_counts_match_brute_force(world, counts):
    ev, am, dates = world
    t0 = dates["validation"]
    artist = dict(am.select("item_id", "artist_id").iter_rows())
    listeners, plays, tracks, completers = defaultdict(set), defaultdict(int), defaultdict(set), defaultdict(set)
    for u, i, t, _, r, kind in ev.iter_rows():
        if kind != "listen" or t >= t0:
            continue
        completers[i] |= {u} if r >= 50 else set()
        if i in artist:
            tracks[artist[i]].add(i)
            if t >= t0 - 28 * DAY and r >= 1:
                listeners[artist[i]].add(u)
                plays[artist[i]] += r >= 50
    c = counts["validation"]
    assert dict(c.item_stats.select("item_id", "completers").iter_rows()) == {i: len(s) for i, s in completers.items()}
    want = {a: (len(listeners[a]), plays[a], len(s)) for a, s in tracks.items()}
    assert {r[0]: r[1:] for r in c.artist_stats.iter_rows()} == want


def test_dates_do_not_overlap_and_sharding_changes_nothing(world, counts):
    ev, am, dates = world
    assert dates["train"] + 44 * DAY == dates["validation"] and dates["validation"] + 44 * DAY == dates["final"]
    assert dates["final"] + 44 * DAY == 200 * DAY
    # The follow-up of one date ends where the next begins, so later events must not matter
    two = {k: dates[k] for k in ("train", "validation")}
    cut = ev.filter(pl.col("timestamp") < dates["final"])
    for source, shards in ((ev, 1), (cut, 5)):
        got = discovery.count_discoveries(source.lazy(), am.lazy(), two, n_shards=shards)
        for d in two:
            for f in ("artists", "tracks", "artist_stats", "item_stats", "users"):
                assert getattr(got[d], f).equals(getattr(counts[d], f)), (d, f)
            assert got[d].unmapped == counts[d].unmapped > 0


def test_return_days_are_counted_from_the_discovery_not_the_clock():
    t0 = 100 * DAY
    t1 = t0 + DAY - 100  # just before a clock-day boundary
    plays = [(t0 - 60 * DAY, 9), (t1, 1), (t1 + 200, 1), (t1 + DAY - 5, 1), (t1 + DAY, 1), (t1 + 2 * DAY - 5, 1), (t1 + 29 * DAY, 2), (t1 + 30 * DAY, 2)]
    ev = pl.DataFrame(
        {"uid": 1, "item_id": [i for _, i in plays], "timestamp": [t for t, _ in plays], "is_organic": 1, "played_ratio_pct": 100}
    ).with_columns(artist_id=pl.when(pl.col("item_id") == 9).then(90).otherwise(10))
    artists, tracks, _, _ = discovery.find_discoveries(ev, t0)
    assert artists["return_days"].to_list() == [2]  # bins 1 and 29; same-day and day-30 plays do not count
    assert tracks["return_days"].to_list() == [1]


def test_size_cutoff_keeps_equal_artists_together():
    s = pl.DataFrame({"artist_id": range(5), "listeners": [100, 50, 50, 5, 0], "plays": [60, 15, 15, 10, 0]})
    assert [discovery.size_cutoff(s, q) for q in (0.5, 0.6, 0.61, 0.8, 0.9, 0.95)] == [100, 100, 50, 50, 50, 5]


def test_describe_separates_kinds_of_unreachable(world, counts):
    c = counts["validation"]
    embedded = c.item_stats["item_id"].to_numpy()[::2]
    d = discovery.describe(c.tracks, c, 10, embedded, min_users=8)
    done = dict(c.item_stats.select("item_id", "completers").iter_rows())
    emb, size = set(embedded.tolist()), dict(c.artist_stats.select("artist_id", "listeners").iter_rows())
    assert d.height == c.tracks.height
    for i, a, reach, smaller in d.select("item_id", "artist_id", "reach", "smaller").iter_rows():
        want = "not in the log yet" if i not in done else "modelled" if done[i] >= 8 else "audio only" if i in emb else "no audio"
        assert reach == want and smaller == (size.get(a, 0) < 10)
    assert d["reach"].n_unique() >= 3
    labels = pl.DataFrame({"n": [0, 1, 4, 5, 19, 20, 99, 100, 999, 1000]}).select(discovery.size_label(pl.col("n")))["n"].to_list()
    assert labels == ["0", "1-4", "1-4", "5-19", "5-19", "20-99", "20-99", "100-999", "100-999", "1000+"]


def test_artist_reach_uses_the_artists_best_track():
    users = pl.DataFrame({"uid": [1], "history_days": [50.0]})
    items = pl.DataFrame({"item_id": [10, 11, 20, 21, 30], "artist_id": [1, 1, 2, 2, 3], "completers": [9, 0, 2, 0, 4]})
    stats = pl.DataFrame({"artist_id": [1, 2, 3], "listeners": [50, 3, 4], "plays": [9, 2, 4], "tracks_heard": [2, 2, 1]})
    rows = pl.DataFrame({"uid": 1, "artist_id": [1, 2, 3, 4], "item_id": [11, 20, 30, 40]})
    d = discovery.describe(rows, discovery.Counts(rows, rows, stats, items, users, 0), 10, np.array([11, 21, 40]))
    assert d["reach"].to_list() == ["audio only", "no audio", "no audio", "not in the log yet"]
    # 1: another track is modelled; 2: another track has audio; 3: neither; 4: never logged, despite its embedding
    assert d["artist_reach"].to_list() == ["modelled", "audio only", "no audio", "not in the log yet"]


def test_smallest_gain_shrinks_with_users():
    assert np.isclose(discovery.users_needed(0.10, 0.01), 117_600) and np.isclose(discovery.users_needed(0.20, 0.01), 29_400)
    assert np.isclose(discovery.smallest_gain(discovery.users_needed(0.07, 0.02), 0.02), 0.07)
    assert np.isclose(discovery.smallest_gain(117_600, 0.01), 0.10, atol=1e-3)
    assert np.isclose(discovery.smallest_gain(40_000, 0.02) * 2, discovery.smallest_gain(10_000, 0.02))
