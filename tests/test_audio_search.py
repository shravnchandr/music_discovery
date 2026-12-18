import numpy as np
import scipy.sparse as sp
import torch

from music_discovery import audio_search as au
from music_discovery import gpu_models


def _unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


def _world():
    rng = np.random.default_rng(0)
    vectors, owner = _unit(rng.standard_normal((300, 12))), rng.integers(-1, 40, 300)
    completers = rng.integers(0, 6, 300)
    recent = sp.csr_matrix(np.where(rng.random((20, 300)) < 0.15, rng.integers(1, 5, (20, 300)), 0).astype(np.float32))
    recent = sp.vstack([recent, sp.csr_matrix((1, 300), dtype=np.float32)]).tocsr()  # a user with no plays
    return rng, vectors, owner, completers, recent


def test_artist_vectors():
    _, v, owner, done, _ = _world()
    who, mean = au.artist_vectors(owner, v, done)
    assert who.tolist() == sorted(set(owner[owner >= 0]))
    for a, x in zip(who, mean):
        assert np.allclose(x, _unit(v[owner == a].mean(axis=0)), atol=1e-5)
    who, top = au.artist_vectors(owner, v, done, top=3)
    for a in np.unique(who):
        tracks = sorted(np.flatnonzero(owner == a), key=lambda i: (-done[i], i))[:3]
        assert np.allclose(top[who == a], v[tracks])


def test_favourites_are_the_most_played_one_per_artist():
    _, _, owner, _, recent = _world()
    fav = au.favourite_tracks(recent, owner, n=4)
    for u in range(recent.shape[0]):
        x, seen, want = recent[u].toarray()[0], set(), []
        for i in sorted(np.flatnonzero(x), key=lambda i: (-x[i], i)):
            if owner[i] >= 0 and owner[i] not in seen and len(want) < 4:
                seen.add(owner[i])
                want.append(i)
        assert sorted(fav[u].indices) == sorted(want)


def test_audio_lists_match_brute_force():
    rng, v, owner, done, recent = _world()
    fav, hub = au.favourite_tracks(recent, owner, n=4), v[rng.integers(0, 300, 50)]
    none = sp.csr_matrix((21, 40), dtype=np.float32)
    for top in (None, 3):
        who, rows = au.artist_vectors(owner, v, done, top=top)
        for h in (None, hub):
            got = gpu_models.recommend_new_artists(au.audio_scorer(v, rows, "cpu", h), fav, none, who, k=6, batch=5)
            for u in range(20):
                sims = v[fav[u].indices] @ rows.T
                if h is not None:
                    near = lambda s: np.sort(s, axis=1)[:, -10:].mean(axis=1)
                    sims = 2 * sims - near(sims)[:, None] - near(rows @ hub.T)
                best = {a: sims[:, who == a].max() for a in np.unique(who)}
                assert np.allclose([best[a] for a in got[u]], sorted(best.values(), reverse=True)[:6], atol=1e-5)
            assert (got[20] == -1).all()
            assert torch.isinf(au.audio_scorer(v, rows, "cpu", h)(fav[20:])).all()
