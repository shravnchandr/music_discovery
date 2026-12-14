"""Loading Yambda-50M from Hugging Face (or local cache) and synthetic data for tests.

Verified Yambda (`yandex/yambda`, Yandex Music 2025) facts:
- `flat/50m/multi_event.parquet`: uid, item_id, timestamp, is_organic, played_ratio_pct,
  track_length_seconds, event_type (`listen`, `like`, `unlike`, `dislike`, `undislike`).
- `timestamp` is in **seconds** rounded to 5-second bins (0 .. 26,000,000 s ≈ 300.9 days)
  and marks **when playback ended**, not when it started.
- `played_ratio_pct` is integer 0..159 (7.6% zero, 52% exactly 100, ~0.47% >100 from
  rewinding/replaying sections—too rare for standalone loop analysis).
- `is_organic = 0` covers personalised feed and personalised playlists only; editorial
  charts and non-personalised surfaces count as `is_organic = 1`.
- `artist_item_mapping.parquet`: artist_id, item_id (some tracks have multiple artists).
- `embeddings.parquet`: item_id, embed (128-d), normalized_embed (128-d L2-normalized CNN
  audio spectrogram embeddings, ~7.72M tracks total, ~13.8 GB full file).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl

HF_REPO = "yandex/yambda"
DEFAULT_SCALE = "50m"
TIMESTAMP_BIN_SECONDS = 5


def cache_dir() -> Path:
    env = os.environ.get("MUSICBEHAV_CACHE_DIR")
    if env:
        return Path(env)
    # Never write caches to /kaggle/working (Kaggle downloads /kaggle/working as kernel output!)
    if Path("/kaggle/temp").exists():
        return Path("/kaggle/temp/yambda_cache")
    if Path("/kaggle/working").exists():
        return Path("/tmp/yambda_cache")
    return Path("data/yambda")


def fetch_yambda_file(filename: str, root: Path | None = None) -> Path:
    """Return local path to a file from `yandex/yambda`, downloading from HF if absent."""
    base = Path(root) if root is not None else cache_dir()
    local = base / filename
    if local.exists():
        return local
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        matches = list(kaggle_input.rglob(Path(filename).name))
        if matches:
            return matches[0]
    from huggingface_hub import hf_hub_download

    base.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=HF_REPO,
        filename=filename,
        repo_type="dataset",
        local_dir=str(base),
    )
    return Path(downloaded)


def load_multi_event(
    scale: str = DEFAULT_SCALE,
    *,
    lazy: bool = True,
    root: Path | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    path = fetch_yambda_file(f"flat/{scale}/multi_event.parquet", root=root)
    return pl.scan_parquet(path) if lazy else pl.read_parquet(path)


def load_listens(
    scale: str = DEFAULT_SCALE,
    *,
    lazy: bool = True,
    root: Path | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    path = fetch_yambda_file(f"flat/{scale}/listens.parquet", root=root)
    return pl.scan_parquet(path) if lazy else pl.read_parquet(path)


def load_artist_mapping(
    *,
    lazy: bool = True,
    deduplicate: bool = True,
    root: Path | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    """Load `artist_item_mapping.parquet`. By default keeps one primary artist per `item_id`."""
    path = fetch_yambda_file("artist_item_mapping.parquet", root=root)
    lf = pl.scan_parquet(path)
    if deduplicate:
        lf = lf.unique(subset=["item_id"], keep="first")
    return lf if lazy else lf.collect()


def verify_timestamps_seconds(timestamps: pl.Series | np.ndarray) -> dict[str, float | int]:
    """Assert timestamps are in seconds binned to 5s and return span diagnostics."""
    arr = np.asarray(timestamps, dtype=np.int64)
    arr = np.sort(arr[arr >= 0])
    if arr.size < 2:
        raise ValueError("Need at least 2 timestamps to verify units")
    diffs = np.diff(arr)
    pos = diffs[diffs > 0]
    g = int(np.gcd.reduce(pos[:100_000])) if pos.size else 0
    span = int(arr[-1] - arr[0])
    if g != TIMESTAMP_BIN_SECONDS:
        raise AssertionError(
            f"Expected timestamps in seconds binned to {TIMESTAMP_BIN_SECONDS}s (gcd=5), got gcd={g}, span={span}"
        )
    return {
        "min_sec": int(arr[0]),
        "max_sec": int(arr[-1]),
        "span_sec": span,
        "span_days": round(span / 86400.0, 1),
        "diff_gcd": g,
    }


def load_filtered_embeddings(
    item_ids: np.ndarray | pl.Series,
    *,
    dtype: np.dtype = np.float16,
    cache_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream-filter `yandex/yambda` `embeddings.parquet` to only `item_ids` present in our slice.

    Reads only `["item_id", "normalized_embed"]` row-group by row-group over HTTP via
    `HfFileSystem` (skipping the raw `embed` column and never writing the 13.8 GB file to disk).
    Returns `(sorted_item_ids: uint32[M], vectors: dtype[M, D])` with L2-normalized vectors.
    """
    if cache_path is not None and Path(cache_path).exists():
        d = np.load(cache_path)
        return d["item_ids"], d["vectors"].astype(dtype, copy=False)

    keep = np.unique(np.asarray(item_ids, dtype=np.uint32))

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    hf_path = f"datasets/{HF_REPO}/embeddings.parquet"

    matched_ids: list[np.ndarray] = []
    matched_vecs: list[np.ndarray] = []

    with fs.open(hf_path, "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["item_id", "normalized_embed"])
            ids = tbl["item_id"].to_numpy(zero_copy_only=False).astype(np.uint32)
            pos = np.searchsorted(keep, ids)
            hit = (pos < keep.size) & (keep[np.minimum(pos, keep.size - 1)] == ids)
            if not hit.any():
                continue
            col = tbl["normalized_embed"].filter(pa.array(hit))
            sub_ids = ids[hit]
            valid = col.is_valid().to_numpy(zero_copy_only=False)
            if not valid.all():
                col = col.filter(pa.array(valid))
                sub_ids = sub_ids[valid]
            if len(sub_ids) == 0:
                continue
            chunk = col.combine_chunks()
            vals = chunk.values.to_numpy(zero_copy_only=False)
            if vals.size == len(sub_ids) * 128:
                vecs = vals.reshape(len(sub_ids), 128).astype(dtype)
            else:
                vecs = np.vstack(chunk.to_numpy(zero_copy_only=False)).astype(dtype)
            matched_ids.append(sub_ids)
            matched_vecs.append(vecs)

    if not matched_ids:
        return np.empty(0, dtype=np.uint32), np.empty((0, 128), dtype=dtype)

    all_ids = np.concatenate(matched_ids)
    all_vecs = np.vstack(matched_vecs)
    order = np.argsort(all_ids)
    all_ids, all_vecs = all_ids[order], all_vecs[order]
    # Deduplicate if any item_id appears more than once
    all_ids, uniq_idx = np.unique(all_ids, return_index=True)
    all_vecs = all_vecs[uniq_idx]

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, item_ids=all_ids, vectors=all_vecs)
    return all_ids, all_vecs


def make_synthetic_yambda(
    n_users: int = 80,
    n_items: int = 300,
    n_artists: int = 40,
    days: int = 180,
    embed_dim: int = 16,
    seed: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame, tuple[np.ndarray, np.ndarray]]:
    """Deterministic synthetic Yambda-schema dataset + unit audio embeddings for unit/smoke tests.

    NOTE: Synthetic data validates code invariants only—never behavioral hypotheses.
    Returns `(multi_event, artist_map, (emb_item_ids, emb_vectors))`.
    """
    rng = np.random.default_rng(seed)
    item_ids = np.arange(n_items, dtype=np.uint32)
    artist_ids = rng.integers(0, n_artists, size=n_items, dtype=np.uint32)
    track_lens = (rng.integers(24, 60, size=n_items) * 5).astype(np.uint32)
    artist_map = pl.DataFrame({"artist_id": artist_ids, "item_id": item_ids})

    # Synthetic L2-normalized audio embeddings clustered by artist
    artist_centers = rng.standard_normal((n_artists, embed_dim))
    raw_emb = artist_centers[artist_ids] + 0.35 * rng.standard_normal((n_items, embed_dim))
    raw_emb /= np.linalg.norm(raw_emb, axis=1, keepdims=True) + 1e-9
    emb_vecs = raw_emb.astype(np.float32)

    rows_uid: list[int] = []
    rows_item: list[int] = []
    rows_ts: list[int] = []
    rows_org: list[int] = []
    rows_ratio: list[int | None] = []
    rows_len: list[int | None] = []
    rows_type: list[str] = []

    def emit(u: int, it: int, ts: int, org: int, ratio: int | None, etype: str) -> None:
        rows_uid.append(u)
        rows_item.append(it)
        rows_ts.append(ts)
        rows_org.append(org)
        rows_ratio.append(ratio)
        rows_len.append(int(track_lens[it]) if etype == "listen" else None)
        rows_type.append(etype)

    max_ts = days * 86400
    for u in range(n_users):
        perm = rng.permutation(n_items)
        favs = perm[:14]
        disliked_pool = perm[14:30]
        neutral_pool = perm[30:]
        # Stagger user start dates to mimic Yambda's late-starting users
        start_day = 0 if u < int(0.6 * n_users) else int(rng.integers(35, 90))
        ts = int((start_day * 86400 + rng.integers(0, 86400)) // 5 * 5)
        fav_plays = {int(it): 0 for it in favs}
        is_disliker = u < int(0.5 * n_users)

        while ts < max_ts:
            sess_len = int(rng.integers(6, 15))
            for _ in range(sess_len):
                if ts >= max_ts:
                    break
                r = rng.random()
                if r < 0.38:
                    it = int(rng.choice(favs))
                    c = fav_plays[it]
                    org = int(rng.random() < 0.6)
                    ratio = int(rng.choice([100, 100, 95, 110])) if c < 4 else int(rng.choice([20, 40, 80, 100]))
                    emit(u, it, ts, org, ratio, "listen")
                    if ratio >= 50:
                        fav_plays[it] += 1
                    ts += max(15, int(track_lens[it] * min(ratio, 100) / 100) // 5 * 5)
                elif r < 0.58:
                    it = int(rng.choice(disliked_pool))
                    ratio = int(rng.integers(0, 35))
                    emit(u, it, ts, 0, ratio, "listen")
                    if is_disliker and rng.random() < 0.25:
                        emit(u, it, ts + 10, 0, None, "dislike")
                    ts += max(10, int(track_lens[it] * max(ratio, 5) / 100) // 5 * 5)
                elif r < 0.76:
                    played_favs = [k for k, v in fav_plays.items() if v >= 1]
                    if played_favs:
                        it = int(rng.choice(played_favs))
                        ratio = int(rng.integers(0, 20))
                        emit(u, it, ts, 0, ratio, "listen")
                        if is_disliker and rng.random() < 0.01:
                            emit(u, it, ts + 5, 0, None, "dislike")
                        ts += 15
                    else:
                        it = int(rng.choice(favs))
                        emit(u, it, ts, 1, 100, "listen")
                        fav_plays[it] += 1
                        ts += int(track_lens[it])
                elif r < 0.88:
                    it = int(rng.choice(neutral_pool))
                    ratio = int(rng.integers(0, 40))
                    emit(u, it, ts, 1, ratio, "listen")
                    ts += 20
                else:
                    it = int(rng.choice(neutral_pool))
                    org = int(rng.random() < 0.45)
                    ratio = int(rng.integers(60, 101))
                    emit(u, it, ts, org, ratio, "listen")
                    ts += int(track_lens[it])

            ts += int(rng.integers(4 * 3600, 72 * 3600) // 5 * 5)

    events = pl.DataFrame(
        {
            "uid": pl.Series(rows_uid, dtype=pl.UInt32),
            "item_id": pl.Series(rows_item, dtype=pl.UInt32),
            "timestamp": pl.Series(rows_ts, dtype=pl.UInt32),
            "is_organic": pl.Series(rows_org, dtype=pl.UInt8),
            "played_ratio_pct": pl.Series(rows_ratio, dtype=pl.UInt16),
            "track_length_seconds": pl.Series(rows_len, dtype=pl.UInt32),
            "event_type": pl.Series(rows_type, dtype=pl.Utf8),
        }
    ).sort(["uid", "timestamp"])

    return events, artist_map, (item_ids, emb_vecs)
