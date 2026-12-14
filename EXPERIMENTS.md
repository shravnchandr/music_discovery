# Experiments

Running log of hypotheses, diagnostics, model changes, and results for **music-specific behavioral modeling** on Yambda-50M (newest last).

## Standard setup (verified in E01–E02)

- **Dataset:** Yambda-50M (`yandex/yambda`, `flat/50m/multi_event.parquet` + `artist_item_mapping.parquet` + `embeddings.parquet`).
  - 47,790,449 total events: 46,467,212 `listen`, 881,456 `like`, 312,972 `unlike`, 107,776 `dislike`, 21,033 `undislike`.
  - 9,238 listening users, 877,168 unique tracks; `artist_item_mapping.parquet` covers 99.36% of unique tracks (1-to-1 primary artist); `embeddings.parquet` (128-d L2-normalized CNN audio spectrogram embeddings) covers 93.42% of unique tracks and 96.90% of listen events.
- **Timestamps:** Strictly in **seconds** binned to 5-second intervals (`min = 0`, `max = 26,000,000`, `diff_gcd = 5`, span **300.9 days**), verified by assertion (`data.verify_timestamps_seconds`). Each listen's timestamp marks **when playback ended**, not started.
- **`played_ratio_pct`:** Integer `0..159` (`0%` = 7.45%, `100%` = 53.23%, `>100%` = 0.47% from rewinding/replaying sections—too sparse for standalone loop modeling).
- **Warm-up & skew:** 43.8% of users start after day 30 and 30.3% after day 100. From E02 onward, all observation windows enforce a **per-user** 30-day warm-up (`timestamp >= user_first_ts + 30d`) plus a uniform 30-day forward lookahead (`timestamp <= ts_max - 30d`), and `prior_completions == 0` is termed **"unseen in log"** rather than "novel".
- **User concentration & `is_organic`:** Top 10% of users produce 35.8% of listens; 42.6% of users emit zero dislikes and top 10% produce 81.2% of all dislikes. `is_organic = 0` covers personalised feed and personalised playlists only (editorial charts and non-personalised surfaces count as `is_organic = 1`).
- **Uncertainty:** Report **both** event-pooled ratio-of-means (user-clustered bootstrap 95% CI) and **equal-weight per-user / paired within-user** bootstrap 95% CIs (`paired_user_ci`), 1,000 resamples. Primary future outcome is **30-day organic return** (`future_organic_complete`) to avoid recommender self-return bias.

---

## E01 · Initial Behavioral Diagnostics (`01_yambda_diagnostics.ipynb`) — **SUPERSEDED**

> **Superseded by E02–E03.** E01 used a global day-30 warm-up (misclassifying late-starting users' favourites as unseen), compared skips across familiarity levels without equal-familiarity baselines, pooled dislikes across all users, and did not stratify exposure/dormancy curves by context. Do not cite E01 figures (such as "organic familiar skips return 61.9% > completed listens"). Kept only as the historical record of the first pipeline scan.

---

## E02 · De-Confounded Behavioral Diagnostics & Audio Session Context (`02_controlled_diagnostics_and_audio.ipynb`) — **EXPLORATORY**

*(No pre-registered stop/go criteria; treat all E02 findings as exploratory pending E03 confound checks.)*

**Setup:** Per-user 30d warm-up + 30d uniform lookahead → **34,233,695** observation events across **8,163 users** (**28,308,126** events, 82.7%, have full causal audio context: `cos_sess` to previous completed track in the same session + `cos_long` to user's strictly past 30d warm-up centroid). Active dislikers (`>=5` dislikes): **2,169 users** (14.5M events).

### Test A · Skip vs. Completed Play at Equal Familiarity (Primary: 30d Organic Return)

| `is_organic` | Prior completions | Paired users | User comp | User skip | Paired `skip − comp` (95% CI) | User ratio (`skip/comp`) | Pooled ratio (`skip/comp`) |
|---|---|---:|---:|---:|---|---:|---|
| 0 (rec) | `0 (unseen)` | 7,269 | 7.68% | 3.82% | −3.86pp [−4.09, −3.60] | **0.497** | 0.654 [0.624, 0.685] |
| 0 (rec) | `1–2` | 6,469 | 10.67% | 7.35% | −3.33pp [−3.66, −3.01] | **0.688** | 0.864 [0.830, 0.900] |
| 0 (rec) | `3–9` | 5,421 | 18.70% | 14.65% | −4.05pp [−4.52, −3.58] | **0.783** | 1.027 [0.978, 1.077] |
| 0 (rec) | `10+` | 3,484 | 39.60% | 35.11% | −4.49pp [−5.35, −3.68] | **0.887** | 1.143 [1.076, 1.218] |
| 1 (organic) | `0 (unseen)` | 7,455 | 27.45% | 14.06% | −13.39pp [−13.75, −13.05] | **0.512** | 0.559 [0.545, 0.572] |
| 1 (organic) | `1–2` | 7,062 | 47.25% | 36.44% | −10.82pp [−11.19, −10.42] | **0.771** | 0.757 [0.745, 0.769] |
| 1 (organic) | `3–9` | 6,596 | 62.14% | 53.74% | −8.40pp [−8.83, −7.98] | **0.865** | 0.837 [0.829, 0.846] |
| 1 (organic) | `10+` | 5,262 | 75.66% | 69.49% | −6.18pp [−6.67, −5.67] | **0.918** | 0.901 [0.895, 0.906] |

*(Secondary outcome `future_complete` on `is_organic = 0` matches the same monotonic pattern: pooled ratio `0.326 → 0.497 → 0.640 → 0.775`, equal-weight user ratio `0.419 → 0.568 → 0.683 → 0.818`. Note how heavy users pushed `pooled_ratio > 1.0` for `is_organic=0, 3–9/10+` while equal-weight paired differences remained clearly negative—confirming the importance of per-user reporting.)*

**Active dislikers (`>=5` dislikes, paired within-user):**
- Recommender skips (`is_organic = 0`) dislike ≤30m drops monotonically with familiarity: `0 (unseen)` **2.25%** → `1–2` **1.43%** (`−0.77pp [−0.95, −0.60]`) → `3–9` **1.04%** (`−1.10pp`) → `10+` **0.63%** (`−1.18pp`).
- Dwell time on unseen recommender skips peaks at **15–60 s** (nearly 2× instant skips): `00–05s` **1.44%** → `05–15s` **2.11%** (`+0.67pp`) → `15–30s` **2.68%** (`+1.17pp`) → `30–60s` **2.78%** (`+1.30pp [+1.02, +1.59]`) → `60s+` **2.59%** (`+1.11pp`).

### Test B · Audio Embeddings & Acoustic Session Shift (28.3M events)

**B1 — Within-user acoustic similarity (`skip − complete`, paired 95% CI):**

| `is_organic` | Prior completions | `cos_sess` (`skip − comp`) | `cos_long` (`skip − comp`) | `acoustic_shift` (`cos_sess − cos_long`) |
|---|---|---|---|---|
| 0 (rec) | `0 (unseen)` | **−0.0450 [−0.0471, −0.0431]** | −0.0239 [−0.0257, −0.0223] | **−0.0211 [−0.0233, −0.0187]** |
| 0 (rec) | `1–2` | −0.0230 [−0.0256, −0.0202] | −0.0162 [−0.0181, −0.0142] | −0.0068 [−0.0103, −0.0036] |
| 0 (rec) | `3–9` | −0.0177 [−0.0211, −0.0144] | −0.0097 [−0.0121, −0.0075] | −0.0080 [−0.0118, −0.0042] |
| 0 (rec) | `10+` | −0.0194 [−0.0248, −0.0139] | −0.0084 [−0.0114, −0.0055] | −0.0110 [−0.0163, −0.0056] |
| 1 (organic) | `0 (unseen)` | **−0.0934 [−0.0959, −0.0906]** | −0.0351 [−0.0373, −0.0332] | **−0.0583 [−0.0614, −0.0549]** |
| 1 (organic) | `3–9` | −0.0391 [−0.0420, −0.0362] | −0.0135 [−0.0152, −0.0117] | −0.0257 [−0.0288, −0.0225] |

**B2 — Future organic return & dislikes across `acoustic_shift` quartiles (`is_organic = 0`; Q25=−0.279, Q50=−0.121, Q75=+0.046):**
- **Active-disliker dislikes on unseen rec skips:** Lowest in `Q1 (taste > sess)`: **2.11%** vs. `Q2` **2.59%** (`+0.47pp [+0.20, +0.74]`), `Q3` **2.59%** (`+0.48pp`), `Q4 (sess > taste)` **2.46%** (`+0.34pp [+0.06, +0.61]`).
- **30d organic return (`user_ratio = skip/comp`) on unseen rec skips:** Essentially **flat** across quartiles (`Q1` 0.490, `Q2` 0.478, `Q3` 0.478, `Q4` 0.497), though absolute skip return is slightly higher in Q1 (3.88% vs. 3.20%) because Q1 tracks have higher baseline `cos_long`. For familiar tracks (`1+`), `user_ratio` slightly *rises* in Q4 (`0.692 → 0.768`).

### Test C · De-Confounded Satiation (Context-Stratified Exposure + Recent 7-Day Density)

- **C1a (Fixed-composition `total >= 6`, exposures `1..6`, stratified by `is_organic`):**
  - `is_organic = 0` (rec): mean `played_ratio_pct` drops **−8.92pp [−9.46, −8.38]** within-user (`73.20 → 66.47`).
  - `is_organic = 1` (organic): drops only **−1.84pp [−2.30, −1.42]** within-user (`66.71 → 64.66`).
  - *(C1b all-tracks shows strong positive survivorship selection `+2.27pp` rec / `+11.85pp` organic from exposure 1→6, confirming why fixed composition and density controls are both necessary.)*
- **C2 (Recent 7-day play density at FIXED familiarity `3–9` prior completions, paired vs. `0 in 7d`):**

| `is_organic` | Plays in prior 7d | Paired users | User mean ratio | Paired diff vs. `0` | User skip rate | Paired skip diff vs. `0` |
|---|---|---:|---:|---|---:|---|
| 0 (rec) | `0 (none)` | 6,445 | 70.47 | ref | 30.67% | ref |
| 0 (rec) | `1` | 5,322 | 65.94 | **−5.24 [−5.75, −4.66]** | 35.23% | **+5.38pp [+4.77, +6.05]** |
| 0 (rec) | `2–3` | 4,623 | 64.93 | **−5.52 [−6.24, −4.81]** | 36.21% | **+5.52pp [+4.74, +6.36]** |
| 0 (rec) | `4+` | 3,367 | 66.35 | −1.98 [−2.91, −1.00] | 34.64% | +1.74pp [+0.62, +2.77] |
| 1 (organic) | `0 (none)` | 7,271 | 67.78 | ref | 33.35% | ref |
| 1 (organic) | `1` | 7,051 | 66.17 | −1.58 [−1.93, −1.22] | 34.94% | +1.54pp [+1.13, +1.97] |
| 1 (organic) | `2–3` | 6,941 | 67.89 | +0.31 [−0.11, +0.72] | 33.01% | −0.60pp [−1.06, −0.17] |
| 1 (organic) | `4+` | 6,408 | 69.14 | **+2.55 [+2.01, +3.04]** | 31.71% | **−2.81pp [−3.35, −2.26]** |

### Test D · Inter-Play Gap Dose-Response at Fixed Familiarity (`3–9` prior completions)

- **Recommender trigger share (`is_organic = 0`) by gap length:** `<1d` **17.0%** (user mean 18.6%) → `1–7d` **36.4%** → `7–30d` **63.8%** → `30–60d` **61.7%** → `60d+` **62.6%** (user mean 53.9%, `+33.1pp`). Long-gap comebacks are predominantly recommender-triggered.
- **Gap dose-response (paired within-user vs. `<1d`):**

| `is_organic` | Gap since prev play | Paired users | User mean ratio | Paired ratio diff vs. `<1d` | User skip rate | Paired skip diff vs. `<1d` |
|---|---|---:|---:|---|---:|---|
| 0 (rec) | `<1d` | 5,207 | 61.19 | ref | 40.00% | ref |
| 0 (rec) | `1–7d` | 4,487 | 70.59 | **+9.06 [+8.19, +9.89]** | 30.41% | **−9.14pp [−9.97, −8.26]** |
| 0 (rec) | `7–30d` | 4,908 | 71.19 | **+10.27 [+9.55, +11.00]** | 29.91% | **−10.37pp [−11.10, −9.67]** |
| 0 (rec) | `30–60d` | 4,648 | 70.84 | **+9.20 [+8.40, +9.96]** | 30.29% | **−9.30pp [−10.14, −8.49]** |
| 0 (rec) | `60d+` | 4,374 | 70.08 | **+8.34 [+7.56, +9.24]** | 31.12% | **−8.30pp [−9.16, −7.49]** |
| 1 (organic) | `<1d` | 7,297 | 66.53 | ref | 34.44% | ref |
| 1 (organic) | `1–7d` | 6,964 | 70.05 | **+3.29 [+2.90, +3.68]** | 30.83% | **−3.31pp [−3.75, −2.92]** |
| 1 (organic) | `7–30d` | 6,933 | 68.24 | +1.63 [+1.21, +2.05] | 32.84% | −1.47pp [−1.93, −0.99] |
| 1 (organic) | `30–60d` | 6,113 | 65.69 | −0.63 [−1.17, −0.04] | 35.47% | +0.86pp [+0.27, +1.50] |
| 1 (organic) | `60d+` | 5,400 | 65.48 | **−1.16 [−1.82, −0.51]** | 35.86% | **+1.60pp [+0.87, +2.27]** |

### Conclusions (Exploratory) & Remaining Confounds

1. **Test A — Skips predict lower return at every familiarity level:** Within the same user and familiarity bin, skips have strictly lower 30-day organic return than completed plays for both recommended and organic listens (directly correcting E01's claim that treating skips as negative "punishes favourites").
   - For **recommended plays (`is_organic = 0`)**, the paired absolute gap is essentially **flat** across familiarity (`−3.86, −3.33, −4.05, −4.49 pp`); the *ratio* moves toward 1 (`0.497 → 0.887`) only because the baseline return rate rises with familiarity.
   - For **organic plays (`is_organic = 1`)**, the paired absolute gap *does* shrink with familiarity (`−13.39 → −6.18 pp`, ratio `0.512 → 0.918`).
   - Among active dislikers (`>=5` dislikes), explicit dislike rates on skips fall monotonically with familiarity (`2.25% → 0.63%` rec), and by dwell time **plateau from 15 s onward** (`1.44%` at `0–5s` → `2.11%` at `5–15s` → `2.68%, 2.78%, 2.59%` at `15–30s / 30–60s / 60s+`).
2. **Test B — Audio acoustic-shift hypothesis is NULL:** On the pre-stated question (does `acoustic_shift = cos_sess − cos_long` separate context skips from taste skips?), the per-user `skip/comp` organic return ratio is flat across quartiles (`0.490, 0.478, 0.478, 0.497`), and active-disliker dislike differences are small (`0.34–0.48 pp`) and non-monotonic across Q2–Q4. Raw `cos_sess` differences (`−0.02` to `−0.09`) lack a scale benchmark and do not control for same-artist continuity. No evidence here yet to add audio features to session models.
3. **Test C — Satiation asymmetry is confounded by context migration and skip-counting:**
   - The sharper recommended exposure drop (`−8.92 pp`) vs. organic (`−1.84 pp`) may reflect tracks a user likes migrating from recommended to organic plays (39% of tracks switch context across plays 1–6), leaving less-liked tracks in later recommended plays.
   - `recent_7d_plays` counted prior skips and same-session repeats, so the recommended density dip (`−5.2` to `−5.5 pp`) may partly reflect skip clustering rather than completion-driven satiation.
   - By contrast, the **organic `4+` play binge result** (`+2.55 pp` depth, `−2.81 pp` skips) is solid, since skip-clustering bias works *against* it.
4. **Test D — Plateau after ~1 week, not an inverted-U, and no nostalgia bounce:** On recommended plays, gap gains plateau from `1–7d` onward (`+9.06, +10.27, +9.20, +8.34 pp` with overlapping CIs) relative to a weak `<1d` reference group (40% skips from rapid feed repeats). On organic plays, long gaps (`30–60d+`) are slightly shallower (`−0.63, −1.16 pp`), showing no nostalgia bounce.
5. **Remaining caveats (addressed directly in E03):** Context migration across exposures 1–6; `recent_7d_plays` including prior skips and same-session repeats; same-artist continuity in `cos_sess`; `0%` play-ratio listens lumped into skips; active dislikers defined using dislikes from the full log (future leakage); single platform (Yandex Music) and 10k user sample; `is_organic = 1` includes editorial/chart surfaces. Also fixed after E02: (a) `prepare_listens` previously joined `artist_map` *after* `.sort()`, allowing Polars' lazy hash-join to reorder a small fraction of rows (~0.06% in synthetic check)—fixed to sort *after* the join with a monotonic invariant test; (b) Kaggle cache moved to `/kaggle/temp` so caches never download as kernel output.

---

## E03 · Confound Checks (`03_confound_checks.ipynb`) — **PRE-REGISTERED**

**Pre-registered stop/go criteria (written prior to running on Kaggle):**

1. **Single-context exposure curve (C1 fix):** Restrict to `(uid, item_id)` pairs whose first exposure occurs after per-user 30d warm-up AND whose exposures `1..6` stay strictly in one context (`all-rec` or `all-organic`). **GO:** On `all-rec`, paired within-user `played_ratio_pct` drops by ≥ 3.0pp from exposure 1 to 6 (95% CI excluding 0).
2. **Completion-only recent 7d density (C2 fix):** At fixed familiarity (`3–9` prior completions, after per-user 30d warm-up), restrict to cross-session plays (`session_id != prev_item_session_id`) whose previous play of the same track was a completion (`prev_item_ratio >= 50`), binned by **`recent_7d_completions`** (`0`, `1`, `2–3`, `4+`). **GO:** On `is_organic = 0`, `2–3` recent completions reduces paired within-user `played_ratio_pct` by ≥ 2.0pp (and raises skip rate by ≥ 2.0pp) vs. `0` (95% CI excluding 0).
3. **Different-artist-only audio continuity (B fix):** Restrict Test B to `same_artist_as_prev_comp == 0` (excluding same-artist album/playlist runs). **GO:** On unseen recommender listens (`is_organic = 0, prior_completions = 0`), paired within-user `cos_sess (skip − complete) <= −0.015` and `acoustic_shift < 0` (95% CIs excluding 0).
4. **`0%` play-ratio audit:** Separate `0% (zero)` from `1–49% (skip)` and `50%+ (complete)` within each familiarity × `is_organic` stratum. **Decision rule:** If `0%` differs from `1–49%` by > 5pp on 30d organic return OR < 0.5× on active-disliker dislike rate, model `0%` separately from `1–49%` skips in Phase 2.
5. **Causal warm-up active dislikers:** Define active dislikers strictly from dislikes emitted in each user's first 30 days (`>= 2` warm-up dislikes, zero future leakage). **GO:** Familiarity drop (`0 unseen` → `3–9`/`10+`) and dwell rise (`00–05s` → `15–60s`) remain statistically significant (95% CIs excluding 0).
6. **Sanity re-check:** Re-run Test A (skip vs. complete organic return) and Test D (gap dose-response) with the fixed post-join sort order to verify E02 numbers were unaffected.

*(Results pending Kaggle execution.)*
