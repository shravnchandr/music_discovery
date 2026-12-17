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
- Dwell time on unseen recommender skips plateaus from **15 s onward** (nearly 2× instant skips): `00–05s` **1.44%** → `05–15s` **2.11%** (`+0.67pp`) → `15–30s` **2.68%** (`+1.17pp`) → `30–60s` **2.78%** (`+1.30pp [+1.02, +1.59]`) → `60s+` **2.59%** (`+1.11pp`).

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
- **30d organic return (`user_ratio = skip/comp`) on unseen rec skips:** Essentially **flat** across quartiles (`Q1` 0.490, `Q2` 0.478, `Q3` 0.478, `Q4` 0.497); both completed return (`7.93% → 6.43%`) and skip return (`3.88% → 3.20%`) decrease together from Q1 to Q4. For familiar tracks (`1+`), `user_ratio` slightly *rises* in Q4 (`0.692 → 0.768`).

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
   - **Correction (E07 Q1):** the two bullets above describe percentage points only. As a ratio or odds ratio the penalty shrinks with familiarity for both sources, so no recommended-vs-organic difference is claimed.
   - Among active dislikers (`>=5` dislikes), explicit dislike rates on skips fall monotonically with familiarity (`2.25% → 0.63%` rec), and by dwell time **plateau from 15 s onward** (`1.44%` at `0–5s` → `2.11%` at `5–15s` → `2.68%, 2.78%, 2.59%` at `15–30s / 30–60s / 60s+`).
2. **Test B — Audio acoustic-shift hypothesis is NULL:** On the pre-stated question (does `acoustic_shift = cos_sess − cos_long` separate context skips from taste skips?), the per-user `skip/comp` organic return ratio is flat across quartiles (`0.490, 0.478, 0.478, 0.497`), and active-disliker dislike differences are small (`0.34–0.48 pp`) and non-monotonic across Q2–Q4. Raw `cos_sess` differences (`−0.02` to `−0.09`) lack a scale benchmark and do not control for same-artist continuity. No evidence here yet to add audio features to session models.
3. **Test C — Satiation asymmetry is confounded by context migration and skip-counting:**
   - The sharper recommended exposure drop (`−8.92 pp`) vs. organic (`−1.84 pp`) may reflect tracks a user likes migrating from recommended to organic plays (39% of tracks switch context across plays 1–6), leaving less-liked tracks in later recommended plays.
   - `recent_7d_plays` counted prior skips and same-session repeats, so the recommended density dip (`−5.2` to `−5.5 pp`) may partly reflect skip clustering rather than completion-driven satiation.
   - By contrast, the **organic `4+` play binge result** (`+2.55 pp` depth, `−2.81 pp` skips) is solid, since skip-clustering bias works *against* it.
4. **Test D — Plateau after ~1 week, not an inverted-U, and no nostalgia bounce:** On recommended plays, gap gains plateau from `1–7d` onward (`+9.06, +10.27, +9.20, +8.34 pp` with overlapping CIs) relative to a weak `<1d` reference group (40% skips from rapid feed repeats). On organic plays, long gaps (`30–60d+`) are slightly shallower (`−0.63, −1.16 pp`), showing no nostalgia bounce.
5. **Remaining caveats (addressed directly in E03):** Context migration across exposures 1–6; `recent_7d_plays` including prior skips and same-session repeats; same-artist continuity in `cos_sess`; `0%` play-ratio listens lumped into skips; active dislikers defined using dislikes from the full log (future leakage); single platform (Yandex Music) and 10k user sample; `is_organic = 1` includes editorial/chart surfaces. Also fixed after E02: (a) `prepare_listens` previously joined `artist_map` *after* `.sort()`, allowing Polars' lazy hash-join to reorder a small fraction of rows (~0.06% in synthetic check)—fixed to sort *after* the join with a monotonic invariant test; (b) Kaggle cache moved to `/kaggle/temp` so caches never download as kernel output.

---

## E03 · Pre-Registered Confound Checks (`03_confound_checks.ipynb`)

**Code fixes included before this run:** (1) `prepare_listens` attaches `.with_row_index("_orig_row")` before the `artist_map` join and sorts by `["uid", "timestamp", "_orig_row"]` after it, guaranteeing deterministic file-order preservation on same-timestamp ties; (2) Kaggle data cache writes to `/tmp/yambda_cache` (`build/kaggle` total 980 KB, zero data leak). Multi-artist share of unique tracks in `artist_item_mapping.parquet`: **0.02%**.

**Pre-registered stop/go criteria (amended prior to seeing any E03 output; first run cancelled before completion):**

| # | Test | Pre-registered criterion | E03 Result | Verdict |
|---|---|---|---|---|
| 1 | Exposure asymmetry (`first_play_is_organic`, warmed-up `>=6` pairs) | Rec 1→6 drop ≥ 3.0pp AND paired asymmetry `(rec_6−rec_1)−(org_6−org_1)` ≤ −2.0pp (95% CIs excl. 0) | Rec drop −6.63pp [−7.27, −6.09]; org drop −1.65pp [−2.17, −1.12]; paired asymmetry −4.38pp [−5.09, −3.60] (`n=5,813`). **Confounded:** feed-started tracks migrate into organic play (~12pp shallower), driving most of the drop; plays staying on the feed barely decline. | **Not established (migration confound)** |
| 2 | Completion-only 7d density (`gap <= 7d`, cross-session, prev completed, fam `3–9`, ref=`1`) | On `is_organic=0`, `2–3` vs `1` drops depth ≥ 1.5pp and raises skip ≥ 1.5pp (95% CIs excl. 0) | On `is_organic=0`: `2–3` vs `1` is **+0.81pp [−0.03, +1.62]** depth (`−0.86pp` skip); `4+` vs `1` is **+4.12pp [+2.86, +5.36]** (`−4.45pp` skip) | **NO-GO (Falsified)** |
| 3 | Different-artist-only audio continuity (`same_artist_as_prev_comp == 0`) | On unseen rec (`is_organic=0, prior=0`), `cos_sess <= −0.015` and `acoustic_shift < 0` (95% CIs excl. 0) | `cos_sess` = **−0.0459 [−0.0479, −0.0439]** (**−0.186 SD**, SD=0.2473); `acoustic_shift` = **−0.0217 [−0.0241, −0.0195]** (**−0.084 SD**, SD=0.2578) | **GO (small SD effect)** |
| 4 | `0%` play-ratio audit (`0%` vs `1–49%`, equal-weight per-user) | Separate `0%` in Phase 2 if > 5.0pp diff on 30d organic return OR < 0.5× active-disliker dislike rate | Organic return within ±2.2pp everywhere; causal active-disliker dislike ratio is **0.445–0.488 (< 0.5×)** for `0`, `1–2`, `3–9` (`1.41%` vs `2.89%` unseen), but **0.77** (`0.63%` vs `0.82%`, CI incl. 0) for `10+` | **Separate `0%` token (met for 0–9)** |
| 5 | Causal warm-up active dislikers (`>=2` dislikes in user's first 30d; `n=1,149` in obs) | Familiarity drop (`0` → `3–9`/`10+`) and dwell rise (`0–5s` → `15–60s`) significant (95% CIs excl. 0) | Familiarity: `2.67% → 1.26% (−1.53pp) → 0.75% (−1.84pp)`; Dwell: `1.76% → 3.27% (+1.50pp) / 3.42% (+1.61pp) / 3.21% (+1.42pp)` | **GO** |
| 6 | Deterministic sort sanity re-check (exact E02 Test A & Test D slices) | Every point estimate falls inside E02's 95% CI | All 8 Test A and all 10 Test D point estimates match E02 within ≤ 0.09pp and sit squarely inside E02's 95% CIs | **PASS (Unaffected)** |

### Key Detailed Tables

**Test 1 · Context-controlled exposure `1..6` (warmed-up pairs reaching `>=6` exposures; 38.7% switched, 33.1% all-rec, 28.2% all-organic):**
- Primary (`first_play_is_organic`, fixed cohort from play 1):
  - Started on recommender (`0`, 631,756 pairs, 6,224 users): `74.50 → 71.66 → 70.72 → 70.15 → 69.22 → 67.88` (**−6.63pp [−7.27, −6.09]**).
  - Started organic (`1`, 416,715 pairs, 6,881 users): `67.33 → 67.13 → 66.88 → 66.84 → 66.39 → 65.67` (**−1.65pp [−2.17, −1.12]**).
  - Paired within-user asymmetry (`n=5,813`): **−4.38pp [−5.09, −3.60]**.
- Secondary (pure 6/6 single-context pairs—selected non-migrating subsets): `all-rec (6/6)` drops **−11.97pp [−12.73, −11.22]** (`79.36 → 67.39`); `all-organic (6/6)` rises **+1.94pp [+1.29, +2.58]** (`62.52 → 64.46`); paired asymmetry **−14.36pp [−15.46, −13.21]**.

**Test 2 · Completion-only recent 7d density (`gap <= 7d`, cross-session, `prev_item_ratio >= 50`, fam `3–9`, 3.03M events):**

| `is_organic` | `recent_7d_completions` | Paired users | User mean ratio | Paired ratio diff vs `1` | User skip rate | Paired skip diff vs `1` |
|---|---|---:|---:|---|---:|---|
| 0 (rec) | `1 (ref)` | 4,884 | 71.10 | ref | 29.92% | ref |
| 0 (rec) | `2–3` | 3,766 | 71.63 | +0.81 [−0.03, +1.62] | 29.34% | −0.86pp [−1.77, +0.04] |
| 0 (rec) | `4+` | 2,173 | 73.87 | **+4.12 [+2.86, +5.36]** | 26.78% | **−4.45pp [−5.92, −2.91]** |
| 1 (organic) | `1 (ref)` | 6,944 | 70.12 | ref | 30.78% | ref |
| 1 (organic) | `2–3` | 6,590 | 74.06 | **+4.18 [+3.79, +4.60]** | 26.58% | **−4.47pp [−4.92, −4.01]** |
| 1 (organic) | `4+` | 5,736 | 77.79 | **+8.79 [+8.30, +9.30]** | 22.62% | **−9.29pp [−9.92, −8.71]** |

**Test 3 · Different-artist-only audio continuity (`same_artist_as_prev_comp == 0`):**
- Same-artist share of in-session audio-covered transitions: **0.80%** on `is_organic = 0`, **19.63%** on `is_organic = 1`.
- On different-artist transitions (`cos_sess` SD = `0.2473`), `cos_sess (skip − complete)`:
  - `is_organic = 0`: `0 (unseen)` **−0.0459 (−0.186 SD)**, `1–2` **−0.0345 (−0.140 SD)**, `3–9` **−0.0270 (−0.109 SD)**, `10+` **−0.0202 (−0.082 SD)**.
  - `is_organic = 1`: `0 (unseen)` **−0.0735 (−0.297 SD)**, `1–2` **−0.0419 (−0.170 SD)**, `3–9` **−0.0324 (−0.131 SD)**, `10+` **−0.0242 (−0.098 SD)**.
  - *(A small-to-modest cross-artist effect of −0.19 to −0.30 SD on unseen tracks persists after removing same-artist transitions.)*

### Synthesis: What Survived vs. What Died Before Phase 2 Modeling

- **Survived cleanly:**
  1. **Skips are negative at every familiarity level**, with a flat absolute organic-return penalty on rec plays (`−3.3` to `−4.5pp`), a shrinking absolute penalty on organic plays (`−13.4 → −6.2pp`), and a 3.6× familiarity drop in causal active-disliker explicit dislikes (`2.67% → 0.75%`).
     *Correction (E07 Q1): the flat-vs-shrinking contrast holds only in percentage points and is no longer claimed as a difference between sources.*
  2. **Interaction granularity matters:** `0%` plays carry `< 0.5×` the explicit dislike rate of `1–49%` skips for familiarity `0`, `1–2`, and `3–9` (ratios `0.445–0.488`, close to the `0.5` cutoff; did not hold at `10+`, ratio `0.77`, CI incl. 0), and dislikes on unseen rec skips rise from `0–5s` (`1.76%`) to a plateau from `15s+` (`3.21–3.42%`).
  3. **Same-day (`<1d`) repeat penalty on feeds (Test D)** AND **cross-artist acoustic continuity (`−0.19` to `−0.30 SD`, Test 3)** are both real, though standardized audio continuity is modest.
- **Not established / died:**
  1. **Rec-vs-organic exposure asymmetry (Test 1):** **Not established.** Even splitting by `first_play_is_organic`, feed-started tracks migrate into organic play (which is ~12pp shallower) over plays 2–6; comparing within current context is needed before claiming faster feed satiation.
  2. **7-day completion satiation (Test 2):** Falsified under the pre-registered control (explaining E02's dip via skip-counting and the `>7d` gap). Within `gap <= 7d`, `4+` completions in a week selects tracks the user is actively enjoying right now (consistent with stable preference), which is not evidence of a momentum dynamic and does not rule out satiation in general.
  3. **Acoustic shift separating context skips from taste skips on long-term return (E02 Test B2):** Null.
  4. **Nostalgia bounce after long dormancy (E01/E02 Test D):** Null (organic plays cool slightly at 30–60d+; rec plays plateau after ~1 week).

---

## E04 · Phase 2 Temporal Benchmark & Classic Baselines (`04_temporal_benchmark.ipynb`) — **PRE-REGISTERED (AMENDED BEFORE RESULTS)**

> **Protocol note:** The protocol below is copied verbatim from commit `a663839`, written before any E04 results. Its references to "E05" mean the skip-aware modelling experiment, since renamed E06.

**Goal:** Establish a leak-free, high-power temporal evaluation benchmark on full Yambda-50M and lock in tuned completion-only baselines (`>=50%`) that E05's behavioral skip-aware models must beat.

### Pre-registered Evaluation Protocol
- **Temporal 3-way split** (strictly in seconds, with a **30-minute (`1,800 s`) boundary gap** before each evaluation window to reduce session-edge overlap; note a continuous session longer than 30 min can still span the boundary):
  - **Test window:** `[t_max − 14d, t_max]` (last 14 days); test-time training uses `< t_max − 14d − 1800s`.
  - **Validation window:** `[t_max − 28d, t_max − 14d − 1800s)` (preceding 14 days); validation training uses `< t_max − 28d − 1800s`.
- **Two evaluation tracks (top-20, seeded random tie-breaking `tie_seed=0`):**
  1. **Track A — Never-Completed Organic Discovery (PRIMARY):** targets are tracks with `is_organic == 1` and `played_ratio_pct >= 50%` in the eval window that the user had **never completed** (`played_ratio_pct >= 50%`) in training. Already-completed training tracks are excluded from the candidate list; tracks only *skipped* in training remain eligible candidates and targets (specifically allowing E05 to test whether suppressing/weighting prior skips improves discovery). Evaluated over all users with ≥ 1 training completion and ≥ 1 Track A target. *(Secondary table: Never-Completed All-Source Discovery, `is_organic in {0, 1}`.)*
  2. **Track B — Full Organic Listening (`new_only=False`):** targets are all tracks with `is_organic == 1` and `played_ratio_pct >= 50%` in the eval window (no exclusion of training tracks), measuring repeat + discovery jointly.
- **Reachability ceiling (reported explicitly):** Report the share of Track A targets present in training and the share reachable under `min_users = 5`, so raw Recall@20 can be interpreted against the collaborative ceiling.
- **Metrics (equal-weight per-user means, paired bootstrap 95% CIs over users, 2,000 resamples):**
  - Primary accuracy: **Recall@20** (capped by `min(20, |targets|)`), **NDCG@20**, **Hit@20**.
  - Descriptive exposure diagnostics *(NOT safety metrics)*: **SkipHit@20** (raw overlap with eval `1–49%` skips — largely reflects similarity to Yandex's production feed, since users only skip exposed tracks) and **DislikeHit@20** (near-zero over 14d due to rarity; descriptive only). E05 adds **exposure-conditioned skip rate** (`|recs ∩ eval_skips| / (|recs ∩ eval_comp| + |recs ∩ eval_skips|)`).
  - Diversity: **Catalog coverage** (distinct items recommended / total catalog items in train).
- **Models & pre-registered tuning rule (validation only; test evaluated ONCE per chosen setting):**
  - `Random` (floor), `Popularity (all-time listeners)`, `Popularity (28d listeners)`.
  - `Favourites (all-time)` and `Favourites (7d)` (Track B repeat baselines).
  - `ItemKNN` (sparse cosine over `log1p` completed plays, `k=100`, `min_users=5`): sweep recency profile half-life ∈ `{none, 7d, 30d, 90d}` on **validation**; choose the setting maximizing validation **Track A Recall@20**.
  - `ALS` (vectorized CG implicit ALS on `log1p` completed plays, `min_users=5`, 10 iterations): sweep `factors ∈ {32, 64}`, `alpha ∈ {1, 5}`, `reg ∈ {10, 50}` on **validation** (averaged over **3 seeds** per setting); choose the setting maximizing mean validation **Track A Recall@20**, then evaluate 3 seeds on test.
- **Infrastructure sanity gate before E05:** Tuned `ItemKNN` and `ALS` must both significantly beat `Popularity (28d)` on Track A Recall@20 and NDCG@20 (`paired_user_ci` excluding 0).

---

### Results

**Splits & Reachability Ceiling (`window_days = 14`, `gap_sec = 1800`, `min_users = 5`):**
- **Validation (`val_sp`):** 10,000 users, 900,260 items, **160,580** modelled (`>= 5` completed train listeners). Track A (Never-Completed Organic Discovery): **6,229 users**, median 14 targets, **reachability ceiling = 77.4%**. Track A all-source: 7,455 users. Track B full organic: 6,774 users.
- **Test (`test_sp`):** 10,000 users, 934,057 items, **167,912** modelled (`>= 5` completed train listeners). Track A: **6,994 users**, median 13 targets, **reachability ceiling = 78.2%**. Track A all-source: 8,474 users. Track B full organic: 7,649 users.

**1. Validation-Only Tuning (`val_sp`, Track A Never-Completed Organic Discovery):**
- **Val reference — `Popularity (28d)`:** Recall@20 = `0.0284`, NDCG@20 = `0.0259`, Cov = `0.03%`.
- **`ItemKNN` half-life sweep (`k=100, log, min_users=5`):** `none` `0.0223` · `90d` `0.0241` · `30d` `0.0259` · **`7d` `0.0315`** (NDCG `0.0287`, Cov `3.89%`). **Chosen: `7d`.** *(At lower edge of the grid.)*
- **`ALS` grid (10 iters, 4 CG steps, 3 seeds each):** `64f, α=5, reg=50` = **`0.0271 ± 0.0003`** (ties `64f, α=5, reg=10` `0.0271 ± 0.0002`); `64f, α=1` = `0.0261–0.0262`; `32f` = `0.0243–0.0256`. **Chosen: `factors=64, alpha=5.0, reg=50.0`.** *(Both `factors=64` and `alpha=5` sit at the upper edge of the grid; `reg` makes no difference.)*

**2. Test Evaluation — Track A (PRIMARY: Never-Completed Organic Discovery, `n = 6,994` users; reachability ceiling 78.2%):**

| Model | Recall@20 | NDCG@20 | Hit@20 | SkipHit@20 *(desc.)* | DislikeHit@20 *(desc.)* | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.0000 | 0.0000 | 0.0003 | 0.0010 | 0.00000 | 21.38% |
| Popularity (all-time) | 0.0178 | 0.0162 | 0.1160 | 0.1656 | 0.00372 | 0.04% |
| Popularity (28d) | 0.0245 | 0.0227 | 0.1427 | 0.2047 | 0.00429 | 0.03% |
| ItemKNN (all-time) | 0.0207 | 0.0183 | 0.1413 | 0.1926 | 0.00257 | 2.70% |
| **ItemKNN (tuned: 7d)** | **0.0311** | **0.0276** | 0.1869 | 0.2432 | 0.00329 | 4.23% |
| ALS (`64f, α=5, reg=50`; 3-seed avg) | 0.0273 | 0.0241 | **0.1962** | 0.2393 | 0.00419 | 1.98% |

**Paired within-user bootstrap 95% CIs on Track A (`2,000` resamples, `n = 6,994`):**

| Comparison (`A − B`) | Recall@20 | NDCG@20 | SkipHit@20 *(desc.)* |
|---|---|---|---|
| `ItemKNN (7d) − Popularity (28d)` | **+0.0067 [+0.0037, +0.0096]** | **+0.0048 [+0.0021, +0.0074]** | +0.0385 [+0.0270, +0.0495] |
| `ALS (tuned) − Popularity (28d)` | **+0.0029 [+0.0003, +0.0056]** | +0.0014 [−0.0007, +0.0036] | +0.0346 [+0.0233, +0.0455] |
| `ALS (tuned) − ItemKNN (7d)` | **−0.0038 [−0.0062, −0.0013]** | **−0.0034 [−0.0054, −0.0013]** | −0.0039 [−0.0143, +0.0061] |
| `ItemKNN (7d) − ItemKNN (all-time)` | **+0.0104 [+0.0084, +0.0123]** | **+0.0093 [+0.0076, +0.0110]** | +0.0506 [+0.0425, +0.0591] |

**Secondary & Track B Reference Tables (Test):**
- **Track A Secondary — Never-Completed All-Source Discovery (`n = 8,474`):** `Popularity (28d)` Recall `0.0348` / NDCG `0.0353`; `ItemKNN (all-time)` `0.0445` / `0.0443`; **`ItemKNN (7d)` `0.0635` / `0.0643`** (Hit `0.4226`); `ALS` `0.0512` / `0.0506` (Hit `0.3975`). All-source recall is ~2× organic-only recall.
- **Track B — Full Organic Listening incl. Repeats (`n = 7,649`):** `Popularity (28d)` Recall `0.0539` / NDCG `0.0585`; **`Favourites (all-time)` `0.2981` / `0.3054`**; **`Favourites (7d)` `0.2857` / `0.3149`**; `ItemKNN (7d)` `0.1283` / `0.1304`; `ALS` `0.0871` / `0.0894`.

### Pre-Registered Gate Verdict & Implications for E06

| Model | Recall@20 vs. `Pop (28d)` | NDCG@20 vs. `Pop (28d)` | Gate Verdict |
|---|---|---|---|
| `ItemKNN (7d)` | +0.0067 [+0.0037, +0.0096] | +0.0048 [+0.0021, +0.0074] | **PASS** |
| `ALS (64f, α=5, reg=50)` | +0.0029 [+0.0003, +0.0056] | +0.0014 [−0.0007, +0.0036] | **FAIL (NDCG CI includes 0)** |

- **Overall infrastructure gate verdict: FAIL (for ALS).** `ItemKNN (7d)` passes cleanly and beats `ALS` on both Track A (`+0.0038` Recall, `+0.0034` NDCG) and Track B (`0.1283` vs. `0.0871`), matching Yambda's official benchmark ranking.
- **Grid-edge remediation before E06:** Both winning settings hit grid boundaries (`ItemKNN` at `7d`, the shortest half-life tested; `ALS` at `64f, α=5`, the largest values tested). Before attributing any E06 gain to skip semantics, E06 must extend the `ItemKNN` half-life grid (`1d, 3d, 7d`) and either extend the `ALS` grid (`128f`, `α ∈ {5, 10, 20}`, plus recency) on GPU or demote `ALS`/`WRMF-NR` to a secondary comparator behind `ItemKNN`.
- **Statistical power / Minimum Detectable Effect (MDE) warning:** On Yambda-50M (`n = 6,994`), Track A Recall@20 is ~`0.031` and paired 95% CI half-widths are **±0.0020 to ±0.0025** (~6.5–8% relative). Published MF skip-negative gains (3–5% relative ≈ `+0.0010` to `+0.0016` absolute) sit **below** what Yambda-50M can reliably detect. Before running E06, decide and pre-register either: (a) moving E06 to **Yambda-500M** (`flat/500m/multi_event.parquet`, 3.84 GB, 100k users → ~3× narrower CIs, MDE ≈ `±0.0006–0.0008`), or (b) staying on Yambda-50M with an explicitly pre-registered MDE (`~±0.0020`), interpreting any null as "smaller than ~6.5% relative".
- **Recency dominance:** `Popularity (28d)` (`0.0245`) beats all-time `ItemKNN` (`0.0207`), and adding a 7-day half-life gives `ItemKNN` a `+0.0104` (+50% relative) jump—recency carries most of the signal on this discovery task.
- **Descriptive exposure checks:** `SkipHit@20` tracks model accuracy (`Random 0.001` → `Pop28 0.205` → `ItemKNN 7d 0.243`), confirming raw `SkipHit@20` measures exposure overlap rather than safety; `DislikeHit@20` is ~0.3% of users.
- **Compute note:** 27 CPU ALS fits took ~90 min on Kaggle CPU; E06 GPU work will follow a CPU↔GPU equivalence unit test and a 1-seed GPU timing check.

---

## E05 · Provenance Audit (C1), `0%` & `is_organic` Audit, and Burst vs. Isolated Skips (I1) (`05_provenance_and_bursts.ipynb`)

**Pre-registered gate outcomes (full Yambda-50M, 46.5M listens, 1,000 user-clustered bootstrap resamples):**

### 1. C1 — Track A (Never-Completed Organic Discovery) Provenance & D2 Three Pools

| Metric | Val pooled (`n=161,353`, 6,229 u) | Val user mean | Test pooled (`n=175,162`, 6,994 u) | Test user mean |
|---|---|---|---|---|
| `had_rec_track_any` (prior rec play of **same track**) | 4.18% [3.89, 4.46] | 6.55% [6.16, 6.94] | **3.96% [3.72, 4.20]** | **5.92% [5.57, 6.26]** |
| — `had_rec_track_zero` (0% rec play) | 0.68% [0.61, 0.74] | 1.03% [0.91, 1.15] | 0.62% [0.55, 0.69] | 0.90% [0.78, 1.01] |
| — `had_rec_track_skip` (1–49% rec skip) | 3.76% [3.50, 4.03] | 5.97% [5.61, 6.37] | 3.58% [3.38, 3.81] | 5.41% [5.06, 5.75] |
| `had_org_track_any` (prior organic <50% play of same track) | 8.30% [7.83, 8.75] | 11.48% [10.95, 11.98] | 8.18% [7.75, 8.63] | 11.27% [10.81, 11.75] |
| `had_rec_artist_any` / `rec_seeded_track_or_artist` | 37.16% [36.02, 38.37] | 41.22% [40.44, 42.05] | **36.47% [35.51, 37.55]** | **39.37% [38.61, 40.09]** |
| `had_rec_artist_comp` (prior rec completion of same artist) | 30.09% [29.00, 31.22] | 32.57% [31.81, 33.30] | 29.33% [28.40, 30.28] | 30.55% [29.81, 31.26] |
| **D2 Pool 1 — New artist** (no prior artist comp, unheard track) | 51.32% [50.26, 52.43] | 47.77% [46.94, 48.56] | **52.06% [50.97, 53.02]** | **49.55% [48.83, 50.33]** |
| **D2 Pool 2 — Known artist, new track** | 37.44% [36.48, 38.40] | 36.28% [35.53, 37.02] | **36.98% [36.09, 37.83]** | **35.30% [34.54, 35.95]** |
| **D2 Pool 3 — Heard-but-never-completed track** | 11.24% [10.67, 11.80] | 15.95% [15.39, 16.52] | **10.95% [10.48, 11.47]** | **15.15% [14.61, 15.75]** |

- **C1 gating decision:** Same-track rec seeding is below 10% (`3.96%` pooled / `5.92%` user mean on test), **but artist-level rec seeding is `36.47%` pooled / `39.37%` user mean (`>> 10%`)**, and D2 Pool 2 (`37%`) + Pool 3 (`11–15%`) together make up nearly half of Track A targets. Therefore E06 will report Track A Recall@20 stratified by **clean (unseeded artist) vs. rec-seeded artist** AND by the **D2 three pools**, with three-pool offsets as a mandatory Tier 3 baseline.

### 2. `0%`-as-Impression & `is_organic` Flag Audits

- **`0%` plays (`3,461,280` events, 7.45% of listens):** Only **32.47%** are non-organic (`67.53%` are organic) — **fails the pre-registered `>= 80%` non-organic impression rule**. Within-session `dt_next_sec` is predominantly 0–5 s (`52.1%` at 0 s, `70.0% <= 5 s` on organic; `34.9%` at 0 s, `63.0% <= 5 s` on rec), closely matching rapid `1–4%` skips (`59.5% / 56.7% <= 5 s`) rather than track-length auto-advance. On unseen feed plays (`is_organic = 0, prior = 0`), 30d organic return for `0%` (**3.29%**) vs. `1–4%` (**3.03%**) is statistically null (paired **`+0.15pp [−0.06, +0.37]`**, `n=6,206`). **Conclusion:** `0%` plays behave as rapid navigation/skip clicks (mostly organic), not feed-only quasi-impressions; do not treat them as exposure logs in C2.
- **`is_organic` persistence (44.0M within-session pairs, 30-min sessions):** Lag-1 autocorrelation = **0.9523**; $P(\text{org}_t=1 \mid \text{org}_{t-1}=1) = \mathbf{0.9771}$, $P(\text{org}_t=1 \mid \text{org}_{t-1}=0) = \mathbf{0.0248}$. User-level organic share: p10 = 9.2%, median = 54.3%, p90 = 97.4% (7.6% `<5%` organic, 12.7% `>95%` organic). Confirms `is_organic` behaves as a sticky playback-surface/mode indicator.

### 3. I1 — Burst vs. Isolated `1–49%` Skips (Within-User, Within-Cell `familiarity × dwell_bin`)

| Session gap | Burst definition | `is_organic` | Paired users | User-cells | Isolated 30d org return | Burst 30d org return | User `burst − iso` (95% CI) | Precision-weighted `burst − iso` |
|---|---|---|---:|---:|---:|---:|---|---|
| `30min` | `burst_pm3` (±3) | 0 (rec) | 6,360 | 61,205 | 5.05% | 7.01% | **+1.96pp [+1.71, +2.24]** | +1.30pp [+1.16, +1.43] |
| `30min` | `burst_pm3` (±3) | 1 (organic) | 6,916 | 80,752 | 40.28% | 36.35% | **−3.94pp [−4.30, −3.60]** | −4.68pp [−4.92, −4.42] |
| `30min` | `burst_causal` (−3..−1) | 0 (rec) | 6,649 | 69,414 | 5.55% | 7.11% | **+1.57pp [+1.33, +1.79]** | +1.09pp [+0.99, +1.21] |
| `30min` | `burst_causal` (−3..−1) | 1 (organic) | 7,111 | 93,764 | 36.59% | 32.55% | **−4.04pp [−4.32, −3.73]** | −5.27pp [−5.50, −5.02] |
| `1hour` | `burst_pm3` (±3) | 0 (rec) | 6,332 | 60,392 | 4.89% | 6.99% | **+2.10pp [+1.82, +2.38]** | +1.34pp [+1.19, +1.48] |
| `1hour` | `burst_pm3` (±3) | 1 (organic) | 6,894 | 79,444 | 40.29% | 36.61% | **−3.68pp [−4.07, −3.24]** | −4.43pp [−4.67, −4.18] |
| `1hour` | `burst_causal` (−3..−1) | 0 (rec) | 6,648 | 69,311 | 5.48% | 7.10% | **+1.62pp [+1.38, +1.86]** | +1.12pp [+1.01, +1.23] |
| `1hour` | `burst_causal` (−3..−1) | 1 (organic) | 7,111 | 93,560 | 36.62% | 32.71% | **−3.90pp [−4.20, −3.63]** | −5.08pp [−5.31, −4.86] |

*(Within-familiarity breakdown for 30-min `burst_pm3` shows the exact same opposite-sign split in every bin: `is_organic=0` is `+1.85, +1.58, +1.80, +1.18pp` across `0, 1–2, 3–9, 10+`; `is_organic=1` is `−5.21, −4.64, −4.22, −4.14pp`.)*

- **Pre-registered I1 Verdict: NO-GO** (the pre-registered criterion required `(burst − isolated) > 0` in **both** source strata; `is_organic = 1` went strongly in the **opposite** direction). By rule, **shelve the session HMM (`I2`)** and keep burst persistence out of E06's headline arms.
- **Exploratory note & caveats:** The opposite-sign interaction by source (`+1.96pp` on recommender feeds vs. `−3.94pp` on organic, replicating under causal `−3..−1` and 1-hour gaps) is kept strictly exploratory. Two caveats apply: (a) with lag-1 autocorrelation `0.952`, `is_organic` barely changes within a session, so this contrast is really *feed session vs. organic session*; (b) the comparison controls only familiarity and dwell time—not track popularity or prior artist familiarity—and `is_organic = 1` includes charts/editorial playlists where a skip burst may reflect browsing a chart.

---

## E06 · Behavioral Skip-Aware Modeling on Yambda-50M — **PRE-REGISTERED (FINALIZED PRIOR TO E04/E06 RESULTS)**

> **ID note:** This experiment was first pre-registered as "E05" (commit `3b4e571`). It was renamed E06 when the cheap C1/I1 gate checks were run first as E05, and its pre-registration was expanded after the E05 gate results and the literature review, before any E04 or E06 results existed.

**Research question (testing E02–E03 survivors against full 3-tier comparators):** Does incorporating disentangled skip signals—using exhaustive, non-overlapping interaction buckets (`0%` zero-dwell; `1–49%` split into **`<5s`**, **`5–15s`**, **`>=15s`**; and `>=50%` completions) weighted by **familiarity** and **source (`is_organic`)**—improve **Track A (Never-Completed Organic Discovery) Recall@20 & NDCG@20** over:

- **Tier 1 (completion-only `>=50%`):** E04 tuned `ItemKNN` (mandatory primary bar; strongest official Yambda-50M baseline), E04 tuned `ALS`, and GPU completion-only `SASRec` (separate input/output embeddings per Li et al. 2023).
- **Tier 2 (uniform skip negatives):** `WRMF-NR` (confident-zero `p=0, c=1+α_skip·n_skip`, non-negative confidence), `Skip-penalised ItemKNN` (`−β · sim_to_skips`), filter-only, and GPU `SASRec` with uniform `<50%` not-to-recommend / hard-negative loss (Wang et al. 2023).
- **Tier 3 (familiarity/recency comparators):** **ACT-R base-level activation** ($d = 0.5$ fixed a priori, S2(b)) and **three-pool candidate offsets** (`Pool 1: new artist`, `Pool 2: known artist new track`, `Pool 3: heard-but-never-completed`, D2 / Chen 2026) applied to the best Tier 1 backbone.
- **Disentangled Skip-Aware Arm (E06):** Weights skip negative strength across the exhaustive dwell buckets (`0%`, `<5s`, `5–15s`, `>=15s`) × familiarity × `is_organic` (with a validation-only ablation checking whether keeping `0%` distinct from `<5s` adds anything—expected to add little or nothing given E05's null `0%` vs `1–4%` return difference of `+0.15pp`).

### Pre-registered Selection, Multiplicity & Pool-Tradeoff Rules
1. **Single test evaluation (no multiple-comparison fishing):** Hyperparameters and skip-weighting variants are swept strictly on `val_sp` (3-seed averages for stochastic/GPU models). For each model family (`ItemKNN`, `ALS/WRMF`, `SASRec`), **exactly one** validation-best arm per tier (Tier 1, Tier 2, Tier 3, Disentangled) is carried forward and evaluated **once** on `test_sp`.
2. **Pool-level expectations & Pool 3 trade-off rule (explicitly declared):**
   - *Expected directions:* **Pool 1 (new artist, ~52%) & Pool 2 (known artist, new track, ~37%):** skip-aware arms should **gain** by suppressing neighbourhoods of genuinely rejected tracks (`>=15s` unseen rec skips). **Pool 3 (heard-but-never-completed, ~11–15%):** uniform skip negatives (Tier 2) are expected to **lose** on Pool 3 by penalising all previously skipped tracks indiscriminately; disentangled arms should **lose less on Pool 3 than Tier 2** while retaining Pool 1–2 gains.
   - *GO rule:* Overall Track A Recall@20 is the primary GO metric—an overall significant win over Tier 1, Tier 2, AND Tier 3 (`ItemKNN + three-pool offsets`) with `paired_user_ci` 95% CI excluding 0 counts as **GO** even if Pool 3 dips slightly vs. Tier 1—**provided** Recall@20 is reported separately with paired CIs for **(a) clean (unseeded artist) vs. rec-seeded artist** (per E05 C1) and **(b) Pool 1, Pool 2, and Pool 3** so any Pool 3 trade-off is fully visible.
3. **Exposure diagnostics (descriptive only, per Gruson 2019):** Report **exposure-conditioned skip rate** alongside **exposure-overlap rate**, stratified by `is_organic`.

---

## E04b & E06a · Pre-Registration Amendment: Move to Yambda-500M, Confirmatory 50M-User Exclusion, Extended Grids, and E06a/E06b Split — **COMMITTED PRIOR TO ANY 500M RUN**

> **Motivation (from E04 post-run power & grid audit):** E04 on Yambda-50M (`n = 6,994` test users) showed two structural limitations: (1) paired bootstrap 95% CI half-widths on Track A Recall@20 are `±0.0020–0.0025`, which exceeds the 3–5% relative skip gains (`+0.0010–0.0016` absolute) expected from the literature, making a 50M E06 underpowered; (2) both winning baseline settings sat on their grid edges (`ItemKNN` 7d half-life; `ALS` 64f / `α = 5`), and `ALS` failed the NDCG gate. This amendment fixes power, confirmatory separation, and baseline tuning **before any Yambda-500M data is inspected or run**.

### 1. Dataset, Confirmatory Split & Minimum Detectable Effect (MDE)
- **Dataset:** **Yambda-500M** (`flat/500m/multi_event.parquet`, ~480M events, ~100k users, ~3M items), using the exact same streaming temporal split (`standard_splits_lazy`, 14-day `val_sp` and `test_sp`, 30-min session buffer).
- **Confirmatory 50M-user exclusion (PRIMARY evaluation cohort):** E02–E05 used Yambda-50M users to explore and form hypotheses. If Yambda-50M users overlap Yambda-500M, **primary evaluation** for E04b and E06a excludes every original `uid` present in `flat/50m/multi_event.parquet` (`benchmark.filter_eval_users`), yielding a clean confirmatory test on ~90k unseen users whose data never informed hypothesis design. Models train on all 500M training events strictly `< train_end` so we also report **all 500M eval users** as a secondary check from the exact same fitted models.
- **Primary estimand & expected MDE:** In accordance with `CLAUDE.md`, the **equal-weight per-user paired bootstrap difference (`paired_user_ci`, 2,000 resamples)** is the **primary** estimand for all gates, model comparisons, and GO/NO-GO verdicts (pooled summaries are reported only alongside as descriptive context). ~10× the user count narrows paired 95% CIs by ~$\sqrt{10} \approx 3.2\times$ (from `±0.0020–0.0025` to `±0.0006–0.0008`), bringing expected 3–5% relative gains (`+0.0010–0.0016`) within detectable range. Any null result (CI spanning 0 with half-width `h`) will be reported explicitly as *"any true effect is smaller than approximately `±h`"* rather than *"no effect"*.

### 2. Step 0 — 500M Feasibility & GPU Timing Gate (`notebooks/06_500m_feasibility_and_gpu_timing.ipynb`, GPU)
Before running full sweeps, execute a small diagnostic/timing notebook on Kaggle GPU (no model selection or test evaluation):
1. Measure 50M↔500M `uid` overlap (`|U_50M ∩ U_500M| / |U_50M|`), confirmatory Track A user counts (`val_sp` and `test_sp`), and reachability ceilings at `min_users ∈ {5, 10, 20}`.
2. Time **one sparse block** (`block = 512`) of `ItemKNN` similarity construction (`Wt[0:512] @ W_norm`) and record peak RAM (`rss`) at each `min_users` threshold to verify memory headroom (<30 GB Kaggle RAM) and pick a fixed `(min_users, block)` for E04b/E06a.
3. Log PyTorch/CUDA/GPU environment (`gpu_models.gpu_env_info()`), verify CPU↔GPU `TorchALS` equivalence on GPU (`atol = 1e-4`), and time 1 seed of `TorchALS` (`64f` and `128f`, `iterations = 10, cg_steps = 4`) plus `recommend_gpu` on 500M `val_sp` so GPU quota (~30h/week) is budgeted accurately.

### 3. E04b — Fresh Yambda-500M Baseline Sweeps & Infrastructure Gate Re-Check (`val_sp` Only; `test_sp` Untouched)
E04's 50M settings and 28-day popularity bar do **not** carry over, and E04b's metrics are **not directly comparable** to E04 because the 500M reachability ceiling rises from 78% to 88% at `min_users = 5`. Treat E04b strictly as a fresh Yambda-500M validation benchmark (`val_sp` confirmatory non-50M users primary, `n = 56,040`; all-users secondary, `n = 62,269`; **`test_sp` is neither constructed nor scored in E04b**):
- **`Popularity (28d)`:** distinct training listeners in `[train_end - 28d, train_end)` on 500M.
- **`ItemKNN` (extended half-life grid):** `k = 100`, `weighting = log`, `min_users = 5` (fixed by Step 0), profile half-life **`hl ∈ {1d, 3d, 7d, 30d, none}`** (resolving E04's 7d grid edge).
- **`TorchALS` (GPU, extended grid + explicit recency definition, 3 seeds `{0, 1, 2}` per config):**
  - *Verified equivalence:* `TorchALS` matches CPU `models.ALS` identically (`tests/test_gpu_models.py`, `atol = 1e-4` with identical NumPy init), re-verified live on Kaggle CUDA at the top of Notebook 07, and enforces `torch.use_deterministic_algorithms(True, warn_only=True)` + multi-seed spread reporting.
  - *Recency definition for ALS (fixed a priori):* replace the static training count matrix `X_pos` with the exponentially time-decayed play matrix `X_pos^(hl)` (`benchmark.decayed_profile_lazy`, entry `(u, i)` = $\sum_e 2^{-\text{age\_days}(e)/\text{hl}}$), passed through the exact same Hu–Koren–Volinsky confidence transform $c_{ui} = 1 + \alpha \log(1 + X_{\text{pos}, ui}^{(\text{hl})})$, $p_{ui} = \mathbb{1}[X_{\text{pos}, ui}^{(\text{hl})} > 0]$.
  - *Two-stage sweep (strictly fixed; no post-hoc grid expansion):*
    - **Stage 1 (all-time `hl = none`, `reg = 50`, `iterations = 10`, `cg_steps = 4`):** `factors ∈ {64, 128}` × `alpha ∈ {5, 10, 20}` (6 configs × 3 seeds = 18 fits). Select best `(factors*, alpha*)` by 3-seed mean confirmatory Track A Recall@20 on `val_sp`.
    - **Stage 2 (recency sweep at `(factors*, alpha*)`):** `hl ∈ {1d, 3d, 7d, 30d}` (4 configs × 3 seeds = 12 fits; `none` already in Stage 1). Select best `hl*` by 3-seed mean confirmatory Track A Recall@20 on `val_sp`.
- **Infrastructure Gate (re-checked on 500M `val_sp` confirmatory users):** Both tuned `ItemKNN` and tuned `TorchALS` must significantly beat 500M `Popularity (28d)` on Track A Recall@20 AND NDCG@20 (`paired_user_ci` 95% CI excluding 0). If `TorchALS` still fails on NDCG after Stage 2 recency, record the FAIL verdict plainly and invoke the pre-registered fallback (`ItemKNN` as mandatory primary Tier 1 bar; `WRMF-NR` explicitly labelled a weaker secondary Tier 2 arm) rather than expanding the grid after the fact.
- **Pre-registered correlated-pair MDE measurements (logged prior to E06a):** Because E06a compares skip-aware arms against their own base models (whose per-user scores correlate far more strongly than ALS vs. Popularity), E04b pre-registers two empirical correlated-pair paired 95% CI half-width measurements on `val_sp` confirmatory users:
  1. **Noise-floor correlated pair:** `TorchALS(best config, seed 0) − TorchALS(best config, seed 1)` (and `seed 0 vs seed 2`).
  2. **Small real-difference correlated pair:** `ItemKNN(hl=3d) − ItemKNN(hl=7d)` (plus `ItemKNN(hl=7d) − ItemKNN(hl=30d)`).

### 4. E06a / E06b Scope Split
- **E06a (this pre-registration — non-sequential families on Yambda-500M):**
  - **Tier 1 (completion-only):** E04b-tuned `ItemKNN` (primary) and E04b-tuned `TorchALS` (3 seeds).
  - **Tier 3 (familiarity/recency & candidate-pool comparators on E04b-tuned `ItemKNN`):**
    - **ACT-R base-level activation** ($B_{ui} = \ln \sum_k \text{age\_sec}_k^{-d}$ with $d = 0.5$ fixed a priori, shifted to non-negative profile weights) replacing exponential decay in `ItemKNN` scoring.
    - **D2 Three-Pool Offsets** (Chen 2026): additive candidate score offsets `(delta_2, delta_3)` for `Pool 2 (known artist, new track)` and `Pool 3 (heard-but-never-completed)` relative to `Pool 1 (new artist)`, tuned on `val_sp` via coarse grid `delta_2, delta_3 ∈ {-0.5, -0.2, 0.0, +0.2, +0.5}` (scaled by per-user score SD) on top of E04b-tuned `ItemKNN`.
  - **Tier 2 (uniform skip negatives, `1–49%`) — cleanly isolated on the same backbones:**
    - `Filter-only ItemKNN`: E04b-tuned `ItemKNN` masking all training-skipped tracks (`1–49%`) at scoring time.
    - `Uniform Skip-ItemKNN (+ D2 offsets)`: `score = W_pos @ S - beta * (W_skip_uni @ S)` **plus the exact same D2 three-pool offsets** (re-tuned on `val_sp` jointly or sequentially with `beta ∈ {0.1, 0.25, 0.5, 1.0}`), so comparing against Tier 3 `ItemKNN + D2 offsets` isolates the uniform skip term cleanly (plain `Uniform Skip-ItemKNN` without offsets is also logged descriptively on `val_sp`).
    - `Uniform WRMF-NR` (Wen et al. 2019, `p = 0, c = 1 + alpha_neg * log1p(n_skip_uni)`, strictly `w_neg >= 0`): sweeping `alpha_neg ∈ {0.5, 1.0, 2.0, 5.0}` at E04b-best `(factors*, alpha*, hl*)`, 3 seeds each.
  - **Disentangled Skip-Aware Arms (E06a) — cleanly isolated on the same backbones:**
    - Exhaustive, non-overlapping skip buckets: `0%` zero-dwell; `1–49%` split into `<5s`, `5–15s`, `>=15s`; stratified by `is_organic ∈ {0, 1}` and prior completion count (`0` vs `1+`) of that track at the time of the skip.
    - Weighting scheme motivated directly by E02–E03 survivors (strongest negative weight `w = 1.0` on unseen `>=15s` rec skips; intermediate `w_mid ∈ {0.25, 0.5}` on unseen `5–15s` rec skips and unseen organic skips; low `w_low ∈ {0.0, 0.1}` on `<5s` skips and familiar `1+` skips; plus a validation-only ablation comparing `w_zero = 0.0` vs `w_zero = w_low` for `0%` plays—expected null per E05).
    - Evaluated in BOTH families with the skip term strictly isolated:
      1. `Disentangled Skip-ItemKNN (+ D2 offsets)`: `W_pos @ S - beta * (W_skip_dis @ S)` **with the exact same D2 three-pool offsets framework**, so the contrasts `(ItemKNN + offsets + disentangled skip) − (ItemKNN + offsets + uniform skip)` and `(ItemKNN + offsets + disentangled skip) − (ItemKNN + offsets)` isolate **only** the skip handling. (Plain `Disentangled Skip-ItemKNN` without offsets is also logged descriptively on `val_sp`.)
      2. `Disentangled WRMF-NR`: `TorchALS` with `X_neg` weighted by the exact same disentangled skip scheme (strictly non-negative confidence `c = 1 + w_neg`, 3 seeds), directly isolating skip semantics against `Uniform WRMF-NR` and completion-only `TorchALS`.
  - **Single-winner selection, multiplicity control & GO rule (strictly pinned before running):**
    - **Primary confirmatory GO claim (1 test, zero multiplicity):** On 500M `val_sp` (confirmatory unseen users), select **one single overall skip-aware winner across both families** (`Disentangled Skip-ItemKNN (+ D2 offsets)` vs `Disentangled WRMF-NR`) by validation per-user Track A Recall@20. Only that **single** validation-selected primary arm is tested for the E06a **GO / NO-GO** verdict on 500M `test_sp`.
    - **GO bar (primary per-user paired 95% CI excluding 0 on `test_sp` confirmatory users):** The single selected primary skip-aware arm must significantly beat **all** of:
      1. **Tier 1:** best completion-only baseline (`E04b ItemKNN` and `E04b TorchALS`);
      2. **Tier 2 (isolated uniform skip):** best uniform-skip baseline (including `ItemKNN + D2 offsets + uniform skip` and `Uniform WRMF-NR`); AND
      3. **Tier 3 (all familiarity/recency & pool comparators):** **both** `ACT-R ItemKNN` **and** `ItemKNN + D2 offsets`.
    - **Secondary within-family claim (Holm-corrected):** The non-winning skip-aware family's validation-best arm is evaluated on `test_sp` strictly as a **secondary within-family claim** against its own family's Tier 1 & Tier 2 comparators, using Holm-Bonferroni correction across the two families ($\alpha/2 = 0.025$ for the smaller p-value, $\alpha = 0.05$ for the larger; equivalently 97.5% CI for the tighter bound), and does **not** grant a second chance at overall GO.
    - **Required stratifications & diagnostics:** Report equal-weight per-user paired CIs overall, by **C1 clean vs. rec-seeded artist**, by **Pool 1 / Pool 2 / Pool 3**, and with **all-users secondary** plus **exposure-conditioned skip & overlap diagnostics** by `is_organic`.
- **E06b (GPU From-Scratch SASRec on Yambda-500M):** Deferred to a separate pre-registration (with its own architecture, sequence length, sweep grid, seeds, and selection rule) after E06a concludes.

### Step 0 Feasibility & GPU Timing Results (`notebooks/06_500m_feasibility_and_gpu_timing.ipynb`, Kaggle 2× Tesla T4, 15.0 min)
- **Environment & live equivalence:** PyTorch `2.11.0+cu130`, CUDA `13.0`, `2× Tesla T4` (16 GB VRAM each), cache at `/tmp/yambda_cache` (output dir `72 KB`, zero leak). Live CPU `models.ALS` vs CUDA `TorchALS` synthetic equivalence: `max|dU| = 4.77e-07`, `max|dV| = 7.45e-07`, `max|dScore| = 2.38e-07` (**PASSED**).
- **Yambda-500M scale & 50M overlap:** `480,255,564` events, `100,000` users, `3,004,578` items, `0..26,000,000 s` (`300.9 days`, `diff_gcd = 5`). **100.00% of Yambda-50M users (`10,000 / 10,000`) are a strict subset of Yambda-500M (`10.00%`)**, validating the mandatory 50M-user exclusion.
- **Streaming split (`standard_splits_lazy`, `94.6s`, peak RSS `5.33 GB`) & reachability:**
  - `val_sp`: `train_comp.nnz = 80,646,862`; Track A users = `62,269` all / **`56,040` confirmatory (non-50M)** (exact `6,229` excluded).
  - `test_sp`: `train_comp.nnz = 86,006,021`; Track A users = `69,442` all / **`62,448` confirmatory (non-50M)** (exact `6,994` excluded).
  - Reachability & ItemKNN unbiased 512-item sparse-block feasibility on `val_sp` (`k = 100`):

| `min_users` | `val` modelled items | `val` / `test` Track A reachability | 512-row block (+topk) | Mean row `nnz` | Est. full CPU fit | Est. `S` RAM | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `>= 5` | `550,457` (18.9%) | **87.41% / 87.98%** | `3.72s` | `48,206` | `66.6 min` | `0.44 GB` | `5.60 GB` |
| `>= 10` | `373,609` (12.9%) | 84.94% / 85.61% | `4.13s` | `62,393` | `50.2 min` | `0.30 GB` | `5.64 GB` |
| `>= 20` | `253,844` (8.7%) | 81.78% / 82.48% | `4.91s` | `70,997` | `40.5 min` | `0.20 GB` | `5.65 GB` |
| `>= 50` | `150,097` (5.2%) | 76.36% / 77.11% | `4.68s` | `73,739` | `22.9 min` | `0.12 GB` | `5.61 GB` |

- **Fixed `min_users` decision for E04b & E06a:** Lock **`min_users = 5`** (matches E04, highest reachability at `87.98%`, tiny `5.60 GB` RSS / `0.44 GB` `S`, and `ItemKNN` only fits once per split; SciPy's sparse matmul holds the Python GIL, so use explicit `spawn` + read-only memmap multiprocessing `n_jobs = 2` (~35 min, ~6–8 GB RAM, zero CUDA fork-deadlock risk, verified bit-identical to `n_jobs = 1`) or single-process (~67 min)).
- **GPU `TorchALS` & profile timing on 500M `val_sp` (`min_users = 5`, `m = 550,457`, `n = 56,040` confirmatory):**
  - `decayed_profile_lazy(hl=7d)`: **`28.5s`** (RSS `5.59 GB`).
  - `Popularity(28d)` (`recommend_fast`): **`13.3s`**; `val_sp` Recall@20 = `0.02605 ± 0.00078`, NDCG@20 = `0.02503`.
  - `TorchALS(f=64, α=10, reg=50, seed=0)`: fit `229.1s` (`3.8 min`), `recommend_gpu` `12.7s`, peak VRAM `4.45 GB`, RSS `3.90 GB`; val Recall@20 = `0.02649` (vs Pop28 `+0.00044 [−0.00046, +0.00128]`, half-width `±0.00087`), NDCG@20 = `0.02367` (`−0.00136`).
  - `TorchALS(f=128, α=10, reg=50, seed=0)`: fit `329.1s` (`5.5 min`), `recommend_gpu` `12.4s`, peak VRAM `8.54 GB`, RSS `4.10 GB`; val Recall@20 = `0.02811` (vs Pop28 `+0.00206 [+0.00115, +0.00300]`, half-width `±0.00092`), NDCG@20 = `0.02499` (`−0.00003 [−0.00085, +0.00078]`).
  - **Empirical power note:** Measured paired 95% CI half-width is **about `±0.0009` against `Popularity (28d)`** (`±0.00087–0.00092` on `val_sp`, ~3.3% relative to 0.026–0.028 Recall; `test_sp`'s 62,448 users narrows this only ~5% to ~`±0.00083`), so ~5% relative gains (`+0.0014`) are detectable against popularity while ~3% gains (`+0.0008`) would likely read null. **Correlated pairs (skip arm vs. its own base model) remain to be measured** and are pre-registered for empirical measurement in E04b (`TorchALS` seed 0 vs. seed 1 noise floor and `ItemKNN` 3d vs. 7d). *(Note: keeping `TorchALS` sparse edge indices GPU-resident with `chunk_nnz = 1_000_000` trims peak VRAM at `128f` from `8.54 GB` to `~4.0 GB` and eliminates host→GPU PCIe copies per CG step, re-verified live on Kaggle CUDA at the top of Notebook 07.)*

### E04b Results (`notebooks/07_e04b_500m_baselines.ipynb`, Kaggle Tesla T4, 3h 37m 55s, `val_sp` ONLY; `test_sp` Untouched)

- **Fresh Yambda-500M benchmark context:** `val_sp` (`n_users = 100,000`, `n_items = 2,906,520`, `min_users = 5` → `550,457` modelled items, **87.41% Track A reachability** vs. 50M's 78% — metrics are not directly comparable to E04). Primary cohort: **`n = 56,040`** confirmatory non-50M Track A users; secondary: **`n = 62,269`** all Track A users. Output dir `88 KB` (zero cache leak).
- **Live runtime safeguards (Cell 1):**
  - Live CPU `models.ALS` vs. CUDA `TorchALS` equivalence (`chunk_nnz = 100`, `< 1e-4` gate): `max|dU| = 5.66e-07`, `max|dV| = 5.66e-07`, `max|dScore| = 2.38e-07` (**PASSED**).
  - Live `ItemKNN` subprocess+memmap bit-identity (`n_jobs = 2` vs. `1`): **PASSED**. Full `val_sp` `ItemKNN` fit (`m = 550,457`, `S.nnz = 55,045,625`, `n_jobs = 2`) finished in **33.0 min** at **3.54 GB RSS**.
  - `TorchALS` peak VRAM with GPU-resident edge tensors (`chunk_nnz = 1M`): **`3.77 GB`** (`64f`) / **`5.55 GB`** (`128f`, down from `8.54 GB`); fit time `236s/seed` (`64f`) and `337s/seed` (`128f`, compute/atomic-bound under deterministic CUDA mode).

#### Validation Sweep Results (`val_sp`, Confirmatory `n = 56,040` Primary; All `n = 62,269` Secondary)

| Model / Configuration | Conf Recall@20 | Conf NDCG@20 | All Recall@20 | All NDCG@20 | Notes / Seed SD |
|---|---:|---:|---:|---:|---|
| `Popularity (all-time)` | `0.01711` | `0.01630` | `0.01713` | `0.01632` | — |
| `Popularity (28d)` | `0.02605` | `0.02503` | `0.02623` | `0.02510` | Infrastructure gate reference |
| `ItemKNN (hl = none)` | `0.02289` | `0.02018` | `0.02295` | `0.02034` | cov `10.59%` of modelled |
| `ItemKNN (hl = 30d)` | `0.02849` | `0.02525` | `0.02846` | `0.02529` | cov `13.06%` |
| `ItemKNN (hl = 7d)` | `0.03571` | `0.03200` | `0.03560` | `0.03198` | cov `17.43%` |
| `ItemKNN (hl = 3d)` | `0.03740` | `0.03418` | `0.03750` | `0.03429` | cov `20.19%` |
| **`ItemKNN (hl = 1d)` [SELECTED]** | **`0.03757`** | **`0.03510`** | **`0.03771`** | **`0.03526`** | cov `23.49%`; flattens vs `3d` (`+0.00017` Recall) |
| `TorchALS S1 (f=64, α=5, hl=none)` | `0.02643` | `0.02377` | `0.02649` | — | seed SD `±0.00015` / `±0.00009` |
| `TorchALS S1 (f=64, α=10, hl=none)` | `0.02640` | `0.02361` | `0.02650` | — | seed SD `±0.00021` / `±0.00013` |
| `TorchALS S1 (f=64, α=20, hl=none)` | `0.02596` | `0.02316` | `0.02609` | — | seed SD `±0.00020` / `±0.00013` |
| `TorchALS S1 (f=128, α=5, hl=none)` | `0.02845` | `0.02521` | `0.02848` | `0.02528` | S1 winner; seed SD `±0.00017` / `±0.00009` |
| `TorchALS S1 (f=128, α=10, hl=none)` | `0.02805` | `0.02493` | `0.02811` | — | seed SD `±0.00005` / `±0.00006` |
| `TorchALS S1 (f=128, α=20, hl=none)` | `0.02720` | `0.02411` | `0.02729` | — | seed SD `±0.00009` / `±0.00011` |
| `TorchALS S2 (f=128, α=5, hl=30d)` | `0.03504` | `0.03076` | `0.03507` | — | seed SD `±0.00009` / `±0.00006` |
| **`TorchALS S2 (f=128, α=5, hl=7d)` [SELECTED]** | **`0.03687`** | **`0.03267`** | **`0.03691`** | **`0.03272`** | **Interior optimum**; seed SD `±0.00008` / `±0.00004` |
| `TorchALS S2 (f=128, α=5, hl=3d)` | `0.03464` | `0.03084` | `0.03462` | — | seed SD `±0.00006` / `±0.00008` |
| `TorchALS S2 (f=128, α=5, hl=1d)` | `0.03124` | `0.02777` | `0.03114` | — | seed SD `±0.00010` / `±0.00010` |

#### Pre-Registered Infrastructure Gate Verdicts (`val_sp` Confirmatory `n = 56,040`, vs. `Popularity 28d`)

| Model | Recall@20 vs. `Pop (28d)` (95% CI) | NDCG@20 vs. `Pop (28d)` (95% CI) | Verdict |
|---|---|---|---|
| **`ItemKNN (hl = 1d)`** | **`+0.01152 [+0.01036, +0.01270]`** (`±0.00117`) | **`+0.01007 [+0.00903, +0.01113]`** (`±0.00105`) | **PASS** |
| **`TorchALS (f=128, α=5, hl=7d)`** | **`+0.01082 [+0.00984, +0.01174]`** (`±0.00095`) | **`+0.00765 [+0.00680, +0.00845]`** (`±0.00082`) | **PASS** |

- **Key finding — recency makes the `TorchALS` backbone competitive on Recall@20:** Time-decayed confidence (`hl = 7d`, interior optimum) boosted `TorchALS (f=128, α=5)` by **`+0.00842 [+0.00788, +0.00895]` Recall (+29.6% relative)** and **`+0.00746 [+0.00709, +0.00787]` NDCG (+29.6% relative)** over all-time `hl = none`. Both `ItemKNN` and `TorchALS` pass the infrastructure gate on Recall@20 AND NDCG@20. Compared to `ItemKNN (1d)`, `TorchALS (f=128, α=5, hl=7d)` is **not significantly different on Recall@20** (`−0.00069 [−0.00175, +0.00035]`, an interval that still allows `ItemKNN` to be up to `+0.00175` / ~4.7% higher) and trails **significantly on NDCG@20** (`−0.00243 [−0.00335, −0.00157]`). This shows the time-decayed `TorchALS` backbone is competitive; whether adding skip negatives via `WRMF-NR` helps is what E06a tests.
- **Honest grid-edge notes:**
  - **`TorchALS`:** `hl = 7d` is cleanly interior, while `factors = 128` sits at the upper edge of `{64, 128}` and `alpha = 5` sits at the lower edge of `{5, 10, 20}`. Importantly, `alpha = 5` was selected in Stage 1 **before** time decay was switched on; because decayed play counts are much smaller (`log1p` of mostly sub-1 values), the effective confidence scale shrinks under `hl = 7d`, so the optimal `alpha` with `hl = 7d` could differ (likely higher). Keeping the pre-registered grid means the ALS family may be slightly under-tuned—which matters when interpreting secondary within-family `WRMF-NR` results, not for the primary GO bar.
  - **`ItemKNN`:** `hl = 1d` sits at the short edge of `{none, 30d, 7d, 3d, 1d}`, but going from `3d` (`0.03740`) to `1d` (`0.03757`) adds only `+0.00017` Recall—well inside the `3d − 7d` half-width (`±0.00046`)—indicating Recall@20 has plateaued between `1d` and `3d`, while NDCG@20 is still improving (`0.03418 → 0.03510`). We carry both pre-registered winners (`ItemKNN hl=1d` and `TorchALS f=128, α=5, hl=7d`) cleanly into E06a without post-hoc grid expansion.

#### Pre-Registered Empirical Half-Widths & 80%-Power MDEs for E06a (`val_sp` Confirmatory `n = 56,040`)

*(95% CI half-width = `1.96 · SE`; approximate MDE at 80% power, $\alpha = 0.05$ two-sided = `(1.96 + 0.84) · SE ≈ 1.43 × half-width`. ALS rows note explicitly whether per-user metrics are 3-seed averages or single-seed runs.)*

| Pair Type | Comparison | Recall@20 Delta (95% CI) | Recall 95% Half-Width | Est. Recall MDE @ 80% Power (% of `0.037`) | NDCG@20 Delta (95% CI) | NDCG 95% Half-Width |
|---|---|---|---:|---:|---|---:|
| Uncorrelated | `ItemKNN(1d) − Pop(28d)` | `+0.01152 [+0.01036, +0.01270]` | `±0.00117` | `≈0.00167` (`4.5%`) | `+0.01007 [+0.00903, +0.01113]` | `±0.00105` |
| Uncorrelated | `TorchALS(7d, 3-seed avg) − Pop(28d)` | `+0.01082 [+0.00984, +0.01174]` | `±0.00095` | `≈0.00136` (`3.7%`) | `+0.00765 [+0.00680, +0.00845]` | `±0.00082` |
| Cross-family | `TorchALS(7d, 3-seed avg) − ItemKNN(1d)` | `−0.00069 [−0.00175, +0.00035]` | `±0.00105` | `≈0.00150` (`4.1%`) | `−0.00243 [−0.00335, −0.00157]` | `±0.00089` |
| **Correlated (small diff)** | **`ItemKNN(3d) − ItemKNN(7d)`** | `+0.00169 [+0.00124, +0.00215]` | **`±0.00046`** | **`≈0.00066` (`1.8%`)** | `+0.00217 [+0.00183, +0.00252]` | **`±0.00035`** |
| Correlated (med diff) | `ItemKNN(7d) − ItemKNN(30d)` | `+0.00722 [+0.00665, +0.00782]` | `±0.00058` | `≈0.00083` (`2.2%`) | `+0.00676 [+0.00630, +0.00723]` | `±0.00046` |
| Correlated (recency) | `TorchALS(7d, 3-seed avg) − TorchALS(none, 3-seed avg)` | `+0.00842 [+0.00788, +0.00895]` | `±0.00054` | `≈0.00077` (`2.1%`) | `+0.00746 [+0.00709, +0.00787]` | `±0.00039` |
| **Noise floor (single seed)** | **`TorchALS(7d) seed 0 − seed 1`** | `+0.00009 [−0.00018, +0.00038]` | **`±0.00028`** | *(3-seed noise `≈ ±0.00016`)* | `+0.00007 [−0.00009, +0.00023]` | **`±0.00016`** |
| **Noise floor (single seed)** | **`TorchALS(7d) seed 0 − seed 2`** | `−0.00008 [−0.00038, +0.00021]` | **`±0.00030`** | *(3-seed noise `≈ ±0.00017`)* | `+0.00001 [−0.00015, +0.00017]` | **`±0.00016`** |

- **Empirical power & caveats prior to E06a:**
  - For correlated within-backbone pairs on `val_sp` (`n = 56,040`), the 95% CI half-width is `±0.00046–0.00058`, corresponding to an **80%-power MDE of roughly `0.00066–0.00083` (`1.8–2.2%` relative to `0.037`)** (and ~5% tighter on `test_sp`'s `62,448` users; seed-averaged ALS comparisons add only `±0.00028 / √3 ≈ ±0.00016` seed noise).
  - As a loose **order-of-magnitude reference** (not a Track A Recall@20 benchmark), [docs/literature_review.md](docs/literature_review.md) records WRMF-NR HR@1 gains of `+2.0–3.9%` relative on MSSD sessions (`0.203 → 0.207–0.211`, Seshadri 2024 / Shashaani 2025) and implicit-ALS confidence-weighting gains of `~3–5%` relative on Deezer Recall@10 (Sguerra et al. 2025)—roughly **1.0–2.8×** our correlated-pair 80%-power MDE.
  - **Two explicit power caveats:** (1) *Conjunction bar:* E06a's GO rule requires beating **every** Tier 1–3 comparator simultaneously, so overall power is at most the power of the hardest single comparison (likely disentangled skip + offsets vs. `ItemKNN + D2 offsets` or uniform skip + offsets, where the true gap may be small). (2) *Surrogate pairs:* half-life shifts stand in for skip arms; actual correlation between a skip arm and its base model is unmeasured until Notebook 08, and a strong negative term could move rankings more than a half-life change.

---

## E06a · Pre-Registration Operational Amendment (Pinned Prior to Any E06a Code or Run)

> **Purpose:** Closes all operational degrees of freedom left open by E06a's high-level pre-registration (`a663839`, `3a5d076`, `4972f38`) before writing `skip_models.py` or launching validation Notebook 08.

1. **Locked Tier 1 backbones from E04b (`min_users = 5`):**
   - `ItemKNN`: `k = 100`, `weighting = log`, `hl = 1d`, deterministic column-index tie-breaking.
   - `TorchALS`: `factors = 128`, `alpha = 5.0`, `reg = 50.0`, `iterations = 10`, `cg_steps = 4`, `hl = 7d`, 3 seeds `{0, 1, 2}`.
2. **D2 three-pool candidate set & score standardization (`ItemKNN` family):**
   - Candidate set per user: **`top-500` non-excluded modelled items from the base/skip-penalized `ItemKNN` scorer unioned with that user's modelled Pool 3 (heard-but-never-completed) tracks**. **Pool 2 (known artist, new track) is deliberately NOT unioned in**—offsets only reorder Pool 2 tracks already present in the top-500, whereas Pool 3 is unioned so a positive `delta_3` can promote heard-but-never-completed tracks (~11% of targets). Log `Recall@500` ceiling on `val_sp`.
   - `sd_u` is computed over **all scores in that user's candidate set (including signed/negative scores)**, with fallback `sd_u = 1.0` if `sd_u == 0` or `< 2` candidates.
3. **Unified skip time-decay rule (both families match their positive half-life):**
   - `Skip-ItemKNN` applies **`hl_skip = 1d`** (matching `W_pos`) and `WRMF-NR` applies **`hl_skip = 7d`** (matching `X_pos`, avoiding mixing two untuned timescales). Both clamp weights at `MIN_DECAY_WEIGHT = 1e-30` before casting to `float32`.
   - Log a diagnostic reporting the **share of training skip events with decayed weight `> 0.01`** under `hl = 1d` and `hl = 7d` so readers see how much skip history each arm effectively acts on.
4. **Disentangled presets, `0%`-weight ablation rule & familiarity tie rule:**
   - Four `(w_mid, w_low)` presets crossed from `w_mid ∈ {0.25, 0.5}` × `w_low ∈ {0.0, 0.1}` (`rec, unseen, >=15s` = `1.0`; `rec, unseen, 5–15s` & `org, unseen, 5–15s / >=15s` = `w_mid`; `unseen, <5s` & `familiar 1+, 1–49%` = `w_low`; `0%` = `w_zero = 0.0`).
   - **Amendment to `0%`-weight ablation:** Compare `w_zero = 0.0` vs. **`w_zero = max(w_low, 0.1)`** at each family's winning preset so the ablation never degenerates into comparing a setting with itself when `w_low = 0.0`.
   - **Familiarity timestamp ties:** Under 5-second timestamp binning, `is_familiar = (timestamp > first_comp_ts)`; exact ties (`timestamp == first_comp_ts`) count as **`unseen (0)`**.
5. **`WRMF-NR` familiarity-split scope:** `gpu_models._build_combined_weights` zeroes `X_neg` on any `(u, i)` completed in training (`p = 1` always wins). Consequently, all familiar skips (and skips on tracks completed later in training) drop out of `X_neg`; in the `WRMF-NR` family, disentanglement tests **dwell × source on never-completed tracks** (`w_low` affects unseen `< 5s` skips only), while `Skip-ItemKNN` tests all three dimensions (`dwell × source × familiarity`). A null in `WRMF-NR` will not be interpreted as "familiarity does not matter".
6. **Symmetric validation tuning budget (eliminating cross-family validation inflation):**
   - `Tier 3 (ItemKNN + D2 offsets)`: **25 configs** (`delta_2, delta_3 ∈ {-0.5, -0.2, 0.0, +0.2, +0.5}²`) → fixes `(delta_2*, delta_3*)`.
   - `Tier 2 (Uniform Skip-ItemKNN + D2)` and `Uniform WRMF-NR`: **4 configs each** (`beta ∈ {0.1, 0.25, 0.5, 1.0}` at fixed `(delta_2*, delta_3*)`; `alpha_neg ∈ {0.5, 1.0, 2.0, 5.0}`). Plain `Uniform Skip-ItemKNN` without offsets is also logged descriptively at the same 4 `beta` values.
   - `Disentangled Skip-ItemKNN + D2` and `Disentangled WRMF-NR`: **7 configs each** via identical 2-stage sweeps—Stage A sweeps the 4 strength values (`beta` or `alpha_neg`) at the primary preset `(w_mid=0.5, w_low=0.0, w_zero=0.0)`; Stage B sweeps the remaining 3 `(w_mid, w_low)` presets at the Stage-A-best strength (plus 1 `0%`-ablation at `w_zero = max(w_low, 0.1)`). Report the exact tuned config count alongside every arm in the validation table.
7. **ACT-R fixed shift constant (`Tier 3`):** $B_{ui} = \ln \sum_e \max(\text{train\_end} - t_e, 1.0)^{-0.5}$ with $d = 0.5$, shifted by subtracting $B_{\min} = \ln(\max(\text{train\_end} - t_{\min}, 1.0)^{-0.5}) - 10^{-3}$ using the split's global $t_{\min}$ (`0`), fixed in advance (never tuned, because adding a constant $c$ shifts `ItemKNN` scores by $c \cdot \sum S$) and passed to `ItemKNN` with `raw_profile=True` (no second `log1p`).
8. **Two-notebook execution & test-split refit protocol:**
   - **Notebook 08 (`notebooks/08_e06a_500m_val.ipynb`, `val_sp` ONLY, `NB08_SYNTHETIC=1`, ~5h on Kaggle GPU):** Tunes all arms on `val_sp`, runs the `0%` ablation, measures true skip-arm-vs-base correlated half-widths, and locks the single overall primary skip-aware winner + secondary-family winner + Tier 2/3 winners. `test_sp` is never built or scored.
   - **Notebook 09 (`notebooks/09_e06a_500m_test.ipynb`, `test_sp` evaluated ONCE, `NB09_SYNTHETIC=1`, ~2h on Kaggle GPU):** Refits **every locked model from scratch on `test_sp`'s training window** with the locked hyperparameters from Notebook 08 and the exact same seeds `{0, 1, 2}` (never reusing `val_sp` fits), and reports the primary GO/NO-GO verdict, Holm-corrected secondary-family claim (97.5% CI), C1 & Pool 1–3 stratifications, all-users secondary, and Gruson (2019) exposure-conditioned diagnostics by `is_organic`.

### E06a Validation Selection Results (`notebooks/08_e06a_500m_val.ipynb`, Kaggle Tesla T4, 8h 21m, `val_sp` ONLY; `test_sp` Untouched)

- **Runtime safeguards, memory & exact E04b reproduction:**
  - Live CPU vs. CUDA `TorchALS` (`< 1e-4` gate): `max|dU| = 5.36e-07`, `max|dV| = 5.66e-07`, `max|dScore| = 1.79e-07` (**PASSED**). Live CPU vs. CUDA `WRMF-NR` (`< 1e-4` gate): `max|dU| = 1.07e-06`, `max|dV| = 1.04e-06` (**PASSED**). Live `ItemKNN (n_jobs = 2)` bit-identity: **PASSED**.
  - Memory & output hygiene: `val_sp` + pools RSS `3.73 GB`; `hl = 1d` skip matrices `8.87 GB`; after `ItemKNN` fit (`34.1 min`, `m = 550,457`, `S.nnz = 55,045,625`) `9.60 GB` (freed to `5.64 GB`); `hl = 7d` skip matrices `8.04 GB`; peak GPU VRAM `4.74 GB` (ALS) / `7.39 GB` (WRMF-NR on 16 GB T4). Output dir `124 KB` (zero cache leak).
  - Exact Tier 1 reproduction of E04b: `ItemKNN (1d)` = `0.03757 / 0.03510` (exact match to E04b `0.03757 / 0.03510`); `TorchALS (128f, α=5, hl=7d)` = `0.03687 ± 0.00008 / 0.03267 ± 0.00004` (exact match to E04b `0.03687 / 0.03267`).
- **`val_sp` confirmatory target breakdown (`n = 56,040` users, `1,456,474` Track A targets):** `Pool 1` = **50.75%**, `Pool 2` = **38.22%**, `Pool 3` = **11.03%** | `Clean` = **61.95%**, `RecSeeded` = **38.05%**. Candidate-set (`top-500 ∪ modelled Pool 3`) Recall ceiling = **`0.2778`** *(computed over all `n = 62,269` Track A users; Notebook 09 computes this separately on confirmatory users)*.
- **Skip decay diagnostics (`119,079,378` `1–49%` training skips; `30,912,665` `0%` plays; `0` missing/zero-length skips):**
  - `hl = 1d` (`Skip-ItemKNN`): **`3.43%`** of `1–49%` skips (`~4.09M` recent skips) and `3.36%` of `0%` plays carry decayed weight `> 0.01`.
  - `hl = 7d` (`WRMF-NR`): **`21.99%`** of `1–49%` skips (`~26.2M` skips) and `21.87%` of `0%` plays carry decayed weight `> 0.01`.

#### Full Cell 2 Sweep — `ItemKNN` Family (`hl_pos = 1d`, `hl_skip = 1d`, Confirmatory `n = 56,040`)

| Arm / Sweep Point | Plain Recall@20 (no offsets) | `+D2` (`d2=+0.5, d3=+0.5`) Recall@20 | `+D2` NDCG@20 | Notes |
|---|---:|---:|---:|---|
| `ItemKNN (1d)` (`β = 0`, Tier 1) | `0.03757` | `0.03917` | `0.03629` | D2 offsets lift Recall by **`+0.00160`** (`d2=+0.5, d3=+0.5`) |
| `ACT-R ItemKNN (d=0.5)` (Tier 3) | `0.02632` | — | `0.02321` *(plain)* | Landed near predicted `~0.028` (flat log decay, pre-run note) |
| `Filter-only ItemKNN (1d)` (Tier 2) | `0.03089` | — | `0.02953` *(plain)* | Masking `1–49%` skips drops Recall by **`−0.00667` (−17.8%)** |
| `Uniform Skip-ItemKNN` (`β = 0.1`) | `0.03682` | **`0.03820`** | **`0.03560`** | Monotonically decreases with `β` (both plain and `+D2`) |
| `Uniform Skip-ItemKNN` (`β = 0.25`) | `0.03580` | `0.03730` | `0.03485` | — |
| `Uniform Skip-ItemKNN` (`β = 0.5`) | `0.03430` | `0.03564` | `0.03346` | — |
| `Uniform Skip-ItemKNN` (`β = 1.0`) | `0.03136` | `0.03278` | `0.03093` | — |
| `Disentangled [m05_l00]` (`β = 0.1`) | `0.03731` | `0.03881` | `0.03602` | Stage A winner `β = 0.1`; also monotonic drop with `β` |
| `Disentangled [m05_l00]` (`β = 0.25`) | `0.03697` | `0.03853` | `0.03581` | — |
| `Disentangled [m05_l00]` (`β = 0.5`) | `0.03652` | `0.03807` | `0.03548` | — |
| `Disentangled [m05_l00]` (`β = 1.0`) | `0.03570` | `0.03712` | `0.03478` | — |
| **`Disentangled [m025_l00]` (`β = 0.1`)** | — | **`0.03896`** | **`0.03610`** | Stage B winner (**smallest negative-weight preset**) |
| `Disentangled [m025_l01]` (`β = 0.1`) | — | `0.03885` | `0.03603` | Adding `w_low = 0.1` hurts slightly (`−0.00011`) |
| `Disentangled [m05_l01]` (`β = 0.1`) | — | `0.03874` | `0.03597` | Largest disentangled weight hurts most among Stage B |
| `Ablation: [m025_l00] + 0% (w_zero=0.1)` | — | `0.03894` | `0.03607` | vs. `w_zero=0`: `−0.00002 [−0.00007, +0.00003]` (null) |

#### Full Cell 3 Sweep — `TorchALS / WRMF-NR` Family (`128f, α=5, reg=50, hl_pos=7d, hl_skip=7d`, 3 Seeds)

| Arm / Sweep Point | Conf Recall@20 (± seed SD) | Conf NDCG@20 (± seed SD) | Fit s/seed | Peak VRAM |
|---|---:|---:|---:|---:|
| **`TorchALS (7d)` completion-only (`α_neg = 0`, Tier 1)** | **`0.03687 ± 0.00008`** | **`0.03267 ± 0.00004`** | `402.1s` | `4.74 GB` |
| `Uniform WRMF-NR` (`α_neg = 0.5`) | **`0.03663 ± 0.00010`** | **`0.03245 ± 0.00006`** | `579.9s` | `7.39 GB` |
| `Uniform WRMF-NR` (`α_neg = 1.0`) | `0.03637 ± 0.00008` | `0.03222 ± 0.00005` | `579.8s` | `7.39 GB` |
| `Uniform WRMF-NR` (`α_neg = 2.0`) | `0.03596 ± 0.00010` | `0.03186 ± 0.00005` | `579.9s` | `7.39 GB` |
| `Uniform WRMF-NR` (`α_neg = 5.0`) | `0.03489 ± 0.00006` | `0.03089 ± 0.00004` | `579.9s` | `7.39 GB` |
| `Disentangled [m05_l00]` (`α_neg = 0.5`) | `0.03675 ± 0.00011` | `0.03256 ± 0.00005` | `517.6s` | `7.14 GB` |
| `Disentangled [m05_l00]` (`α_neg = 1.0`) | `0.03663 ± 0.00010` | `0.03246 ± 0.00006` | `517.5s` | `7.14 GB` |
| `Disentangled [m05_l00]` (`α_neg = 2.0`) | `0.03637 ± 0.00009` | `0.03224 ± 0.00005` | `517.9s` | `7.14 GB` |
| `Disentangled [m05_l00]` (`α_neg = 5.0`) | `0.03586 ± 0.00012` | `0.03173 ± 0.00004` | `517.8s` | `7.14 GB` |
| **`Disentangled [m025_l00]` (`α_neg = 0.5`)** | **`0.03678 ± 0.00011`** | **`0.03259 ± 0.00005`** | `517.5s` | `7.14 GB` |
| `Disentangled [m025_l01]` (`α_neg = 0.5`) | `0.03676 ± 0.00011` | `0.03259 ± 0.00005` | `579.7s` | `7.39 GB` |
| `Disentangled [m05_l01]` (`α_neg = 0.5`) | `0.03674 ± 0.00012` | `0.03255 ± 0.00005` | `579.9s` | `7.39 GB` |
| `Ablation: [m025_l00] + 0% (w_zero=0.1)` | `0.03678 ± 0.00012` | `0.03259 ± 0.00005` | `543.3s` | `7.25 GB` |

#### Validation Summary Table (With Exact Tuned Config Counts) & True Skip-Arm Paired Contrasts (`val_sp`, `n = 56,040`)

| Arm | Tier | Tuned Configs | Conf Recall@20 | Conf NDCG@20 | All Recall@20 | All NDCG@20 |
|---|---|---:|---:|---:|---:|---:|
| `ItemKNN (1d)` | Tier 1 | `1` | `0.03757` | `0.03510` | `0.03771` | `0.03526` |
| `ACT-R ItemKNN (d=0.5)` | Tier 3 | `1` | `0.02632` | `0.02321` | `0.02637` | `0.02334` |
| **`ItemKNN (1d) + D2 offsets` (`d2=+0.5, d3=+0.5`)** | **Tier 3** | **`25`** | **`0.03917`** | **`0.03629`** | **`0.03925`** | **`0.03644`** |
| `Filter-only ItemKNN (1d)` | Tier 2 | `1` | `0.03089` | `0.02953` | `0.03098` | `0.02963` |
| `Uniform Skip-ItemKNN (1d) + D2` (`β=0.1`) | Tier 2 | `4` | `0.03820` | `0.03560` | `0.03830` | `0.03576` |
| `Disentangled Skip-ItemKNN (1d) + D2` (`m025_l00, β=0.1`) | Disentangled | `7` | `0.03896` | `0.03610` | `0.03903` | `0.03627` |
| `TorchALS (128f, α=5, hl=7d)` | Tier 1 | `1` | `0.03687` | `0.03267` | `0.03691` | `0.03272` |
| `Uniform WRMF-NR (7d)` (`α_neg=0.5`) | Tier 2 | `4` | `0.03663` | `0.03245` | `0.03667` | `0.03250` |
| `Disentangled WRMF-NR (7d)` (`m025_l00, α_neg=0.5`) | Disentangled | `7` | `0.03678` | `0.03259` | `0.03682` | `0.03264` |

| Paired Contrast (`val_sp` Confirmatory `n = 56,040`) | Recall@20 Delta (95% CI, Half-Width) | NDCG@20 Delta (95% CI, Half-Width) |
|---|---|---|
| `ItemKNN + D2` vs. `ItemKNN (1d)` | **`+0.00160 [+0.00138, +0.00183]` (`±0.00023`)** | **`+0.00119 [+0.00106, +0.00132]` (`±0.00013`)** |
| `Disentangled Skip-ItemKNN + D2` vs. `ItemKNN + D2` | **`−0.00021 [−0.00035, −0.00009]` (`±0.00013`)** | **`−0.00019 [−0.00027, −0.00011]` (`±0.00008`)** |
| `Uniform Skip-ItemKNN + D2` vs. `ItemKNN + D2` | **`−0.00097 [−0.00121, −0.00074]` (`±0.00024`)** | **`−0.00069 [−0.00085, −0.00054]` (`±0.00015`)** |
| `Disentangled Skip-ItemKNN + D2` vs. `Uniform Skip-ItemKNN + D2` | `+0.00075 [+0.00055, +0.00096]` (`±0.00021`) | `+0.00051 [+0.00039, +0.00064]` (`±0.00013`) |
| `Filter-only ItemKNN` vs. `ItemKNN (1d)` | `−0.00667 [−0.00719, −0.00618]` (`±0.00051`) | `−0.00558 [−0.00597, −0.00520]` (`±0.00039`) |
| `Disentangled WRMF-NR` vs. `TorchALS (7d)` | **`−0.00010 [−0.00013, −0.00007]` (`±0.00003`)** | **`−0.00008 [−0.00009, −0.00006]` (`±0.00002`)** |
| `Uniform WRMF-NR` vs. `TorchALS (7d)` | **`−0.00025 [−0.00030, −0.00020]` (`±0.00005`)** | **`−0.00022 [−0.00025, −0.00020]` (`±0.00003`)** |
| `Disentangled WRMF-NR` vs. `Uniform WRMF-NR` | `+0.00015 [+0.00011, +0.00019]` (`±0.00004`) | `+0.00014 [+0.00012, +0.00017]` (`±0.00002`) |
| `Disentangled Skip-ItemKNN + D2` vs. `Disentangled WRMF-NR` | `+0.00218 [+0.00115, +0.00325]` (`±0.00105`) | `+0.00351 [+0.00263, +0.00444]` (`±0.00090`) |

- **Validation findings & exact caveats (consistent direction across both families):**
  1. **True skip-arm correlated half-widths vs. E04b stand-ins (`±0.00046–0.00058`):** `ItemKNN` skip-arm half-widths are `±0.00013–0.00024` (**~2–4.5× tighter** than E04b stand-ins), and `WRMF-NR` user-bootstrap half-widths are `±0.00003–0.00005` (**~9–19× tighter**). *Seed-noise caveat for `WRMF-NR`:* `±0.00003` reflects user sampling only (on 3-seed averaged user scores) and leaves out seed variance; the `−0.00010` gap is about one single-seed SD (`±0.00008–0.00011`), so Notebook 09 will report all three individual same-seed paired differences (`seed 0`, `seed 1`, `seed 2`) alongside the 3-seed average.
  2. **Monotonic loss with negative penalty, but small effect sizes at the selected settings:** Recall@20 decreases monotonically with `β` (plain and `+D2` `ItemKNN`) and with `α_neg` (`WRMF-NR`). Both families pick the smallest penalty (`β = 0.1`, `α_neg = 0.5`) and smallest-weight preset (`m025_l00`), yet still trail the zero-penalty backbone: `−0.00021 [−0.00035, −0.00009]` (**~−0.5% relative**) vs. `ItemKNN + D2`, and `−0.00010 [−0.00013, −0.00007]` (**~−0.3% relative**) vs. `TorchALS (7d)`. Those selected-arm losses are statistically significant (user-paired) but practically negligible; only stronger penalties do large damage (e.g., `Uniform Skip-ItemKNN` at `β = 1.0` loses **~16.5% relative**, `0.03757 → 0.03136` plain and `0.03917 → 0.03278` `+D2`).
  3. **Disentangled vs. uniform (`+0.00075` in ItemKNN, `+0.00015` in WRMF-NR) — shrinkage hypothesis not yet separated from targeting:** Total negative penalty weight was **not** matched between `m025_l00` and `uniform` (`m025_l00` has substantially lower total weight), so *"less weight causes less harm"* is a plausible hypothesis, not proven—better targeting could also contribute. Weight-matched penalties, wider offsets, and negative `β` (skips as weak positives) are deferred to a separate exploratory `val_sp` entry after E06a concludes.
  4. **D2 three-pool offsets (`+0.00160 [+0.00138, +0.00183]`, +4.3% rel.) sit at the upper grid edge (`delta_2 = +0.5, delta_3 = +0.5`):** Larger offsets might improve further. Because both offsets are equal (`+0.5, +0.5`), this combination is equivalent to demoting Pool 1 (new artists) by `0.5 SD` relative to Pools 2 and 3, and the full 25-point grid was not printed, so `delta_3` alone cannot be separated out from Notebook 08's output.
  5. **Filter-only (`−0.00667`, −17.8% rel.) & Pool 3 definition:** Masking `1–49%` skipped tracks removes valid Track A targets automatically, so part of Filter-only's drop is mechanical rather than proof of "strong positive signal"—what it shows is that heard-but-unfinished tracks are worth keeping as candidates. Note also that Pool 3 includes tracks with only `0%` plays (not solely `1–49%` skips).
  6. **Mechanism distinction between the two families:** `ItemKNN` has **zero self-similarity** (`S_ii = 0`), so a skip penalty lowers *similar* neighbour tracks rather than the skipped track itself. By contrast, `WRMF-NR` directly pushes down the **skipped track itself** (`p_ui = 0`), which can be a Pool 3 target; its loss may therefore stem partly from how Track A defines Pool 3 targets. Notebook 09's Pool 1/2/3 breakdown will test this directly.
  7. **`0%` ablation is null in both families** (`−0.00002 ± 0.00005` in `ItemKNN`; `+0.00000 ± 0.00001` in `WRMF-NR`), consistent with E05.

#### Pre-Run Expectations for Notebook 09 (`test_sp` Refit Once — Committed Prior to Building Notebook 09)
- **Expectation 1 (Primary GO/NO-GO):** Expect **NO-GO** for the locked primary arm (`Disentangled Skip-ItemKNN (1d) + D2`)—the GO rule requires beating `ItemKNN (1d) + D2`, and it already trails it on validation (`−0.00021`, −0.5% rel.). Running Notebook 09 as locked remains worthwhile (~2.5h) for a clean out-of-sample negative confirmatory result and the stratified decompositions.
- **Expectation 2 (D2 offsets):** Expect `ItemKNN (1d) + D2 (+0.5, +0.5)`'s gain over `ItemKNN (1d)` to come from **Pools 2 and 3, at Pool 1's expense**.
- **Expectation 3 (`WRMF-NR` mechanism):** Expect `WRMF-NR`'s loss relative to completion-only `TorchALS (7d)` to be **concentrated in Pool 3** (where `WRMF-NR` directly suppresses the skipped candidate itself).
- **Deferred exploratory follow-ups (strictly on `val_sp`, separate entry after E06a):** wider D2 offset grid, total-weight-matched disentangled vs. uniform skip penalties, and negative `β` (treating skips as weak positives).
- **Cutoff for Expectation 3 (set while Notebook 09 v2 was running, before any output was seen; chosen after the original pre-registration):** "Concentrated in Pool 3" means that in Table 5b, Pool 3 accounts for **more than half** of the overall `Disentangled WRMF-NR − TorchALS (7d)` Recall@20 loss, with all three same-seed overall differences negative. If the overall 95% CI includes zero or the seeds disagree in sign, the result is **inconclusive**, because shares of a near-zero difference mean little. This affects interpretation only; the notebook is unchanged.
- **Pre-result Notebook 09 amendment (Table 5b — additive Recall@20 decomposition):** Added Table 5b (`hits in stratum / min(20, ALL targets)`, summing exactly to the overall confirmatory Recall@20 delta across Pools 1–3 and across C1 Clean/RecSeeded) to Notebook 09 Cell 4 before any test output was seen; the first Kaggle run (`v1`) was cancelled unread (`KernelWorkerStatus.CANCEL_ACKNOWLEDGED`) ~1–2 minutes after start. All within-pool/C1 breakdowns, `Popularity (28d)`, and plain (no-offset) skip arms are labelled strictly descriptive.

### E06a Locked Configuration for Notebook 09 (`test_sp` Refit Once — Committed Prior to Any `test_sp` Code)

Verbatim JSON exported from Notebook 08 Cell 4 (every locked model will be refitted from scratch on `test_sp`'s training window using these exact hyperparameters and seeds `{0, 1, 2}`):

```json
{
  "primary_winner": "Disentangled Skip-ItemKNN (1d) + D2",
  "secondary_winner": "Disentangled WRMF-NR (7d)",
  "itemknn": {
    "hl": 1.0,
    "k": 100,
    "min_users": 5,
    "d2_delta2": 0.5,
    "d2_delta3": 0.5,
    "uniform_beta": 0.1,
    "disentangled_beta": 0.1,
    "disentangled_preset": "m025_l00",
    "zero_ablation_w_zero": 0.1
  },
  "wrmf": {
    "factors": 128,
    "alpha": 5.0,
    "reg": 50.0,
    "hl": 7.0,
    "uniform_alpha_neg": 0.5,
    "disentangled_alpha_neg": 0.5,
    "disentangled_preset": "m025_l00",
    "zero_ablation_w_zero": 0.1
  },
  "diagnostics": {
    "hl_1d": {
      "half_life_days": 1.0,
      "n_skip_events_1_49": 119079378.0,
      "share_skip_weight_gt_001": 0.034326254206668766,
      "n_zero_events": 30912665.0,
      "share_zero_weight_gt_001": 0.03362275623923075,
      "n_missing_len_skips": 0.0
    },
    "hl_7d": {
      "half_life_days": 7.0,
      "n_skip_events_1_49": 119079378.0,
      "share_skip_weight_gt_001": 0.21991451786051486,
      "n_zero_events": 30912665.0,
      "share_zero_weight_gt_001": 0.21874791448747624,
      "n_missing_len_skips": 0.0
    }
  }
}
```

---

### E06a Test Results (`notebooks/09_e06a_500m_test.ipynb`, `test_sp`, Run Once) — **NO-GO**

**Checks:** 62,448 confirmatory users (69,442 in all); 87.98% of targets are in the model's catalogue; all hardware equivalence checks passed.

**Primary test.** The locked arm, `Disentangled Skip-ItemKNN (1d) + D2`, had to beat all seven comparators on Recall@20. It beat six and lost to the same model without skips.

| Comparator | Recall@20 | Locked arm minus comparator [95% CI] | Result |
|---|---|---|---|
| **`ItemKNN (1d) + D2`** | 0.03765 | **−0.00025 [−0.00035, −0.00014]** | **Fail** |
| `Uniform Skip-ItemKNN (1d) + D2` | 0.03687 | +0.00053 [+0.00031, +0.00075] | Pass |
| `ItemKNN (1d)` | 0.03645 | +0.00095 [+0.00072, +0.00118] | Pass |
| `TorchALS (7d)` | 0.03624 | +0.00116 [+0.00016, +0.00219] | Pass |
| `Uniform WRMF-NR (7d)` | 0.03607 | +0.00133 [+0.00032, +0.00237] | Pass |
| `Filter-only ItemKNN (1d)` | 0.02898 | +0.00843 [+0.00791, +0.00894] | Pass |
| `ACT-R ItemKNN (d=0.5)` | 0.02544 | +0.01196 [+0.01110, +0.01275] | Pass |

The locked arm scored 0.03740. Its loss to `ItemKNN + D2` is about 0.7% relative: reliable, but small. The wins over the plain models come from the D2 offsets, not from skips.

**Secondary test (`WRMF-NR`, Holm 97.5% CI).** `Disentangled WRMF-NR − TorchALS`: −0.00007 [−0.00011, −0.00005], about −0.2% relative; same-seed differences −0.00004, −0.00006 and −0.00012. Disentangled beat uniform by +0.00010 [+0.00006, +0.00013]. Total penalty weight was not matched, so this may only mean that a smaller penalty does less harm.

**Pre-run expectations (Table 5b, additive contributions to the overall Recall@20 difference):**

| Contrast | Pool 1 (new artist) | Pool 2 (known artist) | Pool 3 (heard, never completed) | Overall |
|---|---|---|---|---|
| `ItemKNN + D2` vs `ItemKNN` | −0.00139 | +0.00150 | +0.00109 | +0.00119 |
| `Disentangled WRMF-NR` vs `TorchALS` | −0.00001 | −0.00001 | −0.00005 | −0.00007 |

1. **No-go for the primary arm:** met.
2. **D2 gains come from Pools 2 and 3, at Pool 1's expense:** met.
3. **`WRMF-NR`'s loss is concentrated in Pool 3:** met by the cutoff. From the rounded figures, Pool 3 accounts for roughly 60–85% of the loss, and all three seeds are negative. The loss itself is tiny.

**Two readings to avoid:**
- **D2's gain is not better new-artist discovery.** Among users with new-artist targets, Recall@20 on those targets falls by about 20% (0.01171 → 0.00935). Overall Recall rises because known artists and previously heard tracks gain more.
- **Filter-only's loss does not show that skips are positive.** Against `ItemKNN (1d)` it loses 0.00748 overall: +0.00129 from Pool 1, +0.00205 from Pool 2 and −0.01081 from Pool 3. Hiding skipped tracks removes valid targets and frees slots for others, so the result depends on whether returning to a skipped track counts as discovery. Any paper has to justify that definition.

**Conclusion:** in both model families, the skip penalties selected on validation gave slightly worse discovery rankings than leaving skips out. This covers the tested designs only (penalties on ItemKNN neighbours and `WRMF-NR` negatives).

---

## E07 · Why Doesn't a Signal That Predicts Lower Return Help Ranking? — **PRE-REGISTERED (Committed Before Any Notebook 09 Output Was Seen and Before Any E07 Code)**

**Puzzle:** E02 found that skipped tracks return less often than completed ones, yet on `val_sp` every tested skip penalty lowered Track A Recall@20 (E06a). **Proposed explanation:** E02 compares a skip with a *completion*, but a discovery ranker mostly compares it with tracks the user has *never heard*. A skip could be worse than a completion and still better than no exposure.

**Shared rules:** Yambda-500M users outside Yambda-50M; equal-weight per-user estimates; user-level bootstrap 95% CIs (2,000 resamples). Events from `test_start = t_max - 14d` onwards are dropped before anything is computed, so no anchor or outcome falls in the final 14 days.

### Q1 — Replication of E02 Test A
- **Method (unchanged from E02):** skip = `played_ratio_pct < 50` (**including 0% plays**); per-user 30d warm-up; 30d lookahead; 1-hour minimum return gap; outcome `future_organic_complete`; paired within-user `skip - completion`.
- **Primary pass (both required), tracks with 0 prior completions:** the whole 95% CI lies below **−1.9pp** for recommended plays and below **−6.7pp** for organic plays (half of E02's −3.86pp and −13.39pp).
- **Secondary:** familiarity `1–2`, `3–9`, `10+`; `1–49%` skips only; absolute gaps, ratios and odds ratios together. A recommended-vs-organic difference is claimed only if it holds on all three scales.
- **If it fails:** stop and rethink; the first half of the puzzle is gone.
- **Scope:** new users, but the same platform and period, so this is a modest test.

### Q2 — Are Skipped Tracks, and Their Neighbours, Better or Worse Candidates Than Matched Unheard Tracks?
- **Dates:** primary `T0 = test_start - 30d`; repeat at `T0 - 37d` (the two skip weeks and outcome windows do not overlap). Users need at least 30 days of history before T0. `ItemKNN` (`k = 100`, `log`, `min_users = 5`, `hl = 1d`) is refitted on data before each T0; only modelled tracks are eligible.
- **Outcome:** organic completion within 30 days after T0, for every group.

| Analysis | Group of interest | Matched controls |
|---|---|---|
| **2a** | First heard as a recommended `1–49%` skip in the 7 days before T0, not completed by T0 | Never heard before T0 |
| **2b** | Unheard before T0, and in the top-100 `ItemKNN` neighbours (the skipped track's row of `S`) of a 2a skip | Unheard, and not a neighbour of any `1–49%` skip that week |
| **2b, second comparison** | Same as 2b | Unheard neighbours of that week's completed recommended plays; tracks in both neighbour sets are excluded from both |

- The same analyses are run for organic skips as a secondary result.
- **Matching (within user):** on (i) the track's **rank** by `ItemKNN` score at T0 among the user's never-completed modelled tracks, log scale, (ii) log1p of distinct listeners in the 28 days before T0, each within 0.2 SD (SD over the pooled group of interest), and (iii) exact known-artist status at T0. Up to 5 nearest controls per track, reusable within a user. 2b uses at most 50 seeded random tracks per user.
  - *Rank replaces raw log score:* at `hl = 1d`, scores span about 30 orders of magnitude, so in a simulation a 0.2 SD caliper on log score let scores differ by about 70×; on log rank it is about 1.2×.
  - Zero-score tracks have no meaningful rank. They are matched only with each other and reported separately.
- **Balance check, run and committed with outcomes hidden:** at least 50% of tracks matched and standardised differences below 0.1. If it fails, widen the caliper to 0.3 SD once, then lock. If it still fails, report Q2 as limited to the matched tracks.
- **Sensitivity:** rank from completions before the skip week only.
- **Estimate:** average a track's controls, then average over the user's matched tracks, then over users. Report the ratio of the two mean rates and the percentage-point gap.

| 95% CI of the ratio | Verdict |
|---|---|
| Entirely above 1.10 | Better |
| Entirely below 0.90 | Worse |
| Entirely within 0.90–1.10 | Practically the same |
| Anything else | Inconclusive |

| 2a (track) | 2b (neighbours) | Reading |
|---|---|---|
| Better | Better | Skips are weak positives; supports the proposed explanation |
| Worse | Worse | The proposed explanation fails |
| Better | Worse | Conflicts with the penalty results; investigate before recommending anything |
| Worse | Better | Conflicts with the penalty results; investigate before recommending anything |

- **The "Better + Better" and "Worse + Worse" readings were replaced on 2026-12-15, before any outcome code**, because the second 2b comparison failed its balance check. See "E07 Q2 Outcome Rules".
- "Practically the same" or "Inconclusive" in either column means no claim about its sign. The verdict uses the primary T0; if the earlier T0 gives the opposite verdict, no sign is claimed.
- The E06a penalties used recommended *and* organic skips, so the penalty results are called explained only if both sources give the same verdict.
- **Limit:** Yandex chose what to play, probably using information we cannot match on. "Better" would show that skipped tracks are good *candidates*, not that being played or skipped caused the return.

### Metric Test — Do Skip Penalties Help Where Completions and Skips Are Compared Directly?
- **Task:** within-user AUC for completed vs. `1–49%` skipped tracks among recommended plays in the `val_sp` evaluation window, limited to tracks never completed in training. Ties count as half; users need at least one of each.
- **Primary:** `ItemKNN (1d) + D2 (+0.5, +0.5)` with the `m05_l00` penalty at `β = 1.0`, against the same model without it. **Pass:** AUC gain of at least **0.005** with the CI above zero.
- **Secondary:** `β = 0.1, 0.25, 0.5` as a dose-response curve; the locked arm (`m025_l00`, `β = 0.1`); and each track's training skip rate as a simple baseline.
- **Disclosure:** `β = 1.0` was chosen after seeing its `val_sp` Recall@20 (−5.2% with D2), but not its AUC. The locked arm moved Recall by only 0.5%, so it is probably too weak for this test.

### Registered Later
- **Q3 (do skip terms improve discovery?)** and **Q4 (do real skip types beat shuffled ones?)** get their own entry after these results and after the D2 grid is widened. Intended bars: at least 1% relative Recall@20 over re-tuned `ItemKNN + D2` with the CI above zero, and the same margin over shuffled labels averaged over several shuffles. If Q3 fails, skip terms are dropped from the ranker whatever Q4 shows. `val_sp` has already been used for selection, so any winner needs confirming on fresh users.

*The half-gap, 10%, 0.005 and 1% cutoffs are judgement calls fixed here in advance.*

### E07 Q1 Implementation Details (Pinned Before the Notebook 10 Run)
- **Code:** `musicbehav.returns` runs E02's own functions unchanged on shards of complete users. The last anchor time comes from the whole truncated log, not from each shard.
- **Gate:** the same code must first reproduce E02 Test A on the 50M users (event and paired-user counts exactly; per-user rates and gaps to the published two decimals). If it does not, the notebook stops before touching the new users.
- **Source difference:** organic minus recommended skip effect as a gap, log ratio and log odds ratio, per familiarity level and for the change from unseen to 10+, over the same users. A difference is claimed only if all three 95% CIs exclude zero in the same direction.
- **Gate correction (before any Notebook 10 run):** the gate above could not have passed, because E02's table came from `prepare_listens` before its sort-order fix (notebook 02 ran code `634f1d2`). It now compares with E03's re-run of Test A, which ran the corrected code (`a912495`, confirmed by the code hash in its Kaggle script). Paired-user counts must match E03 exactly, and rates and gaps to two decimals. E03 did not save per-cell event counts, so skip and completion totals per source are checked instead (exactly; 34,233,695 events in all): the fix moves tied plays between familiarity levels but cannot change these totals. On a real 368-user sample the Q1 code and `a912495` give identical tables. The tolerance is unchanged, and this affects only the check on the 50M users, not Q1's method or pass criteria.

### E07 Metric Test Implementation Details (Pinned Before the Notebook 11 Run)
- **Pairs:** one row per user and track, from recommended plays in the `val_sp` window. A track counts as completed if any of those plays reached 50%, and as skipped if it only had `1–49%` plays (`0%`-only tracks are dropped). Organic plays in the window are ignored. Users also need at least one training completion, otherwise the model scores nothing; they need not be Track A users.
- **Scores:** as in notebook 08. D2 offsets are multiples of `sd_u`, taken from each arm's own candidate set. Tracks outside the model's catalogue (fewer than 5 training listeners) rank last, tied with each other. The primary test includes them; a secondary table leaves them out.
- **Gate:** all six arms must reproduce notebook 08's confirmatory Recall@20 and NDCG@20 to the published five decimals, along with its user count and ItemKNN size. Otherwise the notebook stops before any AUC is computed.
- **Skip-rate baseline:** `1–49%` skips / (`1–49%` skips + completions) per track, over all users and sources before `train_end`, shrunk towards the overall rate with a weight of 20 plays (fixed here, not tuned).
- **Exploratory:** the same table split by whether the user had played the track before (Pool 3 vs. Pools 1 and 2).
- **Scope:** the recommender chose which tracks appear, so this measures ranking among tracks it already picked.
- **Additions before any Notebook 11 run (the primary test is unchanged):**
  - **Reading a miss:** gain of at least 0.005 with the CI above zero = pass; whole CI below 0.005 = fail, a useful gain is ruled out; anything else = fails the bar but is inconclusive.
  - **Descriptive table without D2 offsets:** the penalty changes `sd_u`, and so the size of the offsets. This shows how much of any change comes from the penalty itself.
  - **Share of tracks with a raw score of exactly 0:** if it is high, the model has little to rank on and a small effect means less.
  - **Label caveat:** a track skipped when recommended but completed in an organic play still counts as skipped.

### E07 Reading Rules (Logged While Notebooks 09, 10 and 11 Were Running, Before Any Output Was Seen)
- **Metric test, with vs. without D2 offsets** (the verdict always comes from the pre-registered table with offsets):

| With offsets | Without offsets | Likely reading |
|---|---|---|
| Gain | Gain | The penalty itself helps order these tracks |
| Gain | No gain | The gain probably comes from the offset size changing, not from the skip signal |
| No gain | Gain | Offsets or rounding may be hiding an effect; worth a logged follow-up |
| No gain | No gain | This kind of penalty does not help here |

- **Known limitation, float32 rounding:** with a 1-day half-life, scores from plays roughly a month old are so small that adding a D2 offset can make different scores identical. This affects only tracks that get an offset (Pools 2 and 3), and the extra ties can hide a real difference. If it matters, the pre-registered result stands and this is reported as a limitation; adding offsets in float64 would be a separately logged follow-up run.
- **Order of work:** each notebook is written up on its own pre-registered terms before any are compared. Only Q1 decides whether Q2 goes ahead, and the results of notebooks 09 and 11 do not change Q2's design.

### E07 Q1 Results (`notebooks/10_e07_q1_replication.ipynb`) — **REPLICATES**

**Gate:** passed; the code reproduced E03's corrected Test A on the 50M users. **New data:** 285,897,068 plays from 71,069 users outside Yambda-50M.

**Primary (0 prior completions):**

| Source | Skip minus completion [95% CI] | Bar (whole CI below) | E02 | Result |
|---|---|---|---|---|
| Recommended | −3.79pp [−3.86, −3.71] | −1.9pp | −3.86pp | Pass |
| Organic | −12.72pp [−12.83, −12.60] | −6.7pp | −13.39pp | Pass |

**Secondary (skip = under 50%, as in E02):**

| Source | Prior completions | Users | Completed → skipped | Gap | Ratio | Odds ratio |
|---|---|---|---|---|---|---|
| Recommended | 0 | 63,342 | 7.53% → 3.74% | −3.79pp | 0.497 | 0.478 |
| Recommended | 1–2 | 56,592 | 10.59% → 7.15% | −3.45pp | 0.675 | 0.649 |
| Recommended | 3–9 | 47,256 | 18.32% → 14.56% | −3.76pp | 0.795 | 0.760 |
| Recommended | 10+ | 30,014 | 40.85% → 36.51% | −4.34pp | 0.894 | 0.833 |
| Organic | 0 | 64,601 | 26.73% → 14.01% | −12.72pp | 0.524 | 0.447 |
| Organic | 1–2 | 61,118 | 46.41% → 35.95% | −10.46pp | 0.775 | 0.648 |
| Organic | 3–9 | 56,674 | 61.66% → 53.23% | −8.44pp | 0.863 | 0.707 |
| Organic | 10+ | 45,244 | 75.79% → 69.89% | −5.91pp | 0.922 | 0.741 |

- Every gap, ratio and odds ratio has a 95% CI on the lower-return side. Using `1–49%` skips only gives the same picture (−3.67pp and −13.03pp for unseen tracks).
- **Per-user and event-pooled estimates disagree for familiar recommended plays**, as in E02: the pooled ratio is 1.060 [1.043, 1.077] at `3–9` and 1.213 [1.186, 1.241] at `10+`, which suggests skips lead to *more* returns, while the per-user ratios (0.795 and 0.894) say fewer. At `3–9` the 50M pooled interval in E02 included 1; here both exclude it. The per-user estimate leads. This is one of the clearest methodological findings, now seen in new users.
- **No recommended-vs-organic difference is claimed.** None of the five contrasts agrees on all three scales, under either skip definition. In percentage points the penalty shrinks with familiarity only for organic plays, but as a ratio or an odds ratio it shrinks for both. **This withdraws the E02–E03 reading that the penalty shrinks with familiarity only for organic plays.**

**Conclusion:** skipped tracks return less often than completed ones at the same familiarity, with nearly the same effect size in new users. These users share E02's platform and period, so this is a modest test. Q2 may go ahead as logged.

### E07 Metric Test Results (`notebooks/11_e07_metric_test.ipynb`) — **FAIL: A USEFUL GAIN IS RULED OUT**

**Gate:** passed; all 12 of notebook 08's Recall@20 and NDCG@20 values reproduced. **Data:** 50,369 users and 4,712,592 tracks (3,072,613 completed, 1,639,979 skipped).

| Model | AUC | Gain over no penalty [95% CI] | Gain without D2 offsets |
|---|---|---|---|
| No penalty | 0.5401 | – | – |
| `m05_l00`, `β = 0.1` | 0.5397 | −0.0004 [−0.0007, −0.0000] | −0.0005 |
| `m05_l00`, `β = 0.25` | 0.5396 | −0.0005 [−0.0008, −0.0001] | −0.0007 |
| `m05_l00`, `β = 0.5` | 0.5394 | −0.0006 [−0.0011, −0.0002] | −0.0010 |
| **`m05_l00`, `β = 1.0` (primary)** | 0.5390 | **−0.0011 [−0.0016, −0.0006]** | −0.0014 |
| `m025_l00`, `β = 0.1` (locked arm) | 0.5397 | −0.0004 [−0.0007, −0.0000] | −0.0005 |
| Track's training skip rate | 0.5521 | +0.0120 [+0.0099, +0.0138] | – |

- **Verdict:** the whole CI is below the 0.005 bar. The loss grows with the penalty but is very small at every strength.
- **Offsets:** there is no gain with or without them, so by the reading rules this kind of penalty does not help here. The no-offset scores have no offset rounding, so rounding is not hiding a gain.
- **Weak scores throughout:** chance is 0.5, so even the skip-rate baseline separates completed from skipped tracks only slightly. In the base model 22.2% of tracks have a raw score of exactly 0 (19.8% of completed, 26.7% of skipped).
- **Catalogue tracks only (secondary):** −0.0013 [−0.0019, −0.0007]. **Exploratory:** no gain for tracks never played before (−0.0011) or heard but never completed (−0.0035).
- **Caveats:** the recommender chose these tracks, and a track skipped when recommended but completed in an organic play counts as skipped.

- **Scope:** only ItemKNN neighbour penalties were tested here, not uniform or `WRMF-NR` ones. They also fade fast: with the 1-day half-life, only about 3.4% of past skips keep a weight above 0.01.
- **Lead, not a finding:** the skip-rate baseline hints that *which track it is* matters more than this user's recent skips of similar tracks. It pools every user's plays and is still weak.

**Conclusion:** penalising tracks similar to *recent* skips does not help order the tracks the recommender had already picked. This is not a result about skips in general.

### E07 So Far: What the Three Results Say Together
*Superseded by "E07 Q1, Q2 and the Penalty Results Together", written after Q2.*
- Skips are associated with lower return (Q1), yet the tested penalties help neither discovery (E06a test) nor ordering of tracks that were actually played (metric test).
- **The proposed explanation is incomplete.** If penalties failed only because discovery compares skips with never-heard tracks, the metric test should have shown a gain.
- **One remaining possibility, not yet tested:** Q1 concerns the skipped track itself, while the ItemKNN penalty acts on similar tracks, and the signal may not carry over to them. Q2b tests this, and Q2a compares skipped tracks with matched unheard ones. Q2's design is unchanged.

### E07 Q2 Expectations (Logged Before Any Q2 Code or Run)
- **2b (neighbours):** "practically the same", given the metric test.
- **2a (the skipped track itself):** no firm prediction.

### E07 Q2 Matching Details (Pinned Before the Notebook 12 Run; Outcomes Hidden)
The design is as registered. These are the choices it left open. `musicbehav.matching` drops every event from T0 onwards on loading and contains no outcome code; a test confirms that changing later events changes nothing.
- **Groups:** "heard" means any listen, including 0% plays. A 2a track's first logged listen, in file order within ties, must be the `1–49%` skip. "Completed plays" in the second 2b comparison come from the same source as the skips. Its sample of up to 50 tracks is drawn after the overlap is removed.
- **Model:** similarities are refitted on all users' completions before T0, as in E06a; only the estimates leave out the 50M users. Tied scores share their average rank.
- **Listeners:** distinct users with a play of at least 1% in the 28 days before T0. For 2a tracks the user's own skip is subtracted, because unheard controls cannot include the user.
- **Nearest:** smallest value of the larger of the two standardised differences, so the 0.2 SD matches are exactly the 0.3 SD matches that fall within 0.2.
- **Zero-score tracks:** matched on listeners (with their own SD) and known-artist status, random among ties. They are left out of the 50% and 0.1 checks and reported separately.
- **Balance:** standardised differences use the estimate's weights (controls → track → user) and the SD of the whole group of interest. The matched share counts tracks.
- **Widening:** decided separately for each analysis and source. If either T0 fails at 0.2 SD, for any reason, both dates use 0.3 SD.
- **Sensitivity:** ranks from completions before the skip week, with the same similarities and decay measured to T0; primary T0 only.
- **Lock:** the notebook prints a fingerprint of every set of matches. The outcome notebook must reproduce them all before computing any outcome.
- **Already seen:** balance, but no outcomes, for 368 users of the 50M sample in a code check. 2a and 2b matched over 90% of scored tracks, and the second 2b comparison about 20%. Nothing was changed as a result.

### E07 Q2 Rules Added While Notebook 12 Was Running (Before Any Balance Result or Outcome Was Seen)
- **Notebook 12 relaunched with faster code (2026-12-15, before any output was seen):** the first run (code `1b0405141d83`) was still going after about 8 hours and had shown no results. The relaunch uses code `4e3337aef0a0`. The 368-user check had few tracks and missed two costs: scanning the modelled tracks for controls for zero-score tracks, and catalogue-length masks rebuilt for every user. The new code looks eligible tracks up directly, reuses the masks and runs users in parallel. The rules, calipers, seed and random draws are unchanged. Results come only from the relaunched run.
  - **Same matches:** all six fingerprints equal the old code's on 97 users with real histories, with one worker or four.
  - **Timing (corrected while the relaunch was running, before any output):** the first timing test used a 9.3M-track catalogue, about three times the real size (3,004,578 tracks). It took about 440 ms per user with the old code and 54 with the new code on four workers. At the real size, with 550,000 modelled tracks, the figures are 368 and 40. These are still likely too slow: similarities and listener counts were simulated, and about three quarters of tracks scored zero, against 21–35% in the 368-user check. Whether the first run would have finished within Kaggle's limit is therefore not known.
- **If the relaunch times out:** all matching is in one cell and balance is printed only afterwards, so a timeout would keep the progress lines but no matches, balance or fingerprints. In that case, split the dates into separate cells, print balance after each, and save the matches to a file before relaunching.
- **Outcome notebook order:** it has to rebuild every match. Check all the fingerprints before computing any outcome, then print results as each analysis finishes.
- **If a fingerprint does not match:** the profile behind the ranks is not guaranteed to repeat bit for bit, because Polars can add decimals in a varying order. In a repeat test about 1.8% of profile values changed in their last digits, although all fingerprints still agreed on 1,482 synthetic users. On the full data a near-tie could swap two ranks. If any fingerprint differs, compute no outcomes. Re-run the matching with the same code and calipers, save the matches to a file, confirm that the balance results agree, and lock that file instead.
- **What 2a can show:** 2a leaves out skipped tracks the user completed before T0. That suits a ranker choosing at T0, but it misses the quickest returns. "Worse" would mean *a worse candidate by T0*, not that skipped tracks are worse in general. 2a rates cannot be compared directly with Q1's, whose 30 days start at the skip.
- **If the second 2b comparison fails its balance check:** it is what separates "similar to a skip" from "similar to whatever was being played". If it is limited to matched tracks, a "better" or "worse" 2b result is not credited to skips specifically. The caliper is not widened beyond 0.3 SD and no other rule is loosened to reach 50%.
- **After Notebook 12:**

| Result | Next step |
|---|---|
| 2a and 2b pass | Build the outcome notebook as registered |
| Only the second 2b comparison fails | Go ahead, with the limit above |
| 2a or 2b fails after widening | Go ahead, but state that the result covers matched tracks only, and describe how they differ from the rest |
| An error, or a match rate far from the 368-user check | Find out why before building anything |

- **Zero-score tracks:** report their share next to the main result. They are outside the main estimate, so if there are many, Q2 describes only part of the skipped tracks.

### E07 Q2 Matching Results (`notebooks/12_e07_q2_matching.ipynb`; No Outcomes Computed) — **2a AND 2b PASS; THE SECOND 2b COMPARISON FAILS**

**Run:** code `4e3337aef0a0`, no errors. Eligible users with a first-heard skip: 47,802 at the primary T0 and 41,754 at the earlier one. Modelled tracks: 525,733 and 473,639.

Tracks with a score above zero, at the locked caliper (primary T0 / earlier T0):

| Analysis | Skips | Locked caliper | Tracks | Matched | SMD listeners | SMD rank | Verdict |
|---|---|---|---|---|---|---|---|
| 2a | Recommended | 0.2 | 394,715 / 331,463 | 96.5% / 96.4% | +0.006 / +0.007 | −0.005 / −0.005 | Passes |
| 2a | Organic | 0.2 | 200,337 / 178,990 | 93.3% / 93.3% | +0.007 / +0.007 | −0.008 / −0.008 | Passes |
| 2b | Recommended | 0.2 | 1,315,676 / 1,121,627 | 90.3% / 89.8% | +0.005 / +0.006 | −0.010 / −0.010 | Passes |
| 2b | Organic | 0.2 | 853,841 / 748,211 | 86.1% / 85.8% | +0.004 / +0.005 | −0.012 / −0.012 | Passes |
| 2b vs completed neighbours | Recommended | 0.3 | 963,112 / 828,838 | 36.3% / 36.3% | +0.020 / +0.021 | +0.108 / +0.109 | **Fails** |
| 2b vs completed neighbours | Organic | 0.3 | 517,218 / 448,952 | 29.1% / 28.1% | +0.025 / +0.026 | +0.105 / +0.106 | **Fails** |

- **Against the 368-user check:** 2a and 2b match rates are 2 points higher to 5 points lower, so there is no sign of an error.
- **Second 2b comparison:** at 0.2 SD it failed only on the matched share (22–28%). Widening raised the share to 28–36%, still under 50%, and pushed the rank difference just over 0.1, so it now fails both checks. The widening rule is applied as written: it stays at 0.3 SD, limited to matched tracks. **A "better" or "worse" 2b result is therefore not credited to skips specifically.**
- **Sensitivity (ranks from before the skip week, primary T0):** everything passes, including the second 2b comparison (84.6% recommended, 82.1% organic; rank +0.007 and +0.018). This suggests that completions in the skip week raise the ranks of their own neighbours, leaving few comparable controls. It does not lift the limit above, which was set on the primary matching before these results.

**Zero-score tracks (outside the main estimate), primary T0 / earlier T0:**

| Analysis | Recommended skips | Organic skips |
|---|---|---|
| 2a | 21.4% / 20.0% | 34.3% / 33.8% |
| 2b | 28.0% / 27.4% | 47.6% / 47.4% |
| 2b vs completed neighbours | 43.9% / 42.6% | 66.3% / 66.4% |

- **Scope:** the main 2b estimate for organic skips covers only about half of the sampled neighbours, and 2a for organic skips about two thirds of the skipped tracks, before unmatched tracks are removed. Their shares go next to the main results.
- In 2a and 2b, 99.8–100% of zero-score tracks were matched. In the second 2b comparison none were, at either date: its controls are neighbours of tracks completed that week, which the profile already gives a positive score.

**Locked fingerprints:**

| Analysis | Skips | Primary | Earlier | Sensitivity |
|---|---|---|---|---|
| 2a | Recommended | `e261c5caebc4a52b` | `3c8dc5885897db86` | `5b0935e3df9b2ec9` |
| 2a | Organic | `f72928907fe2de42` | `d24cdde961821431` | `253151f08ab23db2` |
| 2b | Recommended | `0f6d5286c26b1c6a` | `0354ff96b589e623` | `54c04d9ec5098266` |
| 2b | Organic | `ebc0ceede2cebd7c` | `d572fb79adecfbce` | `3330964a5184b5b7` |
| 2b vs completed neighbours | Recommended | `ea8f0b7a8ece8d18` | `e1c2ad92bf7358cb` | `e9224f20a4494d2c` |
| 2b vs completed neighbours | Organic | `215d5469f5063fbb` | `85f6db0c2519ad9e` | `9d0f658788d38872` |

**Next step, by the logged table:** build the outcome notebook, with the limit on 2b above.

### E07 Q2 Outcome Rules (Logged After the Balance Results, Before Any Outcome Code or Outcome Was Seen)
**Reading table.** This replaces the registered one, which credited 2b to skips. The failed second comparison no longer allows that.

| 2a (track) | 2b (neighbours) | Reading |
|---|---|---|
| Better | Better | Tracks near skips are better candidates than others at the same rank. That could explain why pushing them down hurts, whether or not the skip is the reason. It does **not** show that skips are weak positives |
| Worse | Worse | The proposed explanation fails. It does **not** show that skips made the neighbours worse |
| Better | Worse | Unchanged: conflicts with the penalty results; investigate before recommending anything |
| Worse | Better | Unchanged: conflicts with the penalty results; investigate before recommending anything |

The practical question, whether these are better or worse candidates at the same rank, survives. Only the credit to skips is lost. The other registered rules stand: no sign is claimed from "practically the same" or "inconclusive", or if the earlier T0 gives the opposite verdict, and both sources must agree before the penalty results are called explained.

- **Second 2b comparison: no verdict, from either version.** The sensitivity version passes its balance check only because its ranks ignore the skip week's completions. Those completions raise the controls' real ranks at T0, so the controls start with an advantage, which tilts the result towards "worse". The primary version leans the same way: its matched controls rank slightly higher (rank difference +0.108 SD for recommended skips, +0.105 for organic). Both are reported with intervals only.
- **Verdicts come only from 2a and 2b, primary matching, tracks with a score above zero.** The 2a and 2b sensitivity results are reported with intervals and no verdict.
- **Coverage, shown beside each result:** the share of all sampled tracks left after removing zero-score and unmatched ones, at the primary T0:

| Analysis | Recommended | Organic |
|---|---|---|
| 2a | 76% | 61% |
| 2b | 65% | 45% |
| 2b vs completed neighbours | 20% | 10% |

- **Zero-score tracks in 2a and 2b:** rates and intervals are shown beside the main result, as secondary and without a verdict.
- **Locked caliper:** stored matches include controls out to 0.3 SD, but 2a and 2b are locked at 0.2. Fingerprints would still agree if the outcome code forgot to filter. A test covers this, and the notebook must reproduce notebook 12's track, user and matched counts at the locked caliper before computing outcomes.
- **Outcome window:** organic plays completed (50% or more) from T0 up to, but not including, T0 + 30 days.
- **Bootstrap:** resample users 2,000 times (seed 0). In each resample, recompute both mean rates over users, then take their ratio and gap; the 95% CI is the 2.5th to 97.5th percentile. Users with no returns stay in. If a resample has a control rate of zero, the ratio interval is undefined and the verdict is "inconclusive". If returns are rare, "inconclusive" is a real possibility.

### E07 Q2 Notebook 13: Gate Failed, Matches Re-Locked (No Outcome Computed)
**Result (`notebooks/13_e07_q2_outcomes.ipynb`, code as committed in `5db1361`):** 17 of the 18 fingerprints differed from notebook 12's, so the notebook stopped before loading any outcome and saved its matches.

- **What agreed:** all 18 sets have the same row, track and user counts and matched shares as notebook 12, and identical balance at printed precision (three decimals). All verdicts on balance are unchanged.
- **Likely cause:** the one logged in advance: last-digit differences in the profile (order of additions, or a different processor) swapping near-tied ranks. This was not confirmed, and since notebook 12's matches were not saved, how many controls changed is unknown.
- **Fallback followed as logged:** notebook 13 was itself a re-run of the matching with the same code and calipers, its matches are saved, and the balance agrees. **These files are now the lock and replace notebook 12's fingerprints.** Calipers, limits and reading rules are unchanged. The check was not loosened and the matching will not be re-run again.
- **Where the files are:** the output of the Kaggle run of notebook 13, with a local copy in `build/e07_q2_matches/` (not committed). Notebook 14 must find the SHA-256 and fingerprint below for all 18 files before loading outcomes. It uses the outcome code and rules already logged.

| Set | Fingerprint | SHA-256 of the file |
|---|---|---|
| primary, 2a, recommended | `f3f9501c333632d7` | `c5b6cf4aacac73a82ab5d7e61304580537cbe8d5b55aea5f8b23908ff757aa73` |
| primary, 2b, recommended | `0baafec849358b59` | `297f343ad4034ca240856e6b290203fdbd08a60e00c7469f5c48016f490a192e` |
| primary, 2b vs completed neighbours, recommended | `713315f52de0f166` | `273d64f6c4df0f472cd653ac14d362470a9303dfb5ef7c4e05e0530769836dae` |
| primary, 2a, organic | `abc1108e642a9c95` | `d59e7c7797b8a1f8ffbb118257e5caaf663c93581b03d1414b25a097534f26a0` |
| primary, 2b, organic | `bb6c35a3368d2316` | `5546ce45b8b5e5db3b830e2e21a29178ca9962d8784557b3f33226f3fbc58127` |
| primary, 2b vs completed neighbours, organic | `215d5469f5063fbb` | `52b26a8c3604aa1e8aa3bef56feffac613105504e647c583fa09586a457e7c47` |
| sensitivity, 2a, recommended | `d6f560a9c087a717` | `b593879457aabdfa51668ba4aada6dcaf3cfaa0eab70afab1a57df940e766006` |
| sensitivity, 2b, recommended | `6cfbe6564fbb730d` | `34d912bbbe2d28b886a7ca1c712c3272fb10bd4a6a0dfbc17faea7c000ec8e84` |
| sensitivity, 2b vs completed neighbours, recommended | `1060ae5a14a8bbc1` | `08523c3c8adec99b19b10ed82e749a9e6784146edb2ff9928df844aec30ca401` |
| sensitivity, 2a, organic | `5089071f5396aedc` | `cac8dbc267e444442b9960852de8fb9a22f26de4e73297559045da664ed44e76` |
| sensitivity, 2b, organic | `7280792932e3c25d` | `27e87bb8e328df7ee08b3162bc705186dbf7a52786e48339975d72b707df6dbd` |
| sensitivity, 2b vs completed neighbours, organic | `bb50aea9675b623b` | `d4dd679930b8e4a8883ae6b04259cc1fab0f890404f371080797bf285f29d794` |
| earlier, 2a, recommended | `3dc45606b22e7177` | `df7b54909904c6cafc1165bf0b1a667c8a0324bf40fdf63d3e14a42a13f1b2a5` |
| earlier, 2b, recommended | `ccd157b7569169d2` | `7fc691de3c2ba82d64be0021bb7ebddd30cd9bca22003464bc0b8b579d512c49` |
| earlier, 2b vs completed neighbours, recommended | `ad27320f95b8de33` | `d839c24fa1ff16f2bde704d5550926610f2298031d203c1e73fdef40ebc6b1af` |
| earlier, 2a, organic | `5269be07450bf6ec` | `e52fc4582cc2238a9f2b0b36bf4ea35d5dffdfd6e5ef77a0004dcc7b39e65bb1` |
| earlier, 2b, organic | `e6ac8963bd1bb8e5` | `13f9f24c22982f07f33e1ea82f8e69e2c9fe76523e20fef9755972d8ab25baeb` |
| earlier, 2b vs completed neighbours, organic | `b50260dfa02c5800` | `b060afdf9c61bf0d674c6fdeb15a9fb830495770b63e33ca1e416d327e1b94ae` |

### E07 Q2 Results (`notebooks/14_e07_q2_outcomes_locked.ipynb`) — **ALL FOUR VERDICTS: BETTER**

**Checks:** the original check **failed**: 17 of 18 fingerprints differed from notebook 12's, for a likely but unconfirmed reason. These results use notebook 13's saved matches, locked before any outcome under the logged fallback. Against that lock the gate passed (all 18 files match the locked hashes and fingerprints). 100% of 2a tracks were skipped by their user in the week before T0, at both dates and for both sources. Track and user counts equal the locked ones.

**What the outcome means:** no track in these comparisons had been completed before T0, and all 2b tracks and all controls were unheard. For those it is a *first* organic completion, so a discovery, not a return. Only 2a tracks had been heard before.

**Main results** (organic completion within 30 days; tracks with a score above zero; caliper 0.2 SD):

| Analysis | Skips | T0 | Tracks | Controls | Ratio [95% CI] | Gap [95% CI] | Coverage | Verdict |
|---|---|---|---|---|---|---|---|---|
| **2a** | Recommended | **Primary** | 2.136% | 0.719% | **2.970 [2.794, 3.157]** | +1.417pp [+1.323, +1.511] | 76% | **Better** |
| 2a | Recommended | Earlier | 2.578% | 0.625% | 4.125 [3.842, 4.401] | +1.953pp [+1.831, +2.077] | 77% | Better |
| **2a** | Organic | **Primary** | 7.294% | 1.709% | **4.269 [4.055, 4.503]** | +5.585pp [+5.360, +5.824] | 61% | **Better** |
| 2a | Organic | Earlier | 8.059% | 1.539% | 5.238 [4.942, 5.550] | +6.520pp [+6.268, +6.784] | 62% | Better |
| **2b** | Recommended | **Primary** | 0.426% | 0.327% | **1.302 [1.244, 1.360]** | +0.099pp [+0.081, +0.116] | 65% | **Better** |
| 2b | Recommended | Earlier | 0.385% | 0.286% | 1.346 [1.275, 1.422] | +0.099pp [+0.080, +0.119] | 65% | Better |
| **2b** | Organic | **Primary** | 0.771% | 0.475% | **1.623 [1.543, 1.709]** | +0.296pp [+0.262, +0.331] | 45% | **Better** |
| 2b | Organic | Earlier | 0.695% | 0.420% | 1.654 [1.553, 1.754] | +0.275pp [+0.239, +0.311] | 45% | Better |

**No verdict (primary T0 unless stated):**

| Analysis | Skips | Version | Tracks | Controls | Ratio [95% CI] | Coverage |
|---|---|---|---|---|---|---|
| 2a | Recommended | Zero-score | 1.188% | 0.063% | 18.717 [15.216, 23.542] | 21% |
| 2a | Organic | Zero-score | 3.859% | 0.058% | 66.511 [52.459, 83.870] | 34% |
| 2b | Recommended | Zero-score | 0.082% | 0.031% | 2.670 [2.156, 3.314] | 28% |
| 2b | Organic | Zero-score | 0.134% | 0.029% | 4.665 [3.770, 5.750] | 48% |
| 2a | Recommended | Sensitivity | 2.198% | 0.644% | 3.412 [3.211, 3.640] | 69% |
| 2a | Organic | Sensitivity | 7.950% | 1.232% | 6.453 [6.075, 6.854] | 46% |
| 2b | Recommended | Sensitivity | 0.467% | 0.307% | 1.519 [1.452, 1.594] | 62% |
| 2b | Organic | Sensitivity | 0.898% | 0.414% | 2.168 [2.050, 2.292] | 41% |
| Second 2b | Recommended | Primary (failed balance) | 0.431% | 0.373% | 1.156 [1.056, 1.260] | 20% |
| Second 2b | Organic | Primary (failed balance) | 0.658% | 0.575% | 1.145 [1.009, 1.293] | 10% |
| Second 2b | Recommended | Earlier T0 (failed balance) | 0.413% | 0.330% | 1.251 [1.125, 1.391] | 21% |
| Second 2b | Organic | Earlier T0 (failed balance) | 0.637% | 0.479% | 1.330 [1.166, 1.517] | 9% |
| Second 2b | Recommended | Sensitivity | 0.315% | 0.376% | 0.837 [0.777, 0.900] | 47% |
| Second 2b | Organic | Sensitivity | 0.440% | 0.535% | 0.823 [0.755, 0.897] | 27% |

- **Zero-score tracks point the same way** as the verdicts, at both dates. Their ratios are large because almost none of their controls are completed (0.03–0.06%), so the gaps are the better guide.
- **Expectations:** 2b was expected to be "practically the same". **That was wrong.** There was no prediction for 2a.
- **Size of 2a:** large, but only the direction is stable. The recommended ratio is 2.97 at one date and 4.13 at the other, and the intervals do not overlap (nor do the organic ones). "3 times" is not a general figure.
- **Size of 2b:** clear but small in absolute terms: about 1 extra discovery per 1,000 neighbours for recommended skips and 3 per 1,000 for organic ones.
- **Second 2b comparison:** its two versions point in opposite directions, so whether being near a *skip* differs from being near a *completed play* stays open. No verdict, as logged. Notebook 14's note that both versions lean "towards worse" describes the bias expected beforehand, not these results.

**Reading (the "Better + Better" row logged before any outcome):** tracks near skips are better candidates than others at the same rank. That could explain why pushing them down hurts, whether or not the skip is the reason. Both sources agree, so by the registered rule the proposed explanation now has support. It does **not** show that skips are weak positives.

**Limits**
- **2b may not hold where the penalty matters.** It averages up to 50 random neighbours per user and source, at any rank, while Recall@20 depends only on the top of the list. Nothing here shows the advantage exists there.
- **A simpler rival explanation for 2b:** the ranking uses a 1-day half-life, so it largely forgets older listening. Skipped tracks may just point to the user's longer-term taste, with the skip itself adding nothing.
- **2a compares heard with never heard.** A skipped track has reached this user through a feed, search or playlist, and the controls have not. That exposure, or whatever led to it, may account for much of the gap. For organic skips the user or their own library probably chose the track.
- **2b's controls exclude neighbours of every skip that week**, so they may also be further from everything the user was playing. The second comparison was meant to separate this and could not.
- The recommender may have gone on serving some of these tracks, and it uses information we cannot match on. These are associations at equal model rank, not effects of skipping.
- The main 2b result for organic skips covers 45% of the sampled neighbours.

### E07 Q1, Q2 and the Penalty Results Together (Replaces "E07 So Far")
- **Order:** completed tracks are returned to more than skipped ones at the same familiarity (Q1), and skipped ones are completed later more often than matched never-heard ones (2a). The two rates are measured differently, so only the direction is comparable.
- **Discovery (E06a):** penalties push down tracks near skips, which are better candidates than others at the same rank (2b). This is a possible reason for the small losses seen, not a tested one, and it has not been shown near the top of the list.
- **Ordering played tracks (metric test):** the penalty did not help there either. 2b does not explain that result, because both groups in that test had been played.
- **What can be said now:** penalising tracks near recent skips did not help. Those tracks are slightly more likely to be discovered than others the model ranks equally, which may be why. We cannot say the skip is the reason. The advice not to penalise rests mainly on the E06a test; Q2 offers a possible reason. Whether to *add* score was not tested.

### E07 Q2 Rank Split — **EXPLORATORY** (Pinned Before Its Code or Run; Chosen After Seeing Q2's Results)
**Question:** does 2b's advantage hold near the top of the list, where a penalty can change Recall?
- **Data:** the locked 2b matches, both sources and both dates, 0.2 SD, tracks with a score above zero. Nothing is re-matched.
- **Rank:** the matching rank (by raw `ItemKNN` score among the user's never-completed modelled tracks), recomputed with the same code because the files do not store it. Bins use the rank of the 2b track, not its controls: **1–100, 101–1,000, deeper than 1,000**.
- **Check on the recomputed ranks:** every stored distance must be at least the recomputed rank gap in SD units, within rounding, for at least 99.9% of matched pairs. Otherwise stop. Last-digit differences can move a few ranks.
- **Estimate:** as in Q2 (controls → tracks → users, 2,000 user resamples, seed 0), over users with a matched track in the bin.
- **Reading, primary T0, rank 1–100:** CI entirely above 1 → the advantage is present near the top, so Q2 remains a possible reason for the penalty result. CI including 1 and entirely below 1.10 → it largely disappears, and Q2 does not explain the penalty result. CI entirely below 1 → it reverses, same conclusion. Anything else → too uncertain to say. If the two sources or dates differ, say so and conclude nothing general.
- **Limits:** no verdict on Q2 changes. The bins are not the final ranking: E06a also applied D2 offsets, and rank 100 is still far from the top 20. Bins hold different users, so differences between bins are descriptive.

**Added on 2026-12-15 before any output was seen; the first launch of notebook 15 was abandoned a few minutes in.** It would have reported results by rank without showing whether the matches in each bin are complete or fair. Q2's balance check covered all ranks together, and near neighbours are hardest to find at ranks 1–100: in a synthetic check only 42–62% of those tracks were matched. Kaggle's command line cannot cancel a run, so the first version may finish there; its output will not be read.
- **Per-bin balance, printed before any outcome:** share matched, and the rank and listener imbalance, for each bin, source and date. They are defined as in Q2, including its SDs over the whole group of interest. Controls whose recomputed rank is missing are left out of the balance figures and counted.
- **Rule (Q2's limits):** at least 50% matched and both imbalances below 0.1. If a bin misses only on the matched share, its result is described as covering matched tracks only. If either imbalance is too large, no conclusion is drawn for that bin, whatever its ratio.
- **Ranks are saved** to files with listener counts, before the rank check, so later checks need no refit.
- **If the 99.9% rank check fails:** it may be harmless rounding (with simulated last-digit changes, 99.94–100% of pairs passed, a thin margin). Find the cause first, and log any change before looking at outcomes. The limit is not loosened on the spot.
- **Small advantages at ranks 1–100 (added while the second launch was running, before any output was seen):** a bin can pass the 0.1 SD limit and still be unbalanced enough to push the ratio above 1. For example, if the SD of log rank is about 2, a gap of 0.08 SD puts the controls about 17% deeper in the list.
  - If the ratio is only slightly above 1, report the rank and listener gaps beside it, with the rank gap also as a percentage: `exp(|SMD| × SD of log rank) − 1`, from the saved ranks.
  - The gaps favour the 2b tracks when the rank difference (track minus control) is negative, so the controls sit deeper, or when the listener difference is positive.
  - If gaps in that direction could plausibly account for the advantage, the result is called **uncertain**, even if the CI is entirely above 1.
- **Which run to read:** both launches share a name on Kaggle. The right one says "This is the second launch" and prints lines starting with `BALANCE`.

### E07 Q2 Rank Split Results (`notebooks/15_e07_q2_rank_split.ipynb`) — **EXPLORATORY: NO GENERAL CONCLUSION NEAR THE TOP OF THE LIST**

**Checks:** this is the second launch. All 18 match files pass the gate (notebook 13's matches, locked after the original fingerprint check failed). 100% of matched pairs pass the rank check for both sources and dates, every stored distance is reproduced, and no ranks are lost.

**Balance at ranks 1–100:** too few tracks are matched, but the matches are within the limits, so these results cover **matched tracks only**. The other two bins pass everywhere (81–99.5% matched).

| Skips | T0 | Matched | SMD rank | Controls deeper by | SMD listeners | Tracks' extra listeners |
|---|---|---|---|---|---|---|
| Recommended | Primary | 35.5% | −0.041 | 7.5% | +0.012 | 2.7% |
| Recommended | Earlier | 34.6% | −0.042 | 7.6% | +0.013 | 2.9% |
| Organic | Primary | 26.3% | −0.050 | 9.8% | +0.011 | 2.7% |
| Organic | Earlier | 26.3% | −0.051 | 10.0% | +0.012 | 2.9% |

**Ratio of discovery rates, 2b tracks to controls [95% CI]:**

| Skips | T0 | Ranks 1–100 | 101–1,000 | Deeper |
|---|---|---|---|---|
| Recommended | **Primary** | **0.979 [0.805, 1.180]** | 1.413 [1.310, 1.525] | 1.360 [1.273, 1.448] |
| Recommended | Earlier | 1.017 [0.812, 1.262] | 1.267 [1.162, 1.377] | 1.406 [1.308, 1.512] |
| Organic | **Primary** | **1.249 [1.079, 1.438]** | 1.660 [1.541, 1.786] | 1.693 [1.572, 1.815] |
| Organic | Earlier | 1.299 [1.105, 1.551] | 1.544 [1.415, 1.685] | 2.007 [1.842, 2.169] |

**Reading by the logged rules, ranks 1–100, primary T0:**
- **Recommended skips: too uncertain to say.** The point estimate is about 1, but the interval reaches 1.18, so an advantage as large as 10% is not ruled out. This is not evidence that the advantage disappears.
- **Organic skips: an advantage among matched tracks, with a thin margin.** Both gaps favour the 2b tracks. A rough estimate made after seeing the results: discovery among controls falls from 2.13% at ranks 1–100 to 0.81% at 101–1,000, which suggests controls 9.8% deeper would lose about 4–5% of their rate. Adding the listener gap, the two might account for 5–8% of the 25%, not most of it. They would bring the lower end of the interval (1.079) close to 1.
- **The two sources give different readings, so nothing general is concluded.** The dates agree within each source. Whether the sources truly differ was not tested.

**Limits**
- About two thirds to three quarters of the tracks at ranks 1–100 have no match, and those are the ones nearest the top: the median rank is about 62 for matched tracks and 34 for unmatched ones. Only 7–11% of tracks at ranks 1–20 are matched. **This says almost nothing about the top 20**, where Recall@20 is decided.
- The ranks leave out E06a's D2 offsets, and bins hold different users.

**Conclusion:** the 2b advantage is clear below rank 100 for both sources and dates. Near the top it is unresolved. Q2 therefore remains a *possible* reason why the penalties did not help, and is neither confirmed nor ruled out. No Q2 verdict changes, and the advice not to penalise still rests on the E06a test. This closes E07; Q3 and Q4 stay parked.

---

## E08 · Loved Discoveries — **PRE-REGISTERED (Step 1; Written Before Its Run)**

**North star: listeners finding music they love, and smaller artists being heard.** New work has to serve this. E07 closes with notebook 15; its Q3 and Q4 are parked.

### What Counts
- **Loved discovery (main goal):** a user's first *organic* completion of a new artist, followed by organic completions of that artist on **at least 2 later days** within 30 days. Any of the artist's tracks counts.
  - *New artist:* no completed play by this user before the date. Artists the user had only skipped still count as new, so skips can be tested later. "New" means new in the log.
  - *Later days:* 24-hour bins counted from the discovery (bins 1–29), because Yambda's clock has an undisclosed origin.
  - *Why artist level:* the goal is finding artists. Returning to the same *track* is reported as a stricter secondary measure.
- **Smaller artist:** outside the most-heard artists that together hold **80% of completed plays** in the 28 days before the date. Size is the number of distinct listeners in this sample. It is relative, not a measure of real-world fame.
- **Later winning rule:** a model wins only if it improves loved discoveries without lowering those from smaller artists. If several qualify, the one that does most for smaller artists is chosen.

### Dates
Outcomes need 14 days of discoveries plus 30 days of follow-up, so dates sit 44 days apart and one date's outcomes end where the next begins.

| Date | Seconds | Use |
|---|---|---|
| Training | 14,595,200 | Labels for a ranking model |
| Validation | 18,396,800 | Choosing between models |
| Final | 22,198,400 | **Not read in step 1** |

E04–E07 already used the last part of this log for these users, so the final test also needs fresh users from Yambda-5B. The two use the same user ID range, so the 500M users are probably included; they must be left out.

### Step 1: Count First (Notebook 16, No Models)
Yambda-500M, all users with at least 30 days of history. It reports:
1. Loved discoveries and users with at least one, at 1, 2 and 3+ later days, by artist and by track.
2. Whether the artist could have been recommended, judged by their best track: modelled (5+ users completed it), audio only, no audio, or not in the log yet. The same for the track the discovery started with. "In the log" means any listen event before the date, including a 0% play, since that shows the track existed.
3. Whether tracks below the five-listener limit belong to smaller artists or are deep cuts by bigger ones, and how many have audio embeddings.
4. How many artists the feed had already played to the user.
5. How often discoveries of smaller and larger artists become loved (descriptive).

**Decision 1, the definition.** Validation date, artist level. The final test should be able to find a Recall gain of **10%** for all artists and **20%** for smaller ones. By the planning formula that takes about **117,600** and **29,400** fresh users *with a target*. Dividing by the share of users who have one gives the number of fresh users to score. A definition passes if that is at most **900,000**, about all that Yambda-5B can offer (13,100 and 3,300 users with a target in the 500M data). If the starting definition fails, use the first of these that passes:
1. 2+ later days, 80% rule (the starting definition)
2. 2+ later days, 50% rule (a wider group of "smaller" artists)
3. 1+ later day, 80% rule
4. 1+ later day, 50% rule

If none passes, smaller artists are reported without a verdict.

**The definition is not loosened to save compute.** If it passes but needs more than 300,000 fresh users, the larger test is kept. Before any model is built, a separate check must show that Kaggle can score that many. If it cannot, the order above is applied again with the number it can. Scoring fresh users does not mean training on them: models are fitted on the 500M data and applied to each new user's history. Yambda-5B is sorted by user and can be read in slices (about 33 GB of needed columns), so this looks feasible but is untested.

The formula assumes 1% Recall, one target per user, 80% power, and that 1.5% of users change between models. It is for planning only, and smaller artists may well have lower Recall.

**Decision 2, audio.** If for at least **10%** of smaller artists' loved discoveries the *artist* is audio only, sound-based retrieval is built first. That means none of the artist's tracks is modelled, but at least one logged before the date has an embedding. An artist with any modelled track can already be recommended, whichever track the user started with. Otherwise audio is only a ranking feature.

*The 10%, 20% and 80/50% cutoffs are judgement calls fixed here in advance.*

**What to expect:** the five-listener limit leaves out about 81% of tracks, but only about 13% of past never-completed discoveries (notebook 06), and lowering it to one listener recovers under 4 points. The obstacle may therefore be small overall. Whether it is larger for smaller artists is what step 1 finds out.

### Carried Into Later Steps
- **Candidates are new artists only, for every model.** In E06a, hiding already-heard tracks raised new-artist Recall@20 from 0.0117 to 0.0141, as high as `TorchALS` (0.0139). Without this rule, a model can look better at discovery just by having more free slots.
- **Audio candidates come from tracks logged before the date.** The embeddings file also contains tracks with no plays by then; using those would leak the future.
- **Audio search starts from several of a user's tracks or clusters**, not one average, and is compared with `ItemKNN` and `TorchALS`.
- **A simple "boost smaller artists" baseline** must be beaten, so a gain cannot come from shifting scores alone.
- **Two skip shuffles:** shuffling skip details within a user tests what *kind* of skip matters; shuffling which tracks were skipped tests whether the skip matters at all.
- **Validation is weaker than the final test.** With about a ninth as many users as the largest possible final test, it can only detect gains about three times as large.

### Limits
- **The log undervalues smaller artists.** It shows only what people had a chance to hear, and an organic play may follow an earlier feed play.
- **No listening test is possible on Yambda.** Tracks have no names or playable audio. That would need another dataset with open audio, and is not part of this plan.
- One platform. These counts describe Yandex Music's active users.

### E08 Step 1 Results (`notebooks/16_e08_loved_discovery_counts.ipynb`) — **LOVED DISCOVERIES ARE COMMON ENOUGH; AUDIO IS A FEATURE, NOT A STEP**

**Run:** code `f3abb5fd5bf1`, no errors, final date not read. About 464,000 modelled tracks at the validation date, in line with notebook 12's 473,639 a week later.

| | Training | Validation |
|---|---|---|
| Eligible users | 69,456 | 74,719 |
| New-artist discoveries | 401,204 | 423,638 |
| Loved (2+ later days) | 70,675 (17.6%) | 79,310 (18.7%) |
| Users with one | 20,447 | 22,184 |
| Loved, smaller artists | 20,250 | 23,240 |
| Users with one | 9,913 | 10,658 |

**Decision 1: the starting definition passes.** Loved = 2+ later days; smaller = outside the artists holding 80% of plays (under 723 listeners at the validation date). The final test needs about **530,000** fresh users for all artists and 276,000 for smaller ones, within the 900,000 limit. That is more than 300,000, so by the logged rule the larger test is kept and **Kaggle must be shown to handle it before any model is built**.

**Decision 2: audio is a ranking feature only.** Audio was the only way to reach the artist for **7.3%** of smaller artists' loved discoveries (6.9% at the training date), under the 10% bar. For all artists it is 2.2%.

**What else the counts show (validation; the training date agrees)**
- **The five-listener limit hardly hides loved artists.** 97.0% of loved discoveries, and 89.6% of smaller artists', were of artists with at least one modelled track. The work is mainly in ranking.
- **The exception is the very smallest artists.** Where the artist had under 5 recent listeners, only about 13% were reachable without audio, and about 59% through audio alone. They are 10% of smaller artists' loved discoveries.
- **Smaller artists hold 20% of plays but 29% of loved discoveries.**
- **Within the same user, discoveries of smaller artists are loved slightly less often:** 20.4% against 23.4%, a gap of −2.97pp [−3.40, −2.55]. It is similar without feed plays (−2.96pp) and with 90+ days of history (−2.88pp).
- **The feed had played the artist first** in 35.7% of loved discoveries, against 16.5% of all discoveries. This is an association: going back to an artist after a feed play is already a sign of interest.

**Limits**
- **"Smaller" is a broad group.** It covers 99% of artists, yet 61% of its loved discoveries are of artists with 100–722 listeners in this sample. A model could pass the smaller-artist rule by helping only those. *Added after seeing these counts:* later results will also report artists with under 100 listeners (8,951 loved discoveries, 11% of all), without a verdict.
- **Validation on these users is weak.** By the planning formula it can find gains of about 23% for all artists and 33% for smaller ones. Fresh users not needed for the final test could be used for validation instead, if kept separate.
- "New" means new in the log, and the log undervalues artists people had no chance to hear.

**Next:** the feasibility check, then simple baselines ranked on new artists only.

## E08 Step 2 · Can Kaggle Score the Fresh Users? — **PRE-REGISTERED (Written Before Its Run)**

**How it serves the north star:** a fair final test needs listeners nobody has tuned on. This checks that we can use enough of them, and fixes the rules every later model is judged by. It says nothing about how good a model is.

### Fixed From Here On
- **Fresh users** are Yambda-5B users who are not among the 500M users. IDs are shared between the files: three users checked by hand had the same events in both, and the 500M users appear to be every tenth ID. The run checks every ID.
- **Two separate groups:** about 60% (540,000) for the **final test** and 40% (360,000) for **validation**. A hash of the user ID with a fixed seed decides (`fresh.is_final`), so it does not follow ID order or spacing, and a test pins it. Final-test users' plays are not used until the one final test.
- **Models are fitted on the 500M users only.** Fresh users are scored from their own plays before the date. `ItemKNN` does this directly. `TorchALS` first solves each user's factors with the item factors held fixed (`TorchALS.fold_in`).
- **"Smaller artist" is defined by the 500M users only**, with the step 1 rule (80% of plays in the previous 28 days). The rule and population are fixed, but the sizes are recalculated at each date, since artists grow and shrink. Every user scored at a date gets the same list of smaller artists.
- **A recommendation list is 20 different new artists.** An artist is ranked by their best-scoring track, so one album cannot fill several places. "New" is as in step 1: no completed play by this user before the date. Main measure: artist-level Recall@20 on loved discoveries.
- A model that cannot fill 20 places leaves them empty; the fallback is chosen openly with the baselines.

By the planning formula, validation could find gains of about 12% for all artists and 17% for smaller ones. The final test could find about 10% and 14%.

### The Check (Notebook 17)
It uses the validation date and no plays from that date on, so it computes no outcomes. It finds every user in both files, fits `ItemKNN` and `TorchALS` on the 500M users with the E04b settings (half-lives of 1 and 7 days), then reads and scores fresh validation users in 20 evenly spaced slices out of 200.

Before downloading anything, it rehearses scoring on made-up data of the same size, because this code had only run on a CPU. It stops if the GPU and CPU lists differ.

**Go if all of these hold:**
1. All 500M users are in the 5B file with the same number of rows, and 20 randomly picked users have identical records.
2. The final-test group has at least 530,112 users.
3. The projected final test takes at most **9 hours** in one session, including downloads and both fits. The projection uses the slowest slice.
4. Peak memory is at most 24 GB RAM and 14 GB on the GPU.
5. Every list holds only new, different artists.
6. `TorchALS` lists for up to 500 fresh users agree at least 99% with the exact solution.

**If it fails:**
- *1:* stop. Fresh users cannot be separated safely by ID.
- *2 to 4:* work out how many users fit, then apply step 1's definition order again with that number.
- *5 or 6:* a bug or too few solver steps. Fix it, log it and rerun.

**First launch stopped early (code `7f0f352ce5d5`), before any model was fitted.** The GPU rehearsal passed, and all 100,000 users were found with matching row counts. Then Polars refused the 5B file, which has more rows (4.79 billion) than it can open (2³² − 1). The file is now read by user range with PyArrow. The rules and limits above are unchanged.

*The time, memory and 99% limits are judgement calls fixed here in advance.* Later models, such as a ranking model with audio, need their own timing.

### E08 Step 2 Results (`notebooks/17_e08_fresh_user_feasibility.ipynb`) — **GO ON ALL SIX CHECKS**

**Run:** second launch, code `f2f19ee68adc`, about 32 minutes, no errors.

| Check | Result | Limit |
|---|---|---|
| 500M users found in the 5B file | 100,000 of 100,000, same row counts; 20 of 20 full records identical | all |
| Final-test users | 540,054 (validation: 359,946) | at least 530,112 |
| Projected final test | 1.1 hours | 9 hours |
| Peak memory | 5.9 GB RAM, 4.7 GB GPU | 24 and 14 GB |
| Lists hold only new, different artists | yes, for 27,132 users and both models | all |
| `TorchALS` lists match the exact solution | 100.00% of artists, 500 users | 99% |

- **The definition and the final test size from step 1 stand.** The 500M users are exactly the IDs that are multiples of ten, so the split by hash was needed.
- **Fresh users look like the 500M users in the one way checked here:** about 75% of those read had at least 30 days of history, as in step 1.
- **About 1.7% of users got fewer than 20 artists**, so a fallback is needed.
- The projection covers these two baselines at the validation date. Fits at the final date will take somewhat longer, because there is more history, and later models need their own timing.

**What this means for the winning rule.** By the planning formula, the final test's 95% interval for smaller artists will be about ±10% of their Recall (validation: ±12%). "Without lowering smaller artists" can therefore only be shown down to a drop of about that size. The baseline plan has to fix an allowed margin before its run.

## E08 Step 3 · Simple Baselines — **PRE-REGISTERED (Written Before Its Run)**

**How it serves the north star:** it shows how well simple methods already connect listeners with artists they come to love, and what it costs listeners to give smaller artists more room. Nothing here is a new model.

**Question:** which simple method finds the most loved discoveries, and how does that change when smaller artists are guaranteed places?

### Setup (Notebook 18)
- **Users:** the 359,946 fresh validation users, with at least 30 days of history. This is the first time their outcomes are read. Final-test users are dropped as they are read.
- **Definitions, date and smaller-artist rule:** as in steps 1 and 2. Validation date 18,396,800; smaller means under 723 listeners. The run first checks that it reproduces step 1's counts on the 500M users.
- **Candidates:** the same for every method: artists with at least one modelled track (about 51,500). Loved artists outside that set count as misses for everyone.
- **Lists:** 20 different artists the user has not completed. Every method's empty places are filled with the most popular artists the user does not know. How often that happens is reported.
- **Main measure:** Recall@20 = loved discoveries in the list / loved discoveries (at most 20), averaged over users with at least one. For smaller artists, only their loved discoveries and the users who have one are counted. The pooled figure is reported beside it.

| Method | Details |
|---|---|
| Popular artists | Most listeners among the 500M users in the previous 28 days |
| Artists they've sampled | Artists the user started (1–49%) but never completed, recommended or organic, latest start first |
| `ItemKNN` | Half-life of 1, 7 and 30 days. E04b chose 1 day for finding new *tracks* over 14 days, which may be too short here |
| `TorchALS` | Half-life of 7 and 30 days, average of seeds 0, 1 and 2. Other settings from E04b |

**Guaranteed places:** each list gets at least 5, 10, 15 or 20 smaller artists. The model's best smaller artists replace its lowest-ranked larger ones. This is used instead of adding a bonus to scores because `TorchALS` scores can be negative and `ItemKNN` scores are very uneven, so one bonus would mean different things in each.

### Decisions
1. **Model to beat:** the `ItemKNN` or `TorchALS` version with the highest Recall for all artists. **Stop rule:** if it does not beat both simple methods (95% interval of the paired difference above zero), no learned model is built until we understand why.
2. **Boosted reference:** the largest guarantee (5, 10, 15 or 20) whose loss for all artists is shown to be under 5% (lower end of the relative interval above −5%). There may be none. A later model that claims to help smaller artists must also find more of their loved discoveries than this reference.
3. **Margin for smaller artists, M:** 5% or 10%. Take the relative interval for smaller artists between the best `ItemKNN` and the best `TorchALS`, and scale its half-width to the final test's size. M is **5%** if that is at most 3.5%, otherwise **10%**. At 3.5%, a model with no true effect would pass a 5% margin about 80% of the time.

### The Winning Rule for Later Models (Fixed Here)
On the final-test users, against the model to beat:
1. **All artists:** Recall rises, with the 95% interval above zero.
2. **Smaller artists:** the relative interval rules out a drop larger than M, **and** does not lie entirely below zero. The second part stops a small but clear loss from passing.

The estimate is always reported, pass or fail.

### Also Reported, Without a Verdict
Artists with under 100 listeners; the share of places each group gets; how many different artists are shown; results per seed; the guaranteed-places curve for the other models.

### Limits
- **A list can only be scored on what people found anyway.** Artists they would have loved but never came across count as misses, which probably hurts smaller artists most.
- Comparisons between methods are fair under the same log, but the recommender behind that log shaped what people found.
- Picking the best of five models on these users slightly flatters it. The final test uses different users.
- Places given to each group are measured for users with a loved discovery, not all users.

### E08 Step 3 Results (`notebooks/18_e08_simple_baselines.ipynb`) — **STOP RULE TRIGGERED: THE BEST MODEL DOES NOT BEAT "ARTISTS THEY'VE SAMPLED"**

**Run:** code `444be31cc22b`, 79 minutes, no errors. It reproduced step 1's counts exactly. Of 268,508 eligible fresh users, 79,914 (29.8%) had a loved discovery, against 29.7% in step 1. 97.2% of loved discoveries were of candidate artists.

| Recall@20, per-user mean [95% CI] | All artists | Smaller artists | Pooled, all | Places for smaller |
|---|---|---|---|---|
| Popular artists | 7.26% [7.11, 7.39] | 0.00% | 6.60% | 0.0% |
| **Artists they've sampled** | **9.25%** [9.10, 9.42] | **6.04%** [5.81, 6.26] | 7.98% | 31.6% |
| `ItemKNN` 1 day | 6.11% [5.99, 6.24] | 1.97% [1.84, 2.09] | 5.86% | 20.1% |
| `ItemKNN` 7 days | 6.31% [6.19, 6.44] | 1.76% [1.65, 1.88] | 5.97% | 16.2% |
| `ItemKNN` 30 days | 5.81% [5.70, 5.92] | 1.47% [1.36, 1.58] | 5.53% | 13.7% |
| **`TorchALS` 7 days** | **9.19%** [9.06, 9.36] | 0.63% [0.57, 0.69] | **8.35%** | 5.2% |
| `TorchALS` 30 days | 8.65% [8.52, 8.81] | 0.81% [0.74, 0.88] | 7.83% | 7.3% |

**Decision 1: stop.** The model to beat is `TorchALS` 7 days. It beats popular artists by +1.93pp [+1.75, +2.11] but not sampled artists: −0.06pp [−0.26, +0.14]. By the logged rule, **no learned model is built until we understand why.** The pooled figures put `TorchALS` ahead (8.35% against 7.98%), so it does relatively better for users with many loved discoveries. The per-user figure leads.

**Decision 2: no boosted reference.** Guaranteeing even 5 places costs `TorchALS` 11.3% [10.7, 11.9] of Recall for all artists. All 20 places would bring smaller artists to 6.26%, about what sampled artists reach (6.04%), but at a loss of 81% for all artists.

**Decision 3: M = 10%** by the logged formula. The formula worked badly here: the two models differ almost threefold on smaller artists, which inflates the relative interval (half-width 28%). It says little about the precision of later comparisons.

**What this shows**
- **Going back to what people have sampled is a strong simple method.** It matches the best model overall and finds almost ten times the share of smaller artists' loved discoveries.
- **`TorchALS` does well largely on bigger artists.** It shows about 6,800 different artists, against 42,000 for sampled artists.
- **`ItemKNN` is worse than popular artists overall,** at every half-life.

**Not yet known**
- In step 1, about 20% of loved discoveries were of artists the user had already started. Sampled artists can only find those, apart from its popular fallback. `TorchALS` may be finding mostly different ones. The run did not split them.
- This does not show that skipping leads to love, or that showing these artists again would help. The user, or the feed, had already picked them.

**A weakness in the winning rule, found after seeing these results.** It compares smaller artists against the model to beat, and `TorchALS` finds almost none of theirs (0.63%), so that bar is too easy to pass. Before any learned model, the rule should also be applied against sampled artists. This would be a stricter rule, not a looser one.

**Next:** a diagnostic that splits loved discoveries into artists the user had already sampled and artists they had never started.

## E08 Step 3b · Why Do Sampled Artists Match the Best Model? — **PRE-REGISTERED (Written Before Its Run)**

**How it serves the north star:** "finding music they love" may be two different problems. Knowing which one each method solves tells us what is worth building, and which one helps smaller artists.

**This diagnostic was designed after seeing step 3's results, on the same validation users.** It explains those results; it does not confirm them independently. Only the final test can do that.

### The Split
Every loved discovery is one of two kinds, using only plays before the date:
- **Second chance:** the user had started the artist (1–49%) but never completed a track. About 20% in step 1, and 13% for smaller artists.
- **First meeting:** the user had never started the artist. A 0% play still counts as never started.

**Expectation:** sampled artists find about half of second chances and almost no first meetings, while `TorchALS` finds mostly first meetings.

### Setup (Notebook 19)
Same users, date, candidates, lists and fallback as step 3. The run stops if it does not reproduce step 3's counts and main results. Methods: popular artists, sampled artists, `TorchALS` 7 days (three seeds), and `ItemKNN` 1 and 7 days.

**Mixes:** the first 5, 10 or 15 places go to the user's most recently sampled artists, and the rest to `TorchALS` 7 days without repeats. Places a user's sampled artists cannot fill go to `TorchALS`.

### Decisions
1. **Does the standard model find first meetings?** Yes if `TorchALS` 7 days beats popular artists on first meetings, all artists (95% interval of the paired difference above zero).
2. **Is there a better simple method?** A mix qualifies if it beats both `TorchALS` 7 days and sampled artists for all artists. Three mixes are tried, so 98.3% intervals are used. The qualifying mix with the highest Recall becomes the **model to beat**.

**The stop rule is lifted only if both answers are yes.** That would mean step 3's tie came from two methods solving different problems. If 1 is no, first meetings need a better simple method before any learned model. If only 2 is no, the model to beat stays `TorchALS` and the hold stays.

### The Winning Rule, Made Stricter
This replaces step 3's rule for later models. On the final-test users:
1. **All artists:** beats the model to beat, with the 95% interval above zero.
2. **Smaller artists:** passes step 3's two-part check (no drop larger than M = 10%, and no clear drop) against the model to beat **and against sampled artists**.
3. **Always reported:** Recall for second chances and first meetings separately. A gain from second chances alone must not be described as better discovery of unheard artists.

The change was made after seeing that `TorchALS` finds only 0.63% of smaller artists' loved discoveries, which made the old check too easy. It can only make passing harder.

### Described, Without a Verdict
- `ItemKNN` against `TorchALS` on first meetings, for all, smaller and under-100-listener artists.
- **Which sampled artists become loved:** the rate by time since the latest start (under 1 day, 1–3, 3–7, 7–30, 30+ days) and whether that start came from the feed or was organic. This covers all eligible users. If most second chances were started in the last few days, the list mainly catches people who are already exploring an artist. If many are older, it is closer to bringing artists back.
- How much the two lists overlap.

### Limits
- The rates are associations. They do not show that suggesting an artist again would make someone love them.
- A mix's gain may come entirely from second chances, which is why both kinds are reported.

**Kept for later, not tested here:** both models score tracks and take an artist's best one. That may waste `ItemKNN`'s neighbours on tracks by the same artist, and favour artists with many tracks in `TorchALS`. Models fitted on artists directly would test this.

The run also saves one row per loved discovery (which lists contained it), so later questions need no new run. The file stays out of the repository.

### E08 Step 3b Results (`notebooks/19_e08_second_chance_diagnostic.ipynb`) — **TWO DIFFERENT PROBLEMS; A SIMPLE MIX BEATS BOTH LISTS; HOLD LIFTED**

**Run:** code `88479662bc65`, 66 minutes, no errors. Step 3's counts and main results were reproduced.

Second chances are 20.2% of loved discoveries (12.7% for smaller artists, 9.4% under 100 listeners). The rest are first meetings.

| Recall@20, per-user mean | All artists | Second chances | First meetings | Smaller artists | Smaller, first meetings |
|---|---|---|---|---|---|
| Popular artists | 7.26% | 12.16% | 5.69% | 0.00% | 0.00% |
| Artists they've sampled | 9.25% | 38.58% | 0.54% | **6.04%** | 0.00% |
| `TorchALS` 7 days | 9.19% | 18.45% | **6.57%** | 0.63% | 0.49% |
| `ItemKNN` 1 day | 6.11% | 11.09% | 4.66% | 1.97% | **1.66%** |
| Mix 5+15 | 11.66% | 32.79% | 5.41% | 3.83% | 0.35% |
| **Mix 10+10** | **11.68%** | 36.97% | 4.16% | 4.85% | 0.22% |
| Mix 15+5 | 10.99% | 38.98% | 2.67% | 5.57% | 0.12% |

**Decision 1: yes.** `TorchALS` beats popular artists on first meetings by +0.88pp [+0.69, +1.04] (+15%). The lead is clear but modest.

**Decision 2: yes.** All three mixes beat both lists. The model to beat is now **Mix 10+10**: 10 sampled artists, then `TorchALS` 7 days. It gains +2.50pp [+2.31, +2.67] on `TorchALS` (+27%) and +2.44pp [+2.28, +2.61] on sampled artists (+26%), with 98.3% intervals.

**Stop rule: lifted.** The tie in step 3 came from two methods that mostly find different things: only 1.65% of loved discoveries were in both lists. The expectation was partly wrong: `TorchALS` also finds second chances (42% of its hits), and sampled artists found 39% of them, not half.

**What the mix does and does not do**
- **Its whole gain is in second chances.** On first meetings it is clearly worse than `TorchALS` (−2.41pp, −37%). It is not better at finding unheard artists.
- **It does not pass the smaller-artist check itself:** 19.7% [17.7, 21.7] below sampled artists. Mix 15+5 is closest, at 7.8% [6.4, 9.3] below. A later model must do better overall than Mix 10+10 **and** about match sampled artists (6.04%) on smaller ones. No simple method does both.

**Which sampled artists are loved (descriptive, all eligible users)**
- Users had sampled 141 candidate artists on average. Only 0.15% of these became loved discoveries in the two-week window.
- The rate falls quickly with time: for organic starts, from 3.41% under a day before the date to 0.10% after 30 days.
- At the same age, organic starts became loved 1.4 to 3.0 times as often as feed starts (pooled).
- **The list mainly catches recent exploration.** It finds 76% of second chances last started under 7 days before the date and 20% of older ones, yet older ones are 70% of all second chances.

**Added after the run, from the saved file (exploratory):** Mix 10+10 and Mix 5+15 are tied for all artists (+0.02pp [−0.07, +0.11]). The logged rule picks 10+10, which is also better for smaller artists. 5+15 is better for first meetings.

**The largest gap for the north star: first meetings with smaller artists.** They are 25% of all loved discoveries and 87% of smaller artists'. The best method finds 1.66% of them.

**Limits:** same users as step 3, so this explains that result and does not confirm it. The rates are associations: users may have been on their way back to these artists anyway.

**Next:** a better simple method for first meetings, starting with models fitted on artists instead of tracks. Then a ranking model that combines the sources.

## E08 Step 4 · Do Artist-Level Models Find More First Meetings? — **PRE-REGISTERED (Written Before Its Run)**

**How it serves the north star:** first meetings with smaller artists are a quarter of all loved discoveries, and the best method so far finds 1.66% of them. This tests a cheap improvement, and whether better ranking alone could close the gap.

**Why artists instead of tracks:** the goal is finding artists, but both models learn from tracks and take an artist's best one. That may waste `ItemKNN`'s neighbours on the same artist's tracks, and give artists with many tracks more chances in `TorchALS`.

### Setup (Notebook 20)
- **Same** validation users, date, definitions and fallback as steps 3 and 3b. The run stops if it does not reproduce their counts and main results.
- **Artist models:** fitted on the 500M users' completed plays per artist, over all of the artist's tracks.
- **Candidates are now artists completed by at least 5 users over all their tracks.** This contains the earlier set (at least one track with 5 users) and some smaller artists that set left out. The sampled list and track models stay as they were.

| Model | Versions |
|---|---|
| Artist ALS | Half-life 7, 30 or 90 days; regularisation 10 or 50; three seeds. 128 factors and alpha 5, as in the track model |
| Artist KNN | Half-life 1, 7, 30 or 90 days; 100 neighbours |
| For comparison | Track ALS (7 days, three seeds), Track KNN (1 day), popular artists, sampled artists |

The best version of each artist model is the one with the highest Recall@20 on **first meetings, all artists**. Results for smaller artists are shown for every version.

### Decisions
Two artist models are tested, so intervals are 97.5% ones.
1. **Do artist models find more first meetings?** Yes for a model that beats Track ALS on first meetings, all artists.
2. **Model to beat:** each artist model replaces Track ALS in the mix of 10 sampled artists and 10 from the model. If a new mix beats Mix 10+10 for all artists, it becomes the model to beat. If both do, the one with the higher Recall is chosen.
3. **Ranking problem or candidate problem?** Take the first 500 artists from Track ALS, the best Artist ALS and the best Artist KNN together. If they hold **at least 50%** of first meetings with **smaller artists** (per-user mean), the ranking model comes next and audio is only a feature. If not, audio is tested as a source of candidates first.

Step 1 made audio a feature only, because few loved artists were out of reach of the models. Decision 3 asks something different: whether the models place those artists anywhere near the top. *The 50% is a judgement call fixed here.* With these candidates, a ranking model could never find more than that share.

### Described, Without a Verdict
- The share of first meetings in each model's first 20, 100, 200 and 500, for all, smaller and under-100-listener artists.
- **The union at equal size.** Three lists of 500 hold up to 1,500 artists, so a gain over one list of 500 could come from size alone. A union of 167 each is shown beside it, and the union without each model.
- Artist models against Track KNN on smaller artists.
- How many missed first meetings are by artists with audio that was logged before the date: the most that audio could add.

### Limits
- Versions are chosen and compared on the same validation users, which slightly flatters the winner.
- A half-life of 90 days is the longest tried. If it wins, the best value may be longer.
- The union uses one seed of each ALS model.
- This does not test audio itself, or second chances.

The run again saves one row per loved discovery, outside the repository.

### E08 Step 4 Results (`notebooks/20_e08_artist_level_models.ipynb`) — **SMALL GAIN FOR BIGGER ARTISTS ONLY; SMALLER ARTISTS ARE A CANDIDATE PROBLEM, SO AUDIO IS TESTED NEXT**

**Run:** code `f5fc546a1b19`, 102 minutes, no errors. Earlier counts and the five main results were reproduced. Candidates grew from 51,472 to 60,801 artists.

| Recall@20, per-user mean | First meetings, all | First meetings, smaller | First meetings, under 100 | Both kinds, all | Both kinds, smaller |
|---|---|---|---|---|---|
| Track ALS | 6.57% | 0.49% | 0.03% | 9.19% | 0.63% |
| **Artist ALS** (7 days, reg 50) | **6.81%** | 0.39% | 0.00% | 10.04% | 0.54% |
| Track KNN | 4.66% | **1.66%** | **0.89%** | 6.11% | 1.97% |
| Artist KNN (1 day) | 5.16% | 1.06% | 0.48% | 7.06% | 1.37% |
| Mix with Track ALS (old bar) | 4.16% | 0.22% | 0.02% | 11.68% | 4.85% |
| **Mix with Artist ALS (new bar)** | 4.16% | 0.14% | 0.00% | **12.04%** | 4.77% |

**Decision 1: yes for Artist ALS, but the gain is small.** +0.24pp [+0.09, +0.40] on first meetings (+3.7%). For smaller artists it is worse than Track ALS: −0.10pp [−0.18, −0.02]. Artist KNN is worse than Track ALS overall (−1.41pp).

**Decision 2: the model to beat is now the mix with Artist ALS**, 10 sampled artists and 10 from the model: 12.04%, against 11.68% for the old mix (+0.36pp [+0.23, +0.48], +3.0%). First meetings are unchanged (4.16%), so the gain again comes from second chances. Smaller artists lose slightly (−0.08pp, −1.7%).

**Decision 3: a candidate problem for smaller artists.** The three models' first 500 hold **24.8%** [24.4, 25.2] of first meetings with smaller artists, well under the 50% line. By the logged rule, **audio is tested as a source of candidates before any ranking model.**

| First meetings held, per-user mean | All | Smaller | Under 100 |
|---|---|---|---|
| Artist ALS, first 500 | 50.1% | 16.4% | 1.4% |
| Track KNN, first 500 | 34.8% | 15.9% | 7.5% |
| Union of three, 500 each | 59.7% | 24.8% | 6.9% |
| Union of three, 167 each | 38.8% | 9.8% | 2.7% |
| Never candidates | 2.8% | 8.8% | 22.8% |

("Never candidates" is the share of loved discoveries, pooled.)

**What this shows**
- **The expected benefit for smaller artists did not appear.** Artist KNN finds fewer of them than Track KNN (−36% on first meetings), so neighbours wasted on the same artist were not the main problem.
- **The union's advantage is mostly size.** At about 500 artists in total, it holds less than Artist ALS alone.
- **Audio has room to help, but this is only a ceiling.** Of the smaller-artist first meetings the union missed, 93% are by artists with audio logged before the date. That says the artist could be scored, not that audio would rank them well.
- The best Artist ALS version sits at the edge of what was tried (shortest half-life, strongest regularisation), so it may not be the best possible.

**A simpler explanation to test beside audio (added after seeing these results):** bigger artists fill most of each model's first 500. Asking the same models for their first 500 *smaller* artists might recover many of these without audio. Audio has to beat that, at the same list size, to be worth adding.

**Limits:** versions were chosen on the same users they are compared on. One seed of each ALS model is used in the second table.

**Next:** audio against the models' own best smaller artists, as sources of candidates.

## E08 Step 5 · Can Audio Find Smaller Artists the Models Miss? — **PRE-REGISTERED (Written Before Its Run)**

**How it serves the north star:** first meetings with smaller artists are a quarter of all loved discoveries, and three models' first 500 together hold only a quarter of them. A ranking model cannot recommend an artist it is never given.

**This step is only about candidates:** which 500 smaller artists should a ranking model get to choose from? It does not change the model to beat.

### Setup (Notebook 21)
- **Users and targets:** fresh validation users with at least one first meeting with a smaller artist, and only those discoveries (69,815; the run checks this). Date and definitions as before.
- **Lists:** exactly 500 smaller artists the user has not completed. Short lists are topped up with the most popular smaller artists.
- **Measure:** the share of a user's first meetings with smaller artists that are in the list, averaged over users.
- **Choose on one half, decide on the other.** Validation users are split in two by a hash. Every choice below is made on the first half; both decisions use only the second.

**Without audio (9 lists):** popular smaller artists; Track ALS, Artist ALS, Artist KNN and Track KNN, each asked only for smaller artists; and Track KNN taking turns with each of the other four. Track KNN is in every pair because it was the strongest for the smallest artists in step 4. Model settings are the best from steps 3 and 4, with one seed.

**Audio (4 versions):** a listener is their 10 most played recent tracks (30-day half-life), one per artist. An artist's score is their best match to any of them.

| Choice | Versions | Why |
|---|---|---|
| What stands for an artist | The average of their tracks, or their 5 most completed tracks | Using every track would give an artist with 200 tracks 200 chances to match |
| Correction for sounds close to everything | Off, or on | Some sounds are near neighbours of nearly everyone and can crowd out the rest |

- **Audio may suggest any smaller artist with audio logged before the date,** including those with fewer than 5 listeners that the models cannot suggest. Only tracks logged by then are used, for artists and favourites.
- **With audio:** the best list without audio gives 100 or 250 of its 500 places to audio. Places audio cannot fill go back to that list. The best of the eight versions is chosen.

### Decisions (Second Half)
1. **Is a separate list of smaller artists worth having?** Yes if the chosen list without audio holds more than Artist ALS's first 500 over all artists (95% interval above zero).
2. **Does audio become a source of candidates?** Only if the list with audio holds **at least 10% more** (relative estimate) than the one without, at the same size, with the 95% interval above zero. Adding audio costs a large extra file and more work in every later step, so a tiny gain is not enough.

**A gain only for artists under 100 listeners does not change decision 2.** It would be reported, and would need its own plan. *The 10% is a judgement call fixed here.*

**What follows:** the ranking model comes next either way, using the sources that pass. Step 4's 50% line is not applied again: instead, the share of first meetings its candidates hold is stated as the most it could find.

### Described, Without a Verdict
- Results for artists with 100–722 listeners, under 100, and those the models cannot suggest.
- How many different artists each list shows, and how much the 100 most shown take up.
- The candidates a ranking model would have, with 500, 1,000 and 2,000 smaller artists.
- Audio search time per user.

### Limits
- The embeddings were made by others from the sound alone; a poor result would be about this way of using them, not audio in general.
- "In the list" is not "recommended". Being among 500 candidates is only the first step.
- The second half of validation users was already part of steps 3 and 4, which shaped this design. Only the final-test users are fully untouched.

### E08 Step 5 Results (`notebooks/21_e08_audio_candidates.ipynb`) — **ASKING THE MODEL FOR SMALLER ARTISTS MORE THAN DOUBLES WHAT IT HOLDS; AUDIO DOES NOT PASS**

**Run:** code `fcb1391284dd`, 84 minutes, no errors. All 69,815 first meetings with smaller artists (34,197 users) and step 4's Artist ALS figure were reproduced.

**Chosen on the first half of users:** Artist ALS asked only for smaller artists (38.7%), ahead of Track KNN with Artist ALS (36.6%) and Track ALS (36.3%). Best audio version: 5 most completed tracks, no correction, 100 of the 500 places.

| Share of first meetings held by 500 artists, second half [95% CI] | Smaller | 100–722 listeners | Under 100 | Models cannot suggest |
|---|---|---|---|---|
| Artist ALS, all artists | 16.2% [15.7, 16.7] | 25.3% | 1.4% | 0.0% |
| **Artist ALS, smaller artists only** | **38.1%** [37.4, 38.7] | **56.9%** | 6.5% | 0.0% |
| The same, 100 places to audio | 35.7% [35.0, 36.3] | 52.7% | **7.1%** | 1.5% |
| Audio alone | 7.5% [7.2, 7.9] | 7.7% | 7.1% | 3.8% |

**Decision 1: yes.** A separate list of smaller artists holds +21.8pp [+21.3, +22.4] more than Artist ALS's first 500 over all artists: 2.3 times as much.

**Decision 2: no.** Giving places to audio **lowers** the share held: −2.4pp [−2.7, −2.1], or −6.3%. The rule needed +10%. **Audio is not a source of candidates and stays a ranking feature.** All eight audio versions were below the list without audio in the first half too.

**What this shows**
- **Step 4's gap was mostly about who filled the list.** Artist ALS does know something about smaller artists, but bigger ones took its places.
- **Audio helps a little for the very smallest artists:** +0.6pp [+0.2, +1.0] under 100 listeners (+9.4%), and 1.5% of first meetings with artists the models cannot suggest. By the logged rule this does not change the decision.
- **More places from the same model beat adding audio.** Artist ALS 500 with 1,000 smaller artists holds 49.4% of first meetings with smaller artists; with 500 smaller artists and 500 from audio, 41.4% (descriptive, all validation users).

**The most a ranking model could find** (Artist ALS's first 500, plus its smaller artists):

| Smaller artists added | Smaller | 100–722 | Under 100 |
|---|---|---|---|
| 500 | 38.4% | 57.1% | 6.6% |
| 1,000 | 49.4% | 70.5% | 14.2% |
| 2,000 | 59.9% | 81.0% | 25.3% |

**Still open: artists under 100 listeners.** Lists led by `ItemKNN` models hold about 12% of them at 500 places (first half), nearly twice Artist ALS, so they may be worth adding for this group.

**Limits:** being a candidate is not being recommended. The same 500 in order put only 6.0% of first meetings with smaller artists in their first 20. The audio result is about these embeddings and this way of using them.

**Next:** the ranking model.

## E08 Step 6 · A Ranking Model for New Artists — **PRE-REGISTERED (Written Before Its Run)**

**How it serves the north star:** steps 3–5 found where loved new artists can come from, but no simple method is best both overall and for smaller artists. This step learns which 20 of those candidates to show.

### Setup (Notebook 22)
| Part | Users | Date | Used for |
|---|---|---|---|
| Learn | First half of validation users | 14,595,200 | Training. Its labels end exactly where the validation date begins |
| Choose | The same users | 18,396,800 | One setting: the bonus for smaller artists |
| Judge | Second half of validation users | 18,396,800 | Both decisions |

The halves are those of step 5. Final-test users are not used.

- **Everything is rebuilt for each date** from the 500M users' plays before it: Artist ALS, Artist KNN, artist sizes, the cut-off for smaller artists, and artists' average sound. The training date never uses a model fitted at the validation date.
- **Candidates, up to about 2,200 per user:** Artist ALS's first 500 artists and first 1,000 smaller ones, Artist KNN's first 500 smaller ones, and the 200 most recently sampled. Artist KNN replaces Track KNN: it held as many first meetings with artists under 100 listeners in step 5 (12.1% against 12.2%) and fits 15 times faster.
- **Training rows:** users with a loved discovery; all their loved candidates and 100 random others each. Every user counts equally.
- **Model:** XGBoost, predicting whether a candidate becomes a loved discovery. Settings are fixed, not tuned (depth 6, learning rate 0.05). A tenth of the training users decides when to stop. Scores are the average of 3 seeds.
- **Judging:** every candidate of every user with a loved discovery is scored. Both bars are rebuilt in the same run, which stops if they do not match step 4.

**What the model knows**

| Group | Inputs |
|---|---|
| Basic | Scores and ranks from both models, audio similarity to the user's favourites, the artist's size, growth and organic share, and how much the user listens |
| Other listeners | How often other listeners' plays of the artist are completed |
| When | Whether the user has sampled the artist, and how long ago |
| Details | How they sampled it: organic or not, number of starts, how far they got, starts in the last 7 days, number of tracks |

### The Bonus for Smaller Artists
Bigger artists have more loved discoveries, so a model trained only on those may give smaller ones too few places. One number is therefore added to the scores of smaller artists, from 0, 0.25, 0.5, 0.75, 1, 1.5, 2 and 3.

**Rule (first half):** among bonuses that reach at least the Recall of both sampled artists and the mix for smaller artists, take the one with the highest Recall for all artists. If none does, take the one best for smaller artists.

### Decision 1: Does It Go to the Final Test? (Second Half)
Yes only if it passes everything, the rule fixed in steps 3 and 3b:
1. **All artists:** better than the mix of 10 sampled artists and 10 from Artist ALS (12.04% over all validation users), with the 95% interval above zero.
2. **Smaller artists:** the relative 95% interval rules out a drop larger than 10%, and does not lie entirely below zero, against **both** the mix (4.77%) and sampled artists (6.04%).

If it fails, the final test is not used, and the log says which part failed.

### Decision 2: Do Skips Help? (Second Half, No Bonus)
Four versions have the same settings and differ only in what they know:

| Version | Candidates | Inputs |
|---|---|---|
| Full | All | All |
| Dates only | All | Without *details* |
| Shuffled details | All | Each user's details swapped at random between the artists they sampled, in training and testing |
| No skips | Without those only there because they were sampled | *Basic* only |

- **2a. Does it matter *how* an artist was skipped, beyond when?** Yes if full beats *dates only* by at least 2% for all artists with the 95% interval above zero, **and** beats *shuffled details* with the interval above zero. The shuffled version guards against gains from simply having more inputs.
- **2b. Does knowing what was skipped help in total?** Yes if full beats *no skips* by at least 2% with the interval above zero. This changes candidates and inputs together, and step 3b already showed that second chances are valuable, so a yes is expected. The size is what matters.

*The 2% is a judgement call fixed here.*

### Described, Without a Verdict
- All comparisons separately for first meetings, second chances, smaller artists and those under 100 listeners.
- The share of loved discoveries among the candidates, which is the most any ranking could find.
- How many different artists are shown, and how much the 100 most shown take up.
- Which inputs the model uses most. This does not show what causes a discovery.

### Limits
- The second half of validation users was already part of steps 3–5, which shaped this design. Only the final test is fully untouched.
- *No skips* still knows artist sizes counted from all plays of at least 1%, including other listeners' skips.
- Second chances and first meetings compete for the same 20 places, so a version can gain on one by losing the other.
- The recommender decided what users sampled, so this shows what predicts a discovery, not what causes one.

### E08 Step 6 Results (`notebooks/22_e08_ranking_model.ipynb`) — **THE RANKING MODEL FINDS 45% MORE LOVED DISCOVERIES THAN THE MIX AND PASSES FOR SMALLER ARTISTS; HOW AN ARTIST WAS SKIPPED HELPS**

**Run:** code `633744b32e98`, 67 minutes, no errors, 6.1 GB RAM. Both bars match step 4 (mix 12.08% against 12.04%, sampled artists 9.25%). Trained on 36,526 users; judged on 39,974.

**Chosen on the first half:** a bonus of 0.25 for smaller artists (17.47% for all artists, 6.86% for smaller ones).

| Recall@20, second half [95% CI] | All | Smaller | Under 100 | First meetings | Second chances |
|---|---|---|---|---|---|
| Sampled artists | 9.23% [8.99, 9.47] | 5.98% [5.69, 6.27] | 4.23% | 0.53% | 38.27% |
| Mix (the bar) | 12.04% [11.80, 12.32] | 4.59% [4.33, 4.87] | 3.34% | 4.32% | 38.20% |
| Ranking model, no bonus | 17.41% [17.11, 17.74] | 5.97% [5.67, 6.27] | 3.51% | 10.43% | 39.41% |
| **Ranking model, bonus 0.25** | **17.44%** [17.15, 17.77] | **7.01%** [6.69, 7.34] | 3.92% | 10.42% | 39.51% |

**Decision 1: it goes to the final test.**
- **All artists:** +5.40pp [+5.14, +5.66] over the mix, +44.8% [+42.3, +47.5]. Most of it is first meetings, at 2.4 times the mix's Recall.
- **Smaller artists:** +52.8% [+45.1, +60.4] over the mix and +17.2% [+11.9, +22.7] over sampled artists.

**Decision 2a: how an artist was skipped helps, beyond when.** Full beats *dates only* by +7.4% [+6.5, +8.4] and *shuffled details* by +7.1% [+6.1, +8.1]; the rule needed +2%. For smaller artists it is +34.5% [+29.4, +39.9]. Almost all of it is in choosing second chances (+12.9%); first meetings barely change (+0.6% [−0.3, +1.6]).

**Decision 2b: knowing what was skipped helps in total.** Full beats *no skips* by +20.4% [+18.9, +22.0], and for smaller artists by 2.7 times. The price is fewer first meetings (−8.6% [−9.8, −7.5]), because second chances take some of the 20 places.

**Checked because the gain is large (on synthetic data, after the run):** deleting every play from each date on and rebuilding gives identical models, inputs and candidates. There is no sign of a leak.

**Cautions**
- **Lists are more alike.** The 100 most shown artists take 50% of places, against 20% for the mix, and 27,906 different artists are shown against 36,606 (all validation users). Smaller artists get 14% of places against 17%, though more of those places become loved discoveries.
- **Artists under 100 listeners:** better than the mix (+17.3%), but not shown to match sampled artists (−7.4% [−14.3, +0.3]). This was not part of the rule.
- The candidates hold 69.1% of loved discoveries (first half), so ranking still has room to improve.
- *Details* describe what a listener did under this recommender. They predict discoveries; they are not shown to cause them.

**The bonus is a choice of values (exploratory, second half, looked at after the decisions)**

| Bonus | All | Against the mix | Smaller | Against sampled artists | Under 100 |
|---|---|---|---|---|---|
| 0.25 (chosen) | 17.44% | +44.8% | 7.01% | +17.2% | 3.92% |
| 0.5 | 17.36% | +44.1% | 7.96% | +33.2% | 4.26% |
| **1** | 16.90% | +40.4% | 10.03% | +67.8% | 4.79% |
| 2 | 14.30% | +18.7% | 12.98% | +117.2% | 5.58% |
| 3 | 10.45% | −13.2% | 14.58% | +143.9% | 5.87% |

A bonus of 1 loses 3.1% [2.5, 3.8] for all artists against 0.25, and gains 43.2% [39.5, 46.9] for smaller ones. **This step's selection rule also departed from step 1's**, which says that if several models qualify, the one that does most for smaller artists is chosen. Step 6 chose the best for all artists instead, and that difference was not pointed out when its plan was written. The bonus for the final test has to be settled in that test's plan, before it runs.

**Next:** the plan for the one final test, on the 540,054 untouched users.

## E08 Step 7 · The Final Test — **PRE-REGISTERED (Written Before Its Run)**

**How it serves the north star:** it asks, once and on listeners and a date nothing has used, whether the ranking model helps people find music they love while smaller artists are heard more.

### Setup (Notebook 23)
| Part | Users | Date | Outcomes |
|---|---|---|---|
| Learn | All 359,946 validation users | 18,396,800 | End exactly where the test date begins |
| **Test** | **540,054 final-test users**, set aside in step 2 | **22,198,400** | The last 44 days of the log |

- **Same method as step 6:** candidates, inputs, model settings, seeds and training rows are unchanged. The model is trained again, at the later date and on both halves of validation users.
- **Everything known at the test date is rebuilt** from the 500M users' plays before it. Their later plays are removed before anything is fitted.
- **Scored:** every final-test user with at least 30 days of history and at least one loved discovery. Recall@20, averaged over users, with 95% intervals from resampling users.

### One Change From Step 6: the Bonus Is 1, Not 0.25
**It was picked from step 6's validation results**, after seeing how each bonus trades all artists against smaller ones. Final-test users played no part.
- **Why not 0.25:** it gives smaller artists 14% of places, less than the mix's 17%, and may leave artists under 100 listeners behind sampled artists.
- **Why 1:** in validation it lost 3.1% for all artists and gained 43.2% for smaller ones. Smaller artists got 30% of places, about their 29% share of loved discoveries in step 1.
- **Why not 2:** it lost 18% for all artists and fell behind the mix on second chances. Step 1's rule, "the one that does most for smaller artists", would lean this way; **1 is a deliberate compromise between the two goals, and a choice of values.**

### Decision 1: Does the Ranking Model Win?
Yes only if it passes everything, the rule fixed in steps 3 and 3b:
1. **All artists:** better than the mix of 10 sampled artists and 10 from Artist ALS, with the 95% interval above zero.
2. **Smaller artists:** the relative 95% interval rules out a drop larger than 10%, and does not lie entirely below zero, against **both** the mix and sampled artists.

### Decision 2: Do Skips Help? (No Bonus)
The four versions and rules of step 6, to check whether its findings hold for new listeners at a new date:
- **2a. How an artist was skipped, beyond when:** full beats *dates only* by at least 2% for all artists with the interval above zero, **and** beats *shuffled details* with the interval above zero.
- **2b. Knowing what was skipped, in total:** full beats *no skips* by at least 2% with the interval above zero.

### Reported, Without a Verdict
- **How alike the lists are:** how many different artists are shown, and the share of places held by the 100 most shown (validation: 50% with a bonus of 0.25, 20% for the mix).
- **Artists under 100 listeners,** against sampled artists and the mix.
- First meetings and second chances, separately and for smaller artists.
- Popular artists, Artist ALS alone, and the bonus of 0.25.
- The share of loved discoveries among the candidates.

### One Look
- **The test runs once, and no setting changes after it,** whatever the result. A failure is logged as a failure.
- Nothing about how well any list does is printed until every list is built and saved. An error in the analysis can then be fixed without running the test again.
- If the run stops for a technical reason before that point, it may be restarted with the same method, and the log will say so.

### Limits
- One platform, and one 44-day period. The test says nothing about other services or years.
- The log shows what people did under Yandex's own recommender. Being shown these lists could lead to different choices; only a live test could tell.
- "Smaller" is relative to this sample, not a measure of real-world fame.
- Artist ALS is fitted with one seed; the ranking model averages 3.

### E08 Step 7 Results (`notebooks/23_e08_final_test.ipynb`) — **THE RANKING MODEL WINS: 38% MORE LOVED DISCOVERIES THAN THE MIX, AND 2.5 TIMES AS MANY BY SMALLER ARTISTS**

**Run:** code `633744b32e98`, 110 minutes, one run, no errors, nothing changed afterwards. Training data matched notebooks 18–22 exactly. **Tested on 140,891 users with 513,962 loved discoveries**, out of 438,955 with enough history. Smaller = under 798 listeners at the test date.

| Recall@20 [95% CI] | All | Smaller | Under 100 | First meetings | Second chances |
|---|---|---|---|---|---|
| Popular artists | 6.11% [6.01, 6.21] | 0.00% | 0.00% | 4.63% | 11.07% |
| Sampled artists | 8.09% [7.98, 8.22] | 5.11% [4.98, 5.26] | 3.58% | 0.44% | 36.50% |
| Artist ALS | 9.72% [9.60, 9.84] | 0.64% [0.59, 0.69] | 0.01% | 6.52% | 21.78% |
| Mix (the bar) | 11.19% [11.06, 11.32] | 4.20% [4.08, 4.33] | 2.82% | 4.02% | **37.72%** |
| **Ranking model, bonus 1** | **15.43%** [15.28, 15.58] | **10.61%** [10.41, 10.83] | **4.37%** | **9.50%** | 35.49% |
| Bonus 0.25 (described only) | 15.99% [15.84, 16.13] | 7.69% [7.52, 7.87] | 3.48% | 9.84% | 36.87% |

**Decision 1: the ranking model wins.**
- **All artists:** +4.24pp [+4.11, +4.38] over the mix, +37.9% [+36.4, +39.3].
- **Smaller artists:** +152.8% [+146.0, +159.5] over the mix and +107.5% [+102.7, +112.9] over sampled artists.

**Decision 2a: how an artist was skipped helps, beyond when.** Full beats *dates only* by +6.3% [+5.7, +6.8] and *shuffled details* by +5.8% [+5.2, +6.3]. As in step 6, the gain is in second chances (+11.2% [+10.3, +12.0]); first meetings do not change (+0.4% [−0.1, +0.9]).

**Decision 2b: knowing what was skipped helps in total.** Full beats *no skips* by +21.0% [+20.0, +21.8], and by +72.8% [+68.6, +77.3] for smaller artists. First meetings are 6.8% [6.1, 7.5] lower, because second chances take some of the places.

**How validation compares**

| | Step 6 (validation) | Final test |
|---|---|---|
| Ranking model, bonus 1, against the mix | +40.4% | +37.9% |
| Smaller artists, against sampled artists | +67.8% | +107.5% |
| How it was skipped, against dates only | +7.4% | +6.3% |
| The same, smaller artists | +34.5% | +17.3% |
| Skips in total | +20.4% | +21.0% |

All four findings hold. Skip details help smaller artists about half as much as validation suggested.

**Reported without a verdict**
- **Second chances are slightly worse than the mix:** −5.9% [−6.8, −5.0]. The mix always gives sampled artists 10 places; the model uses some of them for first meetings, where it finds 2.4 times as many.
- **Artists under 100 listeners:** +22.2% [+17.5, +27.7] over sampled artists and +55.2% over the mix. Still low: 4.37%, and only 25.2% of these discoveries are among the candidates.
- **Lists are more alike than the mix's:** the 100 most shown artists take 39% of places, against 20% (45% with a bonus of 0.25). 40,213 different artists are shown, against 44,773.
- **Smaller artists get 34% of places,** against 18% in the mix. They make up 33% of loved discoveries.
- The bonus of 1 costs 3.5% [3.1, 3.9] for all artists against 0.25 and gains 38.0% [36.4, 39.6] for smaller ones, close to what validation suggested.
- The candidates hold 70.4% of loved discoveries.

**What can be claimed:** on one platform, for new listeners in a later period, a ranking model that uses several sources and knows how artists were skipped finds more new artists people come back to by choice than simple methods do, and smaller artists gain most.

**What cannot:** that showing these lists would cause more discoveries (only a live test could tell), that it beats Yandex's own recommender (not compared), or that it holds on other services.

**The final-test users are now used.** Any later idea needs other data for a fresh test.
