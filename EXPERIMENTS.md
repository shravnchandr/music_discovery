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
  2. **Interaction granularity matters:** `0%` plays carry `< 0.5×` the explicit dislike rate of `1–49%` skips for familiarity `0`, `1–2`, and `3–9` (ratios `0.445–0.488`, close to the `0.5` cutoff; did not hold at `10+`, ratio `0.77`, CI incl. 0), and dislikes on unseen rec skips rise from `0–5s` (`1.76%`) to a plateau from `15s+` (`3.21–3.42%`).
  3. **Same-day (`<1d`) repeat penalty on feeds (Test D)** AND **cross-artist acoustic continuity (`−0.19` to `−0.30 SD`, Test 3)** are both real, though standardized audio continuity is modest.
- **Not established / died:**
  1. **Rec-vs-organic exposure asymmetry (Test 1):** **Not established.** Even splitting by `first_play_is_organic`, feed-started tracks migrate into organic play (which is ~12pp shallower) over plays 2–6; comparing within current context is needed before claiming faster feed satiation.
  2. **7-day completion satiation (Test 2):** Falsified under the pre-registered control (explaining E02's dip via skip-counting and the `>7d` gap). Within `gap <= 7d`, `4+` completions in a week selects tracks the user is actively enjoying right now (consistent with stable preference), which is not evidence of a momentum dynamic and does not rule out satiation in general.
  3. **Acoustic shift separating context skips from taste skips on long-term return (E02 Test B2):** Null.
  4. **Nostalgia bounce after long dormancy (E01/E02 Test D):** Null (organic plays cool slightly at 30–60d+; rec plays plateau after ~1 week).

---

## E04 · Phase 2 Temporal Benchmark & Classic Baselines (`04_temporal_benchmark.ipynb`) — **PRE-REGISTERED (AMENDED BEFORE RESULTS)**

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

*(Results pending Kaggle execution.)*

---

## E05 · Behavioral Skip-Aware Modeling on Yambda-50M — **PRE-REGISTERED HYPOTHESIS (PRIOR TO E04 RESULTS)**

**Research question (directly testing E02–E03 survivors):** Does incorporating disentangled skip & interaction signals—(1) `1–49%` skips weighted by **dwell time (`0–5s` vs `15s+`)** and **familiarity**, (2) `0%` plays kept distinct from `1–49%` skips, and (3) `is_organic` source—improve **Track A (Never-Completed Organic Discovery) Recall@20 & NDCG@20** over:
1. **Completion-only (`>=50%`) baselines** (E04 tuned `ALS` / `ItemKNN`, and GPU `SASRec`), AND
2. **Uniform-skip baselines** (all `<50%` plays treated identically as uniform negatives without dwell/familiarity/`0%` distinction)?

**Pre-registered GO criteria for E05:**
- On `test_sp` (hyperparameters tuned strictly on `val_sp`, averaged over 3 seeds), the disentangled behavioral model significantly beats **both** the completion-only baseline and the uniform-skip baseline on Track A Recall@20 (`paired_user_ci` 95% CI excluding 0), without degrading exposure-conditioned skip rate among played recommendations.
