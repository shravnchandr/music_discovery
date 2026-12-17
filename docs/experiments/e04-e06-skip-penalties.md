# E04–E06 · Baselines, audits and skip penalties

[Back to the experiment log](../../EXPERIMENTS.md), which has the standard setup and a summary of every result.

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
  - As a loose **order-of-magnitude reference** (not a Track A Recall@20 benchmark), [docs/literature_review.md](../literature_review.md) records WRMF-NR HR@1 gains of `+2.0–3.9%` relative on MSSD sessions (`0.203 → 0.207–0.211`, Seshadri 2024 / Shashaani 2025) and implicit-ALS confidence-weighting gains of `~3–5%` relative on Deezer Recall@10 (Sguerra et al. 2025)—roughly **1.0–2.8×** our correlated-pair 80%-power MDE.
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
