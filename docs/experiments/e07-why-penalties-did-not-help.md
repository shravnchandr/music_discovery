# E07 · Why the penalties didn't help

[Back to the experiment log](../../EXPERIMENTS.md), which has the standard setup and a summary of every result.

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
- **Code:** `music_discovery.returns` runs E02's own functions unchanged on shards of complete users. The last anchor time comes from the whole truncated log, not from each shard.
- **Gate:** the same code must first reproduce E02 Test A on the 50M users (event and paired-user counts exactly; per-user rates and gaps to the published two decimals). If it does not, the notebook stops before touching the new users.
- **Source difference:** organic minus recommended skip effect as a gap, log ratio and log odds ratio, per familiarity level and for the change from unseen to 10+, over the same users. A difference is claimed only if all three 95% CIs exclude zero in the same direction.
- **Gate correction (before any Notebook 10 run):** the gate above could not have passed, because E02's table came from `prepare_listens` before its sort-order fix (notebook 02 ran code `6189d53`). It now compares with E03's re-run of Test A, which ran the corrected code (`f5a352e`, confirmed by the code hash in its Kaggle script). Paired-user counts must match E03 exactly, and rates and gaps to two decimals. E03 did not save per-cell event counts, so skip and completion totals per source are checked instead (exactly; 34,233,695 events in all): the fix moves tied plays between familiarity levels but cannot change these totals. On a real 368-user sample the Q1 code and `f5a352e` give identical tables. The tolerance is unchanged, and this affects only the check on the 50M users, not Q1's method or pass criteria.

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
The design is as registered. These are the choices it left open. `music_discovery.matching` drops every event from T0 onwards on loading and contains no outcome code; a test confirms that changing later events changes nothing.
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
**Result (`notebooks/13_e07_q2_outcomes.ipynb`, code as committed in `bbe35d4`):** 17 of the 18 fingerprints differed from notebook 12's, so the notebook stopped before loading any outcome and saved its matches.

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
