# E08 · Loved discoveries

[Back to the experiment log](../../EXPERIMENTS.md), which has the standard setup and a summary of every result.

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

---

## E08 Step 8 · Is the Lead for Smaller Artists More Than the Boost? — **EXPLORATORY** (Written Before Its Run, but After Seeing Steps 6 and 7)

**Why.** In the final test the ranking model gave smaller artists a fixed bonus, and the mix had no preference for them. So the 2.5 times compares a list built to favour smaller artists with one that was not. Without the bonus the model found 58% more by smaller artists (6.65% against 4.20%). A fairer opponent is a simple mix that also favours them.

**This serves the north star** by showing how much the model adds over the simplest way to give smaller artists more places. If a simple mix does as well, that is the better advice.

### Setup (Notebook 24)
- **Users:** step 6's validation users and date. The mix is **chosen on the first half and judged on the second**, as in step 6. The final-test users are not used.
- **Mixes:** the first *s* places go to the latest sampled artists, the next *q* to a model asked only for smaller artists, and the rest to Artist ALS over all artists. *s* is 0, 5, 10 or 15 and *q* is 0, 2, 4, 6, 8, 10, 15 or 20, with *s* + *q* at most 20. The smaller-artist model is Artist ALS (7 days), Artist KNN (1 day), or the two in turn. *s* = 10 with *q* = 0 is the old mix.
- **The ranking model:** bonus of 1, with its lists from step 6 (the saved file of notebook 22's run). Nothing is trained again.

### The Two Comparisons
1. **Same places (the main one).** In step 6, 30% of the model's places went to smaller artists on the first half. Of the mixes that give them 27–33%, take the one with the highest Recall for smaller artists on the first half. If none is in that range, take the nearest.
2. **Best for smaller artists.** The mix with the highest Recall for smaller artists on the first half, whatever it costs elsewhere.

**How it will be read,** on the second half with 95% intervals:
- If the model beats the *same places* mix for smaller artists **and** for all artists, its lead is not only the bonus. The size of that lead is the fair figure to quote next to the 2.5 times.
- If it does not beat it for smaller artists, the 2.5 times comes from favouring them, and the README and article must say so.
- If the second mix finds more by smaller artists than the model, report that with what it costs for all artists.

**Expected:** reserved places close part of the gap, and the model still leads on both.

### Limits
- Exploratory: the question came after the results, and these users have been used in steps 3 to 6. The bonus of 1 was chosen after seeing all validation users, which slightly favours the model.
- It shows nothing new about the final-test users.

### E08 Step 8 Results (`notebooks/24_e08_fairer_mix.ipynb`) — **EXPLORATORY: THE LEAD IS NOT ONLY THE BONUS, BUT IT IS SMALLER AGAINST A MIX THAT ALSO FAVOURS SMALLER ARTISTS**

**Run:** code `633744b32e98`, 29 minutes, no errors. The old mix matched step 6's saved lists on every loved discovery, and the model's figures were reproduced.

| Recall@20, second half [95% CI] | All | Smaller | Under 100 | First meetings, smaller | Places for smaller |
|---|---|---|---|---|---|
| Old mix (10 sampled) | 12.04% [11.79, 12.32] | 4.59% [4.33, 4.87] | 3.34% | 0.16% | 17% |
| **Same places:** 5 sampled, 4 smaller by ALS | 11.43% [11.18, 11.70] | 5.36% [5.06, 5.65] | 2.60% | 1.79% | 28% |
| **Best for smaller:** 5 sampled, 15 smaller by ALS | 6.43% [6.22, 6.64] | 8.80% [8.45, 9.15] | 2.62% | **4.79%** | 83% |
| Ranking model, no bonus | **17.41%** [17.11, 17.74] | 5.97% [5.67, 6.27] | 3.51% | 1.89% | 10% (step 6) |
| **Ranking model, bonus 1** | 16.90% [16.62, 17.22] | **10.03%** [9.65, 10.43] | **4.79%** | 4.14% | 30% (step 6, first half) |

**1. Same places: the model is ahead on both.** +87.2% [+79.0, +96.3] for smaller artists and +47.8% [+45.0, +50.7] for all artists. On these users its lead over the old mix for smaller artists is +118.7%, so a fairer opponent takes away part of it, not most.

**This opponent is on the weak side.** Two better mixes fell just outside the logged range of 27–33%. These are first-half figures, read after the run and without intervals (the model: 9.81% smaller, 16.89% all):

| Mix | Places for smaller | Smaller | Model's lead, smaller | All | Model's lead, all |
|---|---|---|---|---|---|
| 15 sampled, 2 smaller by ALS | 34% | 6.73% | +46% | 10.50% | +61% |
| 10 sampled, 4 smaller by ALS | 36% | 6.90% | +42% | 10.97% | +54% |

**So the fair figure for smaller artists is a range, roughly 40% to 90% more,** and not the logged comparison alone.

**2. Best for smaller artists: the model still finds slightly more.** +14.0% [+9.6, +18.7], while that mix finds far fewer overall (the model's lead for all artists is +162.9%). **The mix wins on one thing:** first meetings with smaller artists, where the model is 13.5% [7.1, 20.0] lower.

**What this shows**
- The bonus explains part of the lead for smaller artists. Choosing well among candidates explains a good part of the rest.
- **The model without its bonus** beats the *same places* mix by +11.4% [+5.8, +17.2] for smaller artists while giving them far fewer places. It may not beat the two stronger mixes: on the first half it scored 5.88%, below both.
- **Reserving places is a useful simple step.** Moving from the old mix to 10 sampled and 4 smaller artists raised Recall for smaller artists from 4.93% to 6.90% on the first half, and lowered it for all artists from 12.11% to 10.97%.
- Artist ALS was a better source of smaller artists than Artist KNN at 20 places in nearly every mix.

**Limits:** exploratory, on validation users already used in steps 3 to 6. The final test's 2.5 times is unchanged, but it compares against a mix with no preference for smaller artists, and should be quoted with that.
