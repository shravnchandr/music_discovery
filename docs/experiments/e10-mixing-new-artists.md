## E10 · Mixing New Artists With Known Ones — **EXPLORATORY, PLANNED (Written Before Any Code or Run)**

**North star:** listeners finding music they love, and smaller artists being heard. Artists too new for the models to suggest can only be heard if they get places in a list. E09 left open how to give them places: on one score scale with known artists, or a fixed number of places.

**Why this is exploratory.** All 1,000,000 Yambda-5B users have now been used: the 100,000 that models are fitted on, the 359,946 validation users and the 540,054 final-test users. No result here is a fresh test. The plan is still written before the run, and results are judged against it.

### Question
At the same average share of places for new artists, does putting new and known artists on one score scale find more loved discoveries of smaller artists than reserving a fixed number of places for new artists?

### Which Artists Are New
**No artists are hidden.** The new artists are the real ones the models cannot suggest: smaller artists (under 723 listeners) with audio, of whom fewer than 5 of the 500M users completed a track before the date. In E08 step 4, artists none of the three models could suggest held 8.8% of loved discoveries of smaller artists (pooled), and 22.8% of those of artists under 100 listeners.

Hiding a quarter of artists (as in E09) would also hide mid-sized artists the models know well, and mixing could then win only because the models were blinded. Using the real gap avoids that.

**Known artists** are smaller artists that Artist ALS can suggest (5 or more completers).

### Data
- **Listeners:** the fresh validation users and date of E08 steps 3 to 6 and 8, and of E09. Step 7 used the final-test users and is not reused.
- **Known artists** are scored by Artist ALS (128 factors, alpha 5, reg 50, 7-day half-life), fitted on the 500M users with full history.
- **New artists** are scored by sound to taste: E09's chosen two-layer network, refitted to the full-history ALS factors with E09's settings (256 hidden units, all modelled artists, weighted by log(1 + completers)). Its predictions are averaged over 3 seeds and scaled to unit length. An artist's sound is the average of all their tracks logged before the date. **Their plays are never used.**
- Artists a user completed before the date are excluded from every list.
- **Listeners with no modelled plays** have zero ALS factors, so neither method can rank anything for them. They get empty lists under every method, as in E09, and count as zero recall if they have a loved discovery.

### Lists
Each user gets a list of 20 smaller artists. This is a list of smaller artists only, not E08's final list, which held 20 artists of any size.

| Method | New artists | Known artists |
|---|---|---|
| **Known only** (reference) | none | first 20 by ALS |
| **Fixed places** | first *m* by sound to taste | first 20 − *m* by ALS |
| **One scale** | new artist's score = *c* × (user factors · predicted factors). Both sets are ranked together. | |

**The scale *c* is set from scores alone**, never from outcomes: it is the value at which new artists take on average *m*/20 of places, within 0.5 points. The average is over **all eligible validation users** (30 days of history before the date), whether or not they later loved anything, and excluding those with zero factors. Only each user's top 20 scores on each side are needed, so *c* can be found exactly. Users can then get more or fewer new artists than *m*. Three shares are tested: *m* = 1, 2 and 4 (5%, 10%, 20%).

**One scale also moves known places between users.** A single *c* gives fewer new artists to listeners whose best known options score highly, and more to those whose known options are weak. Any gain can therefore come from two sources: new artists that are better matched, or known places moved to listeners where they work better. Both are reported separately (below). A gain from moving known places is still a gain for listeners, but it is not evidence that sound matches new artists better, and the log will say which it is.

### Outcome
Per-user Recall@20 of loved discoveries of smaller artists (new and known together), with user-level bootstrap CIs. The user is the unit.

### Decisions
1. **Primary, at *m* = 2 (10%):** one scale against fixed places, paired within users. **One scale wins** if the relative gain is at least 5% with the interval above zero, and it is not lower (interval below zero) at *m* = 1 or 4. Otherwise fixed places is the simpler choice.
2. **Cost of any new places (described):** fixed places at each *m* against known only: what known hits are lost, and what new hits are gained.

### Reported Without a Verdict
- **The gain split in two:** Recall@20 of loved discoveries of known artists and of new artists, separately, for each method and share. Both use the same denominator as the primary outcome (all of a user's loved discoveries of smaller artists, up to 20).
- **Deeper lists (500 smaller artists),** as in E08's candidate step: fixed places of 25, 50 and 100 for new artists against one scale at the same shares, with *c* set the same way.
- How evenly new places spread: the share of users given none, and the most any user gets.
- Results by size (under 5, 5–99, 100–722 listeners), and organic-first vs feed-first.
- Fixed places with raw audio choosing the new artists, using E09's play-free version: the 5 tracks with the lowest hash of the track ID (seed 20261220), no correction. In E09, raw audio matched sound to taste for artists under 5 listeners, and most new artists here are that small.

### Not in E10
A two-tower model with dropped artist IDs. It would only be worth trying if the better of the two methods above leaves a clear gap, and it would need its own plan.

### Limits
- Reused listeners. New artists under 5 listeners overlap with E09's test artists.
- "New" means too few completions for the models, not newly released.
- One seed for ALS.
- Embeddings from Yandex; exposure through Yandex's recommender. A loved discovery still needs someone to have been shown the artist.
- One platform.

### E10 Results (`notebooks/26_e10_mixing_new_artists.ipynb`) — **EXPLORATORY: NEITHER WAY OF MIXING MAKES SOUND FIND REAL NEW ARTISTS; EACH PLACE GIVEN TO THEM COSTS ABOUT 3% OF LOVED DISCOVERIES OF SMALLER ARTISTS**

**Run:** 37 minutes, one run, no errors. 57,287 known smaller artists and **257,701 new ones** (255,838 of them under 5 listeners). 268,508 eligible users, 1.52% with no modelled plays. **37,258 users with 77,957 loved discoveries of smaller artists: 5.5% of new artists, 94.0% of known ones, 0.5% of neither.**

**Checks.** No known top-20 score was at or below zero, so every share could be reached, and every share was hit exactly. One scale spread new places very unevenly. At 2 places, 75.8% of users got none and 9.5% got half or more of their list.

| Recall@20, 37,258 users [95% CI] | Total | Known part | New part |
|---|---|---|---|
| Known only | 7.52% [7.29, 7.78] | 7.52% | 0 |
| Fixed places, 2 | 6.99% [6.76, 7.23] | 6.98% | 0.00% [0.00, 0.01] |
| **One scale, 2** | **7.32%** [7.10, 7.57] | 7.31% | 0.01% [0.00, 0.01] |
| Fixed places with raw audio, 2 | 7.00% [6.77, 7.25] | 6.98% | 0.02% [0.01, 0.03] |

**Decision 1: one scale does not clear the bar.** At 2 places it is +0.33pp [+0.26, +0.41], **+4.7% [+3.7, +5.8]**, against the 5% needed. It is higher, not lower, at 1 place (+2.3%) and 4 places (+6.5%). So by the plan, fixed places is the simpler choice. **The whole gain is in the known part** (+0.329pp of +0.331pp); the new part differs by +0.002pp [−0.002, +0.008]. One scale does not match new artists better. It gives their places to listeners whose known options score weakly, where taking known places away costs less.

**Decision 2 (described): giving new artists places costs known discoveries and buys almost nothing.** Fixed places against known only:

| New places | Total | Known part | New part |
|---|---|---|---|
| 1 | −3.1% [−3.6, −2.5] | −0.232pp | +0.003pp |
| 2 | −7.1% [−8.0, −6.3] | −0.536pp | +0.003pp |
| 4 | −13.9% [−15.0, −12.8] | −1.054pp | +0.010pp |

**Described**
- **Sound finds almost none of the new artists people came to love.** Over 257,701 artists, 2 places by sound to taste held 0.04% of loved discoveries of artists under 5 listeners. Raw audio held 0.20% [0.09, 0.32]. Both are tiny, and raw audio is again ahead for the smallest artists, as in E09.
- **Lists of 500:** the same pattern. One scale beats fixed places by +1.2% to +3.7%, all in the known part. New artists' share of loved discoveries reached stays at 0.03–0.19%, and one scale reaches slightly fewer of them than fixed places (0.11% against 0.15% at 100 places).
- **Artist ALS barely reaches artists with 5–99 listeners even when they are known:** 0.09% of their loved discoveries, against 11.23% for 100–722 listeners. The known lists here are only ALS's. E09 found Artist KNN much stronger for 5–99, so "known only" is not the best possible list of known artists.

**What this shows**
- **E09's open question was the wrong bottleneck.** How new artists are mixed with known ones matters less than the fact that sound alone picks almost none of the right new artists from a quarter of a million. With hidden artists in E09, a pool of 39,186 mostly small artists, sound to taste found 4.25%. Among all real new artists, almost all under 5 listeners, it finds close to nothing.
- **If new artists get places anyway, one scale costs less than fixed places,** because it puts them where known options are weak. That is a statement about allocation, not about sound.
- For the north star, giving brand-new artists places through audio alone, on this log, would mean fewer loved discoveries of smaller artists overall, with almost no new ones in return.

**Limits**
- Exploratory: every listener had been used before.
- "New" means fewer than 5 completions among the 500M users, not newly released; most are artists almost no one played.
- Known artists are scored by Artist ALS only.
- One seed for ALS; the network is averaged over 3.
- Embeddings from Yandex; exposure through Yandex's recommender.
- One platform.

**What can be claimed:** on this log, sound alone does not find listeners for artists with almost no plays, however they are mixed in. Each place given to them costs about 3% of loved discoveries of smaller artists. If such places are given anyway, putting new and known artists on one scale loses less than fixed places, because it gives the places to listeners whose known options are weak.
