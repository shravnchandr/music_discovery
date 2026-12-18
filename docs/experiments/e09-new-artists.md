# E09 · Brand-new artists

[Back to the experiment log](../../EXPERIMENTS.md), which has the standard setup and a summary of every result.

## E09 · Can Sound Find Listeners for Artists With No Plays Yet? — **PRE-REGISTERED (Written Before Any Code or Run)**

**North star: listeners finding music they love, and smaller artists being heard.** In the final test, only 25.2% of loved discoveries of artists under 100 listeners were among the candidates, and in step 1 artists with under 5 recent listeners were about 10% of smaller artists' loved discoveries. A recommender that knows nothing about an artist's listeners cannot place them at all. This asks whether an artist's sound alone can tell who will come to love them.

**Question.** Hide every trace of listening to a random set of smaller artists. From their audio alone, can a model learn which listeners will make them a loved discovery? Is a learned mapping from sound to taste better than plain audio similarity, and how much of what listening data would give does it recover?

**What this is and is not.** It tests whether sound can find the listeners we know came to love these artists. It does not test artists nobody has been shown: the listeners in the log met them somehow, often through Yandex's recommender. Hiding plays removes what *our* models know, not that history.

### Prior work (searched December 2026)
- Predicting taste factors from audio is old: van den Oord et al. (NeurIPS 2013) regressed matrix-factorisation factors from audio for **tracks**. Linear regression on simple audio features reached mAP 0.024, against 0.050 for a CNN, on 9,330 popular songs.
- ACARec (Tamm, Meehan et al., UMAP 2026) builds factors for new **tracks** from the artist's existing catalogue, on Yambda-50M among others. It needs the artist to be known already. On Yambda-50M, 15% of interactions with new tracks were with artists that had no earlier tracks, and the paper names content-based prototypes for new artists as future work.
- Oramas et al. (2017) address new artists with biographies plus audio. Magron and Févotte (2022) map audio to factors for new tracks. An artist-disjoint 2026 preprint predicts critics' links between artists from audio, not listeners.
- **What this adds, if it works:** an artist-level holdout on a public log, judged by loved discoveries and reported by artist size. The method itself is not new.

### Setup (Notebook 25)
- **Listeners:** the fresh Yambda-5B validation users and validation date of E08 steps 3 to 6 and 8 (step 7 used the final-test users), and their loved discoveries in the following window (step 1's definition). The final-test users are not used. These listeners have been used before; what is new is the set of artists.
- **Models are fitted on the 500M users**, as in E08, with the E04b/E08 settings: Artist ALS (128 factors, 7-day half-life) and Artist KNN (1-day half-life). Fresh users are folded in from their own plays before the date.
- **Which artists are hidden.** Eligible: smaller artists at the validation date (under 723 listeners among the 500M users) with at least one track that has an audio embedding and was logged before the date. A hash of the artist ID with a fixed seed puts **25%** of them in the hidden set, regardless of what happened to them later. A second hash splits the hidden set in two halves: **tuning artists** and **test artists**. Test artists are scored once, after every choice is fixed.
- **Sizes (for reporting only, not as model input):** under 5 listeners, 5–99, and 100–722, among the 500M users in the 28 days before the date.
- **Hiding means** removing every play of a hidden artist's tracks before the date: from the data the models are fitted on, from fresh users' profiles and favourites, and from artist sizes, trends and skip history. What remains is the audio of tracks logged before the date. That a track was logged is itself a small trace, accepted here because a released artist's tracks are in the catalogue.
- **Targets:** fresh users' loved discoveries of hidden artists. To the models these are all first meetings, since any earlier skips are hidden too.
- **Artists a user completed before the date are left out of every list,** for every method, including random. Under step 1's definition they cannot be a loved discovery, and a truly new artist could not have been completed. This uses the full history to remove impossible answers only; it is not given to any model.
- **Two separate contests.** Tuning ranks each user's tuning artists only, and the test ranks test artists only. The halves are split by hash and so are about the same size, which keeps the two Recall figures comparable.

### Methods
All lists rank **hidden artists only** for each user: 20 places, as if a recommender kept some places for new artists.

| Method | What it uses |
|---|---|
| Random | Nothing |
| Raw audio | Step 5's audio search, without plays: closeness of the artist's sound to the user's 10 most played recent tracks (30-day half-life, at most one per artist) |
| **Sound to taste** | Ridge regression from an artist's average audio vector to their Artist ALS factors, learned on non-hidden artists the model can suggest (5+ users completed them). The user's ALS factors score the predicted ones |
| *Reference:* Artist ALS, full history | The same model fitted *without* hiding, so it knows the hidden artists' plays |
| *Reference:* Artist KNN, full history | The same |
| *Reference:* Popular | Hidden artists ordered by their true size |

The references use information a brand-new artist would not have. They show how far sound is from listening data, and are not opponents. Artists under 5 listeners cannot be scored by them.

**An artist's sound never uses plays.** It is the average of the audio of all their tracks logged before the date, scaled to unit length. Step 5's chosen version stood for an artist with their 5 *most completed* tracks, which would use hidden plays, so it is not used for hidden artists.

**Chosen on tuning artists only,** by Recall@20 for all hidden artists:
- **Sound to taste (40 versions):** the ridge penalty, from 0.1, 1, 10, 100 and 1,000; whether artists are weighted by log(1 + users who completed them); whether it learns from all non-hidden artists or from smaller ones only; and whether the predicted factors are used as they come or scaled to unit length. The intercept is not penalised.
- **Raw audio (4 versions):** an artist is their average sound, or up to 5 of their tracks picked by a hash of the track ID; and step 5's correction for sounds close to everything is off or on. This gives the comparison the same chance to tune.

Scaling all predictions to one fixed length cannot change a ranking of hidden artists only, so it is not a separate choice here. It matters only when they compete with known artists (below).

**A bigger model only if ridge earns it.** If on tuning artists the best ridge version does not beat raw audio, no larger model is tried, and the test compares ridge with raw audio as planned. If it does, one small two-layer network may be tried on tuning artists, and only the better of the two goes to the test.

### Implementation Details (Pinned Before the Notebook 25 Run, After a Test on Made-Up Data Only)
- **The two-layer network, if tried:** 256 hidden units, learning from all visible artists the model can suggest, weighted by log(1 + users who completed them), with early stopping on a tenth of them chosen by hash. As they come or unit length, whichever is better on tuning artists.
- **The references can score some artists under 5 listeners.** Size counts listeners in the 28 days before the date, while a model can suggest any artist that 5 or more users ever completed. Their figures for that group cover only such artists.
- **In the competing lists,** visible smaller artists are scored by Artist ALS fitted without hidden plays, and only test artists are added. The full-history reference ranks all smaller artists, including both halves of the hidden ones. The two are described side by side, not compared.
- An artist's tracks for the hashed audio version are the 5 with the lowest hash of the track ID (seed 20261220).

### Decisions (on test artists, once)
Measure: per-user Recall@20 among hidden artists, with 95% user-level bootstrap intervals.

1. **Does sound to taste beat raw audio?** Yes if its relative gain is at least **10%** and the interval is above zero. *The 10% is a judgement call fixed here:* a smaller gain would not justify a trained model over a similarity search.
2. **Does it help the smallest artists?** The same comparison for artists under 5 listeners, reported with its interval. No separate bar, as the count may be small; it is described, not decided.
3. **How much of listening data does it recover?** Its Recall as a share of full-history Artist ALS, for artists with 5–722 listeners. No bar.

### Reported, without a verdict
- **New artists competing with known ones:** with sound to taste scoring hidden artists and Artist ALS scoring the rest, how many loved discoveries of hidden artists reach each user's first 500 among all smaller artists. Three scales for the predictions: as they come, unit length, and the median length of non-hidden artists with 5–99 listeners. Here the scale changes the ranking.
- **Reach:** how many hidden artists are shown to anyone, and how many find at least one listener who comes to love them.
- **Concentration:** the share of places taken by the 100 most shown hidden artists.
- Results by size and for organic-first and feed-first discoveries.

### Limits
- One platform, and validation listeners already used in E08. A fresh set of artists, not of listeners.
- "Brand-new" is simulated. Real new artists may differ: they have fewer tracks, and their first listeners may not be like those of established small artists.
- The embeddings come from Yandex. Their paper describes audio-based contrastive training and cites CLMR; it does not say whether listening data was used.
- Loved discoveries depend on what Yandex showed, so an artist that was never shown cannot be found here, whatever the method.

### E09 Results (`notebooks/25_e09_new_artists.ipynb`) — **SOUND TO TASTE BEATS RAW AUDIO BY 40%, BUT FINDS ONLY A SMALL SHARE OF WHAT LISTENING DATA DOES, AND NOTHING EXTRA FOR THE SMALLEST ARTISTS**

**Run:** code `d79ab1ff485a`, 32 minutes, one run, no errors. Of 313,627 eligible artists, 78,290 were hidden: 39,104 tuning and 39,186 test. Most are tiny: 68,844 had under 5 listeners. Hiding removed 13,948 of the 60,801 artists the models could suggest. **Test: 9,390 loved discoveries of hidden artists, by 7,784 users.** Only 2,717 of the 39,186 test artists had any.

**Chosen on tuning artists.** Raw audio: 5 hashed tracks, no correction (3.76%). Ridge: penalty 1, unweighted, learned from smaller artists, as they come (4.13%). Ridge beat raw audio, so the network was tried, and it did better at unit length (4.77%). **The small network went to the test, so from here on "sound to taste" means that network, not ridge.** Ridge was not scored on test artists.

| Recall@20 among test artists [95% CI] | All | Under 5 | 5–99 | 100–722 |
|---|---|---|---|---|
| Random | 0.05% | 0.00% | 0.09% | 0.05% |
| *Popular (true size, reference)* | 2.85% [2.53, 3.19] | 0.00% | 0.00% | 4.33% |
| Raw audio | 3.04% [2.67, 3.42] | 2.91% [1.69, 4.28] | 4.67% [3.80, 5.52] | 2.46% |
| **Sound to taste (small network)** | **4.25%** [3.83, 4.70] | 2.04% [1.01, 3.25] | **5.59%** [4.66, 6.52] | 3.94% |
| *Artist ALS, full history (reference)* | 28.38% [27.37, 29.29] | 0.00% | 3.12% [2.44, 3.82] | 41.08% |
| *Artist KNN, full history (reference)* | 21.36% [20.45, 22.30] | 1.58% | 11.73% [10.48, 12.99] | 27.03% |

Group sizes: 648, 2,518 and 6,224 loved discoveries.

**Decision 1: sound to taste (the small network) beats raw audio.** +1.21pp [+0.67, +1.76], **+39.8% [+20.3, +63.6]**, over the 10% bar. It also beats a guess by size that knows each artist's true size (popular).

**Decision 2 (described): no gain for artists under 5 listeners.** −30.0% [−67.7, +36.1], from 648 discoveries. The interval is wide, but it gives no sign that learning from listening data helps the newest artists more than plain similarity does. For 5–99 listeners: +19.8% [−2.6, +49.0]. Most of the gain is for 100–722 listeners: +59.9% [+32.4, +95.7].

**Decision 3 (described): it recovers about 15% of what Artist ALS finds with full history,** and 19% of Artist KNN, for artists with 5–722 listeners.

**What this shows**
- **Sound carries some taste, but not much.** Learning what kinds of sound each listener likes, from other artists, is clearly better than matching their favourite tracks. Yet it finds about one in seven of what listening data finds.
- **For artists with 5–99 listeners, sound to taste beats full-history Artist ALS** (5.59% against 3.12%), but not Artist KNN (11.73%). ALS cannot suggest many of these artists at all. Described only.
- **Discoveries that followed a feed play are easier for every method** (sound to taste 6.26% against 3.26% for organic-first ones). Yandex's recommender may already have matched them to these listeners.
- The network beat ridge on tuning artists (4.77% against 4.13%). Whether that holds on test artists was not checked, by design.

**New artists competing with known ones (described).** In each user's first 500 smaller artists, with known ones scored by ALS:

| Scale of the predictions | Test discoveries reached | Places taken by test artists |
|---|---|---|
| As they come | 24.6% | 58% |
| Unit length | 27.9% | 84% |
| Median length of known artists with 5–99 listeners (0.077) | 0.06% | 0% |
| *Artist ALS with full history (reference)* | 45.4% | — |

**The scale decides everything here, and none of these settings is usable.** Predictions that are too long crowd known artists out of most places, and predictions at the length of typical small artists are never shown. How to mix new artists with known ones is unsolved; a fixed number of places, as in this test, avoids the question.

**Reach (described), first 20 places for the 13,752 stored listeners.** Sound to taste showed 18,702 test artists to someone, and 280 of them to at least one listener who came to love them. Raw audio: 17,690 and 201. Full-history Artist ALS: 1,227 and 620. Sound to taste spreads places widely (the 100 most shown take 5%, against 34% for ALS).

**Limits**
- The smallest artists are the point of this test, and they are where it says least: 648 discoveries, and no gain.
- These validation listeners were used in E08. The artists are new, but the result has not been checked on other listeners.
- Size is from 28 days, so "under 5 listeners" includes artists the references could score.
- A loved discovery still needs Yandex to have shown the artist to someone first.

**What can be claimed:** on this log, a small network that learns from other artists which sounds each listener likes finds 40% more future loved discoveries among artists with no plays than plain audio similarity does. That is still about one seventh of what listening data finds, and no better than similarity for artists with under 5 listeners.
