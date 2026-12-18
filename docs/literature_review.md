# Literature review: music listening behaviour, skips and satiation

> **This is a working document from the project's first direction** (E01–E07), kept as a record. It is not up to date:
> - Its "novel" and "nobody has published" statements were leads from the searches done at the time, not established facts.
> - Its plans and proposed experiments were mostly not run.
> - Some suggested second datasets turned out to be unusable for this work.
>
> For how the final result compares with earlier studies, see [related_work.md](related_work.md).

Compiled 2026-12-14 for the `music_discovery` project (Yambda-50M). Two parts:

- **Part 1 — Skip meaning, satiation, organic vs algorithmic listening, Yambda follow-ups, methodological pitfalls.** Positions E02–E03 against prior work, gives a novelty gap analysis, E05 baselines, second datasets and venues.
- **Part 2 — Broader behavioural modelling approaches** (listening intent, point-process/survival/ACT-R models, causal effects of exposure, discovery). Proposes 16 testable experiments and a prioritised roadmap.

Each reference is tagged by how much was read (full text, abstract, snippet, informal). Treat abstract-only claims as leads to check before citing. The supporting notes are not included in this repository.

**Citation note:** arXiv 2612.07549, "Familiarity-Aware Score Adjustment for Recommendation: An Empirical Study Across Five Tasks", is by Liang Chen (December 2026); cite it as Chen (2026).

---
## Part 1 — Graded Skips Expose a Gap Recommenders Ignore

Prior work treats skips either as **time buckets** (Spotify: about 24% of plays end within 5 s) or as **one uniform negative signal** (Pandora's skip embeddings sit at cosine 0.82 to thumbs-down). No published study crosses skip dwell, familiarity and play source against a long-run outcome, so most of our Yambda-50M results (E02–E03) look new as findings. The concepts behind them are not new. The skip-to-dislike curve over dwell, the 0% vs 1–49% split, and the feed-to-organic migration confound have no direct precedent that we found. (An earlier version also listed a skip penalty that shrinks with familiarity only for organic plays. E07 Q1 withdrew that claim: it holds in percentage points but not as a ratio or odds ratio.) Lower dislike rates for instant skips and "recency beats satiation" agree with Spotify, Deezer and the repeat-consumption literature. Our pooled-vs-per-user reversal and the density-selection result are textbook pitfalls: Lerman 2018, Benson et al. 2016 and Dmitriev et al. 2017 describe them, but none in music logs. The planned E05 is novel in conditioning skip weights on dwell, familiarity and source; nobody has published skip-as-negative results on Yambda. E05 has to clear two strong and humbling priors. Completion-only ItemKNN is the best official Yambda-50M baseline, and every published "skip-as-negative" gain for matrix-factorisation models is small. The best single second dataset for skip meaning is VK-LSVD (video, with dwell, dislikes and source). For music, the Spotify MSSD mini sample tests source × dwell and Deezer's released logs test the repeat-listening claims. Two sources need handling with care. Zhou 2026, a Simpson's-paradox preprint on exposure curves, was **withdrawn** because its result did not reproduce. The only published critique of Yambda's `is_organic` flag is an **AI-generated Pith review** that no person has checked.

*Reading status.* Each source is tagged in the reference list (section (e)). **[Full]** means the full text was read. **[Partial]** means slides, a README, a thesis chapter, or the introduction only. **[Abstract]** means only the abstract, record page or a search snippet was seen. **[Not fetched]** means the source is cited from its bibliographic record. **[Informal]** marks a repo, blog, or an AI-generated or non-peer-reviewed source. Numbers in the body come only from [Full] or [Partial] sources unless the text says otherwise.

### Most skips reflect the listener's state, but late skips look like dislikes

#### Three ways to classify a skip, none of them by stated reason

The literature classifies skips in three ways. The first is by time into the track. Paul Lamere's Spotify analysis of several billion plays found **24.14% of plays end within 5 s, 28.97% within 10 s, 35.05% within 30 s and 48.6% before the end** ([Lamere 2014](https://musicmachinery.com/2014/05/02/the-skip/), a blog post, not peer reviewed). Montecchio, Roy and Pachet repeated this on 2018 Spotify data covering more than 3 billion skip events, finding that about a quarter of streams end within 5 s and about half are heard in full. They also found that **mid-track skips surge about 3.5 s after section boundaries**, and that a track's skip profile is so stable it identifies the song across countries (MAP 0.939 vs 0.017 random) ([Montecchio et al. 2020, PLOS ONE](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7526936/)).

The second is by session pattern. Meggetto et al. clustered about 125M sessions from the Spotify Music Streaming Sessions Dataset (MSSD) into *listener*, *listen-then-skip*, *skip-then-listen* and *skipper* types. Skippers make up 41.1% of long weekday sessions, and skipper sessions are least common in catalog and personalised playlists ([Meggetto et al. 2021, CIKM](https://strathprints.strath.ac.uk/78436/1/Meggetto_etal_CIKM2021_On_skipping_behaviour_types_in_music_streaming_sessions.pdf)).

The third is by interaction cause: MSSD's `reason_start` and `reason_end` fields, alongside its ordinal skip_1/skip_2/skip_3 buckets. The time thresholds behind those buckets have never been published ([Brost et al. 2019, WWW](https://arxiv.org/abs/1901.09851)).

The skip-prediction work these datasets produced has one main lesson: **skipping is mostly session momentum**. In the WSDM Cup 2019, simply repeating the last observed action scored a mean average accuracy (MAA) of 0.537, against 0.641 for the second-place RNN ensemble ([Hansen & Hansen 2019](https://ar5iv.arxiv.org/html/1903.08408)). Meggetto et al.'s 2023 deep-RL model found two features that leak the label (session length and `reason_end`). Once those were removed, `reason_start` dominated: dropping it cut MAA from 0.664 to 0.389. A short pause before a track predicted a skip, which the authors read as browsing. **Removing all audio and metadata features had no effect**, and neither did removing context ([Meggetto et al. 2023, CHIIR](https://arxiv.org/abs/2301.03881)). No published taxonomy separates "dislike" skips from "not now" or satiation skips using ground truth. Every taxonomy is a behavioural cluster or a time bucket.

#### Skips as negative feedback: uniform weighting gives modest gains

The only large quantitative comparison of skips with explicit negatives comes from SiriusXM/Pandora. Mei, Bembom and Ehmann trained a SASRec/BERT4Rec hybrid on Pandora (about 10⁷ station sequences), MSSD radio sessions and Piki. Learned **skip embeddings were close to thumbs-down (cosine 0.82) and far from thumbs-up (0.16)**. Using skips and downs as hard negatives raised up-vs-down pairwise accuracy by **about 6 points**, and removing hard negatives cost 5.4 points on Spotify and 6.3 on Pandora. The authors warn that skips "may not always be a negative signal", that overplayed liked songs get skipped, and that more hard negatives lowered MRR and pushed recommendations toward less popular songs ([Mei et al. 2024, UMAP](https://arxiv.org/html/2406.04488v1)).

Seshadri, Shashaani and Knees add a contrastive loss that pushes skipped tracks away from the session. HR@1 rose from 0.204 to 0.355 for BERT4Rec on MSSD. They also found that **Last.fm-1K has only a 0.8% skip rate** under a "next scrobble within 30 s" rule, too few to learn from without oversampling ([Seshadri et al. 2024, RecSys](https://arxiv.org/abs/2409.07367)). A follow-up on yearly LFM-2B slices found the gains "highly sensitive to the skip ratio" ([Shashaani et al. 2025, MuRS](https://repositum.tuwien.at/bitstream/20.500.12708/223058/1/Shashaani-2025-An%20Analysis%20of%20the%20Evolution%20of%20Music%20Listening%20Data%20and%20t...-vor.pdf)).

An anonymous 2026 listener study (abstract only) is a warning against reading offline gains at face value. Over half of a negative-feedback model's offline gain came from predicting tracks the original listener had skipped, yet **100 listeners did not rank originally skipped tracks lower** ([Zenodo 2026](https://zenodo.org/records/24282785)).

Graded dwell appears outside music. Lee et al. treat a micro-video skip within about 5 s as negative and a later skip as "less positive" in a hierarchical BPR, and beat the strongest baselines on both datasets ([Lee et al. 2025](https://arxiv.org/html/2504.03107v1)). Kuaishou labels views under 3 s as negative ([Pan et al. 2023](https://arxiv.org/abs/2308.13249), abstract only). A patent separates "soft" late skips, which carry no negative weight, from "hard" skips ([US 11868391](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11868391)). The duration-bias literature warns that watch ratio is confounded by item length ([Zhan et al. 2022, KDD](https://arxiv.org/abs/2206.06003), abstract only).

#### How our skip findings line up

| Our finding (E02–E03) | Verdict | Closest prior evidence |
|---|---|---|
| A skip (<50%) predicts lower 30-day organic return than a completion at every familiarity level | **Agrees** on direction; the outcome measure is **novel** | Skip ≈ thumbs-down in embedding space (Mei 2024). No paper uses long-run organic return as the outcome of a skip |
| The penalty shrinks with familiarity (as a ratio, for both organic and recommended plays; in percentage points, for organic plays only) | **Agrees** in spirit; the source difference is **withdrawn** (E07 Q1) | Mei's "overplayed liked songs get skipped"; Deezer's decline in P(listen) after about 10–12 exposures ([Sguerra et al. 2022](https://ar5iv.labs.arxiv.org/html/2210.16226)) |
| The penalty is flat for recommender-served plays in percentage points only | **Withdrawn** as a source difference (E07 Q1): as a ratio it shrinks here too | Radio and personalised contexts skip less once session state is known (Meggetto 2023); lean-back continuation has the lowest skip rate (Brost 2019) |
| Dislikes after skips are low at 0–5 s dwell and plateau from about 15 s | **Agrees** at the low end; the **plateau is novel** | About 24% of plays end within 5 s; short pause → browsing (Meggetto 2023); soft/hard skip patent |
| 0% plays have under half the dislike rate of 1–49% skips at familiarity 0–9, but not at 10+ | **Novel** | No paper separates zero-dwell plays. Lamere's commenters note that mobile navigation is logged as skips |
| Tension: a recommended listen predicts artist seek-out about as weakly as a skip (1.04% vs 0.97%) | **Apparent conflict**, likely a matter of aggregation level | Informal T-Lab repo on Yambda-50M ([tlab_recsys](https://github.com/Lambdaderta/tlab_recsys)). It pools events at artist level, whereas we pair at track level by familiarity |

Our dwell and familiarity results break Mei's pooled 0.82 cosine into parts. Instant and zero-dwell skips are much less dislike-like, and skips from about 15 s onward reach a stable, higher dislike rate. That fits the listener study's "skipped ≠ disliked" and adds the dwell dimension no prior source has. One selection caveat applies to us and to all dislike-based validation. About a third of Pandora and Spotify users give only skips (Mei 2024), so results conditioned on dislikes generalise only to people who use the dislike button.

### Recency drives replays, and survivorship produces much of the measured satiation

#### The foundations favour recency over boredom

The founding computational paper on repeat consumption appeared at **WWW 2014, not KDD**. It found that recency was "the strongest effect" on which past item is reconsumed, with learned weights following a power law with an exponential cutoff. Its slides state "**no evidence of satiation in our data**" ([Anderson et al. 2014, slides only](https://www.cs.toronto.edu/~ashton/slides/repeat-consumption-www2014-slides.pdf)).

Benson, Kumar and Tomkins then showed, on **Last.fm-1K (992 users, 14.5M consumptions, 69% repeats)** among other datasets, that a model with no built-in boredom still reproduces "growing gaps before abandonment". That boredom signature is "a consequence of conditioning on the fact that a user will stop consuming an item" ([Benson et al. 2016, WWW](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)). This is the clearest prior statement of the survivorship confound in our satiation work, and it uses the same Last.fm-1K data as our main project.

Kapoor et al.'s hidden semi-Markov model with sensitisation and boredom states is the one foundational model that predicts a return after recovery. Its evidence concerns *when* users return, not how much they enjoy the return ([Kapoor et al. 2015, WSDM](https://experts.umn.edu/en/publications/just-in-time-recommendations-modeling-the-dynamics-of-boredom-in-/), abstract only).

#### Deezer's inverted U is built on selected samples

Deezer's mere-exposure research is the main source of satiation curves for music. Discovery Dynamics followed **about 125k users who each heard a new-release track 40 times** and fitted P(stream ≥30 s) with a probit. The curve **peaked at about 12 exposures**, with an intercept near 0.8 that the authors read as "mostly fans". Classic-rock albums showed only decay ([Sguerra et al. 2022, RecSys LBR](https://ar5iv.labs.arxiv.org/html/2210.16226)).

Ex2Vec stratified sequences by total length. Every class starts at a completion rate of about 0.62, but **sequences of 5–16 plays decline monotonically, while longer ones rise and then fall**. That shape dependence is exactly what conditioning on eventual length produces. Ex2Vec's mere-exposure model scored 64.27 balanced accuracy, against 58.16 for SLRC ([Sguerra et al. 2023, RecSys](https://ar5iv.labs.arxiv.org/html/2311.10635)).

The 2025 UMAP paper found P(listen) peaking around play 10. Against recency, it found peaks at **about one track length (looping) and about 24 h**, not at long gaps. Using these posteriors as implicit-ALS confidence weights raised Recall@10 and NDCG@10 by only **about 3–5% relative** ([Sguerra et al. 2025](https://arxiv.org/html/2505.02492)).

The ACT-R relistening models contain no satiation term at all: their activation only rises with frequency and recency ([Reiter-Haas et al. 2021](https://arxiv.org/html/2108.02138v2); [Tran et al. 2024](https://arxiv.org/html/2408.16578v1)).

#### Psychology predicts recovery after spacing, but on other timescales

Bornstein's meta-analysis of 208 mere-exposure experiments gives r = 0.26 ([Bornstein 1989](https://proquest.com/docview/614332207), secondary summary). A review found 50 of 57 music-preference studies compatible with an inverted U ([Chmiel & Schubert 2017](https://researchers.westernsydney.edu.au/en/publications/back-to-the-inverted-u-for-music-preference-a-review-of-the-liter/)), but naturalistic repeated listening has also shown monotonic liking ([Madison & Schiölde 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5374342)).

Galak, Kruger and Loewenstein show that satiation is short-lived and that spacing slows it ([2011](https://dlab.sauder.ubc.ca/sjdm/journal/11/10624/jdm10624.html)). They also show that people consume too fast because they underrate how much breaks help ([2013](https://ideas.repec.org/a/oup/jconrs/doi10.1086-666597.html)).

Music-evoked nostalgia brings mixed-valence autobiographical feeling over years or decades ([Barrett et al. 2010](https://www.southampton.ac.uk/~crsi/Barrett,%20grimm,%20Robins,%20Wildschut,%20Sedikides,%20&%20Janata,%202010,%20Emotion.pdf)). We found no streaming-log study of enjoyment when listeners return to dormant favourites.

#### How our repeat-listening findings line up

| Our finding | Verdict | Closest prior evidence |
|---|---|---|
| 7-day completion-driven satiation falsified under a pre-registered test, because density selects currently-liked tracks | **Agrees** with Anderson (no satiation), the recency/ACT-R/Hawkes views and Benson's selection mechanism. **Conflicts on the surface** with Deezer's decline phase | Deezer's decline comes from samples filtered to ≥40 or 5–50 exposures; Ex2Vec's own stratification suggests it is partly compositional |
| No nostalgia bounce: long-gap organic comebacks slightly shallower | **Agrees** with Deezer's recency curve (peaks at loop length and 24 h). **Not in conflict** with nostalgia research, which works on a timescale of years | The naive prediction from Galak's spacing result is the opposite. Self-chosen spacing plausibly selects tracks the user is tiring of |
| Recommender comebacks plateau after about 1 week | **Consistent** | Deezer's P(listen) stops rising with gap beyond the 24 h peak |

Two contributions are new here. The first is a **pre-registered, within-pair test of satiation** with a stated selection mechanism. We found no 2024–2026 paper that tests satiation with pair fixed effects or joint survival models. The second is evidence that Deezer-style inverted-U curves should be re-estimated on fixed cohorts before their decline phase is read as psychology.

### The organic flag records where a play started, not what the listener intended

#### Platforms define "organic" differently, and the boundary leaks

Spotify defines **organic** as streams the user drove: search, their own collection, and other users' playlists. **Programmed** covers algorithmic and *curated editorial* playlists and radio. Across about 70 billion streams from more than 100M premium users, programmed listening was less diverse than organic listening for most users. Users who became more generalist did so by "drifting away from algorithmically-driven listening" ([Anderson et al. 2020, WWW](https://www.cs.utoronto.ca/~ashton/pubs/alg-effects-spotify-www2020.pdf)).

Deezer splits plays three ways. In 8,639 French subscribers, **79% of plays were organic, 14% algorithmic and 7% editorial**, and very organic users were the *most* repetitive ([Villermet et al. 2021, RecSys](https://arxiv.org/pdf/2109.03915)).

The key caveat for our work comes from Shakespeare and Roth. Songs first heard through algorithmic or editorial plays are later "adopted" into organic listening, at rates of about 0.25 for very organic users. Crediting those streams back to the source that introduced them makes users "**markedly less organic than was initially thought**" ([Shakespeare & Roth 2021, ISMIR](https://arxiv.org/html/2109.03538v2)). That adoption is the same process as our feed-to-organic migration. Their framing is "credit the discovery source". Ours is a confound: current source is a covariate that earlier exposures change.

Both Deezer studies **drop plays under 30 s as skips** before any analysis. We found no peer-reviewed table of skip rates split by organic versus algorithmic source for the same population. Brost et al. report one mechanism directly: tracks that start because the previous one finished, the lean-back mode, have the **lowest skip rate, lower even than tracks the user explicitly clicked** ([Brost et al. 2019](https://arxiv.org/pdf/1901.09851)). An informal Yambda-50M repo likewise finds that pushed tracks are skipped *less* than organic ones, calling them "mostly background radio" ([tlab_recsys](https://github.com/Lambdaderta/tlab_recsys)).

This supports our split result. A completion in a lean-back recommended context is weak evidence of preference. A skip there is a response to an exposure the user did not choose, and its penalty plausibly does not fade with familiarity because the familiarity was not self-selected.

#### Exposure bias makes uncorrected log metrics unreliable

Spotify's own offline-evaluation study found that a near-uncapped inverse propensity score (IPS) estimator ranked 12 A/B-tested systems with Kendall τ = 0.424, which was not significant. A capped estimator reached only **τ = 0.333 while reporting misleadingly significant pairwise differences**. Only normalised capped IPS with logged propensities reached τ = 0.636 ([Gruson et al. 2019, WSDM](https://pchandar.github.io/files/papers/Gruson2019.pdf)).

Simulations show that evaluating on data from a feedback loop favours algorithms that resemble the logging recommender ([Chaney et al. 2018](https://arxiv.org/abs/1710.11214), abstract only). The standard remedies are IPS/SNIPS ([Schnabel et al. 2016](https://arxiv.org/abs/1602.05352)), latent-exposure models ([Liang et al. 2016](https://arxiv.org/abs/1510.07025)) and unbiased implicit-feedback losses ([Saito et al. 2020](https://arxiv.org/abs/1909.03601)). These three sources were not fetched or were seen only as abstracts. Jadidinejad et al. show that offline comparisons can reverse when a few heavily exposed items act as confounders ([TOIS 2021](https://arxiv.org/abs/2104.08912), abstract only).

Neither Yambda nor Last.fm logs propensities, so E05 can only offer **exposure-conditioned diagnostics, not unbiased estimates**. That is the honest framing for the planned exposure-conditioned skip rate. Gruson's result is a direct warning that a significant paired difference on a metric that depends on the logging policy can still rank systems wrongly.

Restricting the target to organic events is supported by Chaney's result and by Deezer practice. Deezer's RecSys 2025 dataset releases only organically selected events ([Zenodo 17154089](https://zenodo.org/records/17154089)), and Matrosova et al. propose organic-only training as future work ([RecSys 2024](https://arxiv.org/html/2408.16430)). The target still has three residual biases. Organic discoveries can follow earlier recommendations (adoption). Search is algorithmically ranked even though it counts as organic. And organic-only filtering re-weights the test set toward organic-heavy users.

### Many papers use Yambda, but none studies its skips

The Yambda paper (Ploshkin, Tytskiy et al., RecSys 2025 resource track) releases five event types: Listen (with `played_ratio_pct` at 1% granularity and track length rounded to 5 s), Like, Dislike, Unlike and Undislike. Every event carries `is_organic`. The paper defines organic in one sentence, as a user who "independently discovers and interacts with a track". It names no UI surfaces and offers no validation ([Yambda paper](https://arxiv.org/html/2505.22238)). The dataset card names only the personalised feed (My Wave) and personalised playlists as recommendation-driven ([HF card](https://huggingface.co/datasets/yandex/yambda)).

In Yambda-5B, recommendation-driven events make up **48.74% of listens and 48.47% of dislikes, but only 5.01% of unlikes and 9.82% of undislikes**. That pattern suggests the flag records the surface where the event happened, not its cause. Yambda-50M holds **10,000 users, 934,057 items, 46.47M listens and 107,776 dislikes**. Its users were sampled at random from people with at least 10 "target actions" in the first 10 months and some activity afterwards, so they are active, retained users.

Three practical facts matter for our analysis:

1. A maintainer says values above 100% are rewinds and replays. The authors binarise listens at **≥50%** ([HF #10](https://huggingface.co/datasets/yandex/yambda/discussions/10)). The card lists the range as "1–100", which our observed 0% plays contradict. The unverified third-party figure of about 7.5% zero-ratio listens needs checking against our data.
2. Yandex refuses to disclose the timestamp origin ([HF #15](https://huggingface.co/datasets/yandex/yambda/discussions/15)), so time-of-day and weekday analyses are impossible.
3. The official `metrics.py` had bugs that distorted absolute NDCG, fixed in stages up to November 2026 ([HF #23–#24](https://huggingface.co/datasets/yandex/yambda/discussions/23)). Absolute numbers should not be compared with the paper's tables.

The official Listen+ baselines on 50M rank **ItemKNN first (NDCG@10 0.0781, Recall@100 0.1297)**, then SASRec (0.0748). iALS (0.0407) and BPR (0.0389) are far behind. None of them uses skips, dislikes or the organic flag.

The **only published critique of `is_organic`** is a **Pith review generated by an AI model ("deepseek-v4-flash", 7 Aug 2026), which states it was "not checked by a person"** ([Pith](https://pith.science/paper/2505.22238)). It calls the flag unvalidated but load-bearing. It proposes two audits we can run cheaply: played-ratio distributions by flag, and lag-1 autocorrelation of the flag within sessions. It also asks for several test days instead of one. These suggestions are useful as a checklist. The review is not evidence and should not be cited as peer critique.

OpenAlex lists about 37 citing works. Almost all use Yambda as a scale benchmark for retrieval, semantic IDs or efficiency. We found **no peer-reviewed analysis of skip meaning, played-ratio semantics, organic-versus-recommended skipping or satiation on Yambda**. Four works come closest:

- **An NTU undergraduate thesis** explored skip and completion tendency and organic versus inorganic plays as features. It found that "skip-related behavior was also useful in the ItemKNN setting" while organic adjustments helped less consistently, and concluded that patterns found in exploration "do not automatically translate into recommendation gains" ([Tey 2026](https://dr.ntu.edu.sg/bitstreams/7be3a90b-4166-4204-9ceb-a0178f8b034f/download), summary only).
- **A December 2026 preprint** applies familiar-versus-new score adjustments on five tasks including Yambda, with relative NDCG gains of 0.9–30.7% ([Chen 2026](https://arxiv.org/abs/2612.07549), abstract only).
- **A WSDM 2026 paper** argues for separate discovery and familiar-listening models ([Jindal et al.](https://doi.org/10.1145/3779211.3793165), metadata only; whether it uses Yambda data is unconfirmed).
- **The unreviewed HookSeq repo** feeds event type, a played-ratio quintile and `is_organic` in as input tokens. It uses dislikes as hard negatives for +0.0012 NDCG@10, which is within noise, and **never uses skips as negatives** ([HookSeq](https://github.com/Arubad/Reccomendation_system), README only).

No public music dataset matches Yambda's mix of continuous played ratio, dislikes and a source flag; section (c) ranks the alternatives.

### Every confound we found has a textbook name, but music papers have not applied them

**Pooled versus per-user estimates.** Lerman shows that pooled trends in behavioural logs reverse when population composition shifts along the x-axis. In her Twitter example, the pooled retweet-versus-exposure curve looks non-monotonic but rises monotonically within strata, because heavy-exposure users are less responsive. Her remedy is a **shuffle test followed by stratification** ([Lerman 2018](https://arxiv.org/abs/1710.08615)).

Prost et al. show per-user and aggregate metrics giving opposite conclusions in recommender fairness, and frame the fix as **choosing the estimand explicitly** ([Prost et al. 2022](https://arxiv.org/pdf/2210.07755), introduction only). Dmitriev et al. warn that ratio-of-totals metrics mislead when denominators vary. They recommend averaging per-unit ratios and reporting the numerator and denominator ([summary of Dmitriev et al. 2017](https://blog.acolyer.org/2017/09/25/a-dirty-dozen-twelve-common-metric-interpretation-pitfalls-in-online-controlled-experiments/)). Bakshy and Eckles show that dependent events need a bootstrap that resamples whole users ([KDD 2013](https://arxiv.org/abs/1304.7406), abstract only). Ihemelandu and Ekstrand show that Wilcoxon and sign tests have inflated Type I error at large n ([SIGIR 2023](https://arxiv.org/abs/2305.02461v2), abstract only).

Our heavy-user reversal (event-pooled skip/complete ratios above 1, paired per-user differences negative) is the Dmitriev and Lerman pattern exactly. **We found no music paper documenting it** for skip or repeat curves. The concept is known; the music instance is new.

**Context migration.** Stratifying by a track's *current* source conditions on a time-varying covariate that earlier exposures affect. Epidemiology calls this time-varying confounding and treats it with g-methods and marginal structural models ([Robins et al. 2000](https://www.stat.ubc.ca/~john/papers/RobinsEpi2000.pdf)). Political science calls it post-treatment conditioning: 46.7% of experimental papers in three top journals did it ([Montgomery et al. 2018](https://ajps.org/2019/06/10/conditioning-on-posttreatment-variables-can-ruin-your-experiment/)). Shakespeare and Roth describe the music adoption flow but do not name it as a confound.

The standard remedies, in increasing order of strength, are:

1. stratify by **discovery source** as a fixed baseline attribute;
2. report curves on a fixed cohort of tracks observed through k exposures;
3. use within-track source fixed effects;
4. inverse-probability-weight the source switches.

Our "not established" verdict on faster feed decay is the correct reading.

**Survivorship.** Conditioning on reaching N plays selects on future behaviour (Benson 2016; Lerman, citing Vaupel and Yashin). Benson's fix keeps only items whose first and last plays fall in the middle 60% of a user's history. Ex2Vec's fix is stratifying by eventual length. Hazard models with time-varying covariates avoid conditioning on future length altogether.

**The withdrawn cautionary case.** Zhou's preprint claimed that survival bias inflates aggregate engagement peaks: about 34 exposures in aggregate against about 11 for individuals on Goodreads. It was **withdrawn in July 2026 because "the central empirical result does not reproduce under reanalysis"**. The peaks were "artifacts of fitting a peaked model to near-flat data" ([arXiv 2605.11017, withdrawn](https://arxiv.org/abs/2605.11017)). It must not be cited as support for our aggregation argument. Its lesson cuts both ways: a claimed aggregation artefact needs **non-parametric, paired per-user checks, not comparisons of fitted curve parameters**. Our E02–E03 methods meet that standard.

**Temporal leakage and pre-registration.** Splits that ignore the global timeline leak future items and reorder models ([Ji et al. 2023, TOIS](https://arxiv.org/abs/2010.11060v4), abstract only). The same kind of leak occurs in skip prediction, where `reason_end` gives away the label (Meggetto 2023). IR has discussed results-blind review, but movement on it has been "rather sparse" ([Dagstuhl 23031](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume13/issue01/23031/html/DagRep.13.1.68/DagRep.13.1.68.html)). A pre-registered falsification test of satiation is unusual in this literature.

### (a) Novelty gap analysis: what is new, what is known, and what is unverified

**New, with no direct precedent found.** We found no prior study of any of the following:

- a **skip-to-dislike curve over dwell time** (low at 0–5 s, plateauing from about 15 s);
- the **0% vs 1–49% split**, including its disappearance at familiarity 10+;
- **long-run organic return** as the outcome of a skip, measured by **familiarity and source** (no difference between sources is claimed, because it depends on the scale; see E07 Q1);
- the **feed-to-organic migration** confound in decay curves;
- a **pre-registered within-pair falsification of short-term satiation**;
- a recommender that weights skips by **familiarity or source**. Dwell-graded skips exist only for micro-video (Lee 2025; Pan 2023).

The two notes' searches were limited, so "not found" is not proof of absence. The literature that would most likely hold a counterexample is the industrial work from Spotify, Deezer and Pandora that we saw only as titles. Specific unread leads include Garcia-Gathright et al. SIGIR 2018, Mehrotra et al. WWW 2019 and Afchar & Hennequin RecSys 2020.

**Known, so cite rather than claim.** These are established: early skips are state-driven and most skipping is session momentum (Lamere; Montecchio; Meggetto 2023); skips on average resemble dislikes (Mei 2024); recency dominates and aggregate satiation evidence is weak (Anderson 2014; Benson 2016); curves conditioned on survival produce boredom-like shapes (Benson 2016); and pooled and per-user estimates can reverse (Lerman 2018; Prost 2022; Dmitriev 2017). Our contribution in these areas is showing that the patterns hold, or matter, in a large music log with explicit dislikes.

**Unverified, so check before submission.** The open items are:

- what `is_organic` measures (undocumented; the AI review's audits are worth running);
- whether 0% plays are real events or logging artefacts (the card says 1–100);
- whether Yambda-50M is nested in 500M;
- whether Deezer's decline phase survives fixed-cohort re-estimation, which no one has published;
- whether our dwell and familiarity results hold for users who never press dislike;
- whether the T-Lab artist-level near-null (1.04% vs 0.97%) and our track-level penalty are compatible once matched on unit and familiarity.

### (b) E05 must beat completion-only ItemKNN and Wen-style uniform skip negatives

The fair comparison set has four tiers. Before the sweep, fix the selection rule for every tunable weight in each tier. The default is the strongest setting whose validation Recall@20 is at least that of the unmodified model, as in CLAUDE.md. Average BPR and neural arms over several seeds.

**Tier 1: completion-only controls.**

- **ItemKNN on completions** (≥50%) is mandatory. It is the strongest official Yambda-50M model, at about double iALS's NDCG@10. Gains over iALS alone would not convince reviewers.
- **iALS on completions** in the Hu–Koren–Volinsky form serves as the base for the confidence-graded variants.
- With about 934k items, ItemKNN must keep sparse top-k neighbour lists, with no dense item × item matrix on an 8 GB machine, and must score users in batches.
- Use our own metrics or the fixed `metrics.py`.

**Tier 2: uniform skip-as-negative, the published non-neural standard.** Wen, Yang and Estrin's post-click framework treats completion as positive, skip as negative and no-click as missing, each with its own weight ([Wen et al. 2019](https://par.nsf.gov/biblio/10348478); [code](https://github.com/whongyi/post-click-contentRecSys), abstract and README only). Seshadri 2024 and Shashaani 2025 reuse it, with small gains: WRMF HR@1 rose from 0.203 to 0.207–0.211 on MSSD. Implement three arms:

1. **WRMF-NR**: never-completed skipped pairs get preference p = 0 and a raised confidence 1 + α_skip·n_skip, with one α tuned on validation. Implicit-ALS confidence must be non-negative, so encode a skip as "confident zero", not as negative confidence. Some ALS libraries accept negative entries with this meaning; check before relying on one, and build from scratch first per project convention.
2. **BPR-NR**: draw skipped items as negatives with probability λ_{p,n}.
3. **Skip-penalised ItemKNN**: subtract β times similarity to the user's skipped items. Tey's thesis found skip features helped ItemKNN on Yambda, so this is the closest Yambda-specific precedent.

All three are "uniform": one weight for every skip.

**Tier 3: graded and repeat-aware comparators**, so that E05's disentangled weights are not compared only with crude baselines.

- **Hierarchical BPR** after Lee et al. 2025: completed > late skip > early skip > unobserved. This is the dwell-graded precedent; our version adds the 0% bucket.
- **Uncertainty-based ALS confidence** after Sguerra et al. 2025. It is the published music method that makes confidence non-monotonic in repeats, with gains of about 3–5% relative.
- **Familiarity-aware score adjustment** (Chen 2026, preprint, run on Yambda). Fit separate familiar and new offsets on validation. A Never-Completed target includes items that were played but skipped, so this baseline isolates how much of any E05 gain is plain familiarity re-weighting rather than skip semantics.
- A **filter-only arm**, which drops skipped items from the input matrix, matches Hanna 2017 (abstract only) and costs almost nothing.

**Tier 4: optional neural references.**

- The **not-to-recommend loss**: −Σ r_i·log p − Σ w_i·log(1−p), with skips as labels. Google reported +0.40% user enjoyment from skips as negative labels in live A/B tests ([Wang et al. 2023](https://arxiv.org/abs/2308.12256)). Conditioning w_i on dwell, familiarity and source is exactly E05's hypothesis.
- **Skip-contrastive SASRec** ([Seshadri et al. 2024](https://arxiv.org/abs/2409.07367)).
- **Mei-style hard negatives**. Mei's MRR drop is a direct risk to Recall@20, and HookSeq's dislike-negative null at 50M suggests effects at this scale are small.

**The exposure-conditioned skip rate.** Report P(skip | in top-20 and exposed in the test window), always alongside the **exposure-overlap rate** (the share of top-20 items that were exposed at all). Stratify both by source. Because recommended plays are lean-back, pooling sources mixes very different base rates. Label it a diagnostic, not an unbiased estimate (Gruson 2019).

**Power.** Yambda's official test window is a single day. Report how many users have at least one Never-Completed Organic Discovery target. If that count is small, consider several test days, as the AI review suggests. A difference counts only if `paired_ci` excludes zero.

### (c) Recommended second datasets

Within Yambda, the **500M release** (100k users, same schema) is the cheapest replication of scale and user sample, though not of platform. Whether it is nested with 50M is unknown, so the overlap should be checked or excluded.

Across platforms, no single dataset covers everything, so pick by finding:

| Dataset | Fields that matter | Tests which finding | Limits |
|---|---|---|---|
| **Spotify MSSD mini sample** (Kaggle `frasonfrancis/spotify-skip-action-datasets`) | skip_1/2/3 buckets, `context_type`, `reason_start`/`reason_end` | Skip rate by source × dwell bucket; lean-back vs chosen | No user IDs across sessions, no dislikes, sessions ≤20 tracks; full MSSD withdrawn July 2024 ([AIcrowd](https://discourse.aicrowd.com/t/is-the-data-not-available-anymore/10499)); verify md5 against the official sample |
| **Deezer `uncertainty_feedback`** (about 11M interactions, 40.6k users) | ≥30 s listen vs skip label, long histories | Satiation, no-bounce and fixed-cohort re-estimation of the inverted U | No source, no dislikes ([arXiv 2505.02492](https://arxiv.org/html/2505.02492)) |
| **Deezer Zenodo 13890194 / RecSys25** | 700–900M events, long histories | Recency and repeat curves at scale | Likely ≥30 s plays only; RecSys25 is organic-only ([Zenodo](https://zenodo.org/records/13890194)) |
| **VK-LSVD** (short video, WWW 2026) | `timespent`, like, **dislike**, `place` (feed/search) | The only public set with dwell × dislike × source: replicates the dislike-vs-dwell curve, the zero-dwell result and source conditioning | Different domain; Apache 2.0 on HF ([arXiv 2602.04567](https://arxiv.org/html/2602.04567v2)) |
| **KuaiRec** | Fully observed watch ratio | Exposure-unbiased check that partial plays signal dislike | Video; no source ([arXiv 2202.10842](https://arxiv.org/abs/2202.10842), not re-fetched) |

Last.fm-1K (0.8% derived skips), LFM-2b (withdrawn), Music4All-Onion and ListenBrainz have no usable skip signal. They can serve only the repeat-consumption claims, where Benson already used Last.fm-1K. For the general claim about graded skip meaning, **VK-LSVD is the best second dataset, and the MSSD mini sample is the best music check** of the source effect.

### (d) Suggested venues

The literature suggests a natural split. The descriptive findings fit **ISMIR** (where Shakespeare & Roth appeared) or **UMAP** (Mei 2024; Sguerra 2025). Those findings are skip meaning by dwell, familiarity and source, together with the satiation falsification and the migration confound. **ICWSM** or the *Journal of Computational Social Science*, Lerman's venue, suit a pitfalls-centred version. The E05 modelling result suits a **RecSys late-breaking or reproducibility paper**, or the **MuRS workshop** (Shashaani 2025). It becomes a RecSys main-track, CIKM short or ACM TORS paper once it holds on a second dataset. **CHIIR** (Meggetto 2023) fits if a listener study is added to test the "skipped ≠ disliked" question directly.

### Conclusion

The literature has framed skips as one signal to weight up or down. Our results suggest they are a mixture: zero-dwell artefacts, browsing at 0–5 s, content rejections from about 15 s, and "not now" skips of familiar organic tracks. Pooled studies average these and get Mei's 0.82 cosine. That reframing makes E05's real hypothesis sharper than "graded skips beat uniform skips". The claim is that a uniform skip weight is a mis-specified average, and the test is whether disentangled weights beat it on a target the logging policy cannot inflate. Prior MF results suggest the gain will be small. A null result would still be publishable if it comes with the behavioural decomposition, because Tey's warning that patterns found in exploration do not automatically become recommendation gains has so far been stated, not explained.

The second takeaway is methodological. Much of what music research reports as satiation and context effects rests on survivor-selected, event-pooled curves. Our pre-registered, per-user-paired approach, together with the withdrawn Zhou paper's lesson about fitting curves to flat data, is a contribution in its own right. Its value grows if a fixed-cohort re-analysis of Deezer's released data shows the inverted U's decline shrinking.

### (e) References

Tags: **[Full]** full text read; **[Partial]** slides, README, thesis chapter or introduction; **[Abstract]** abstract, record page or snippet only; **[Not fetched]** cited from bibliographic record; **[Informal]** not peer reviewed (blog, repo, thesis or AI-generated).

**Skip meaning and skip-aware models**
- Lamere, P. (2014). "The Skip." Music Machinery blog. [Full; Informal] https://musicmachinery.com/2014/05/02/the-skip/
- Montecchio, N., Roy, P., Pachet, F. (2020). "The skipping behavior of users of music streaming services and its relation to musical structure." *PLOS ONE* 15(9). [Full] https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7526936/
- Brost, B., Mehrotra, R., Jehan, T. (2019). "The Music Streaming Sessions Dataset." WWW. [Full] https://arxiv.org/abs/1901.09851
- Hansen, C., Hansen, C. (2019). "Modelling Sequential Music Track Skips using a Multi-RNN Approach." WSDM Cup. [Full] https://ar5iv.arxiv.org/html/1903.08408
- Jeunen, O. et al. (2019). WSDM Cup 2019 entry. [Not fetched] https://adrem.uantwerpen.be/bibrem/pubs/WSDMCupJeunen2019.pdf
- Meggetto, F., Revie, C., Levine, J., Moshfeghi, Y. (2021). "On Skipping Behaviour Types in Music Streaming Sessions." CIKM. [Full] https://strathprints.strath.ac.uk/78436/1/Meggetto_etal_CIKM2021_On_skipping_behaviour_types_in_music_streaming_sessions.pdf
- Meggetto, F. et al. (2023). "Why People Skip Music? On Predicting Music Skips using Deep Reinforcement Learning." CHIIR. [Full] https://arxiv.org/abs/2301.03881
- Mei, M. J., Bembom, O., Ehmann, A. F. (2024). "Negative Feedback for Music Personalization." UMAP. [Full] https://arxiv.org/html/2406.04488v1
- Anonymous (2026). "Is the Next Track Always Right? Testing Offline Ground Truth and Negative-Feedback Recommendations with Listeners." Zenodo. [Abstract] https://zenodo.org/records/24282785
- Seshadri, P., Knees, P. (2023). "Leveraging Negative Signals with Self-Attention for Sequential Music Recommendation." arXiv 2309.11623. [Full] https://arxiv.org/html/2309.11623
- Seshadri, P., Shashaani, S., Knees, P. (2024). "Enhancing Sequential Music Recommendation with Negative Feedback-informed Contrastive Learning." RecSys LBR. [Full] https://arxiv.org/abs/2409.07367
- Shashaani, S., Seshadri, P., Knees, P. (2025). "An Analysis of the Evolution of Music Listening Data and the Need for Task Discernment." MuRS workshop. [Full] https://repositum.tuwien.at/bitstream/20.500.12708/223058/1/Shashaani-2025-An%20Analysis%20of%20the%20Evolution%20of%20Music%20Listening%20Data%20and%20t...-vor.pdf
- Wen, H., Yang, L., Estrin, D. (2019). "Leveraging Post-click Feedback for Content Recommendations." RecSys. [Abstract + code README] https://par.nsf.gov/biblio/10348478 ; https://github.com/whongyi/post-click-contentRecSys
- Wang, Y. et al. (2023). "Learning from Negative User Feedback and Measuring Responsiveness for Sequential Recommenders." RecSys industry. [Full] https://arxiv.org/abs/2308.12256
- Pereira, B. L. et al. (2019). "Online Learning to Rank for Sequential Music Recommendation." RecSys. [Full] https://guzpenha.github.io/guzblog/assets/pdf/pereira2019recsys.pdf
- Hansen, C. et al. (2020). CoSeRNN, "Contextual and Sequential User Embeddings for Large-Scale Music Recommendation." RecSys. [Partial: thesis chapter] https://arxiv.org/pdf/2109.06736
- Lee, S., Park, J., Lee, J. (2025). "Exploiting Fine-Grained Skip Behaviors for Micro-Video Recommendation." [Full] https://arxiv.org/html/2504.03107v1
- Pan, Y. et al. (2023). "Learning and Optimization of Implicit Negative Feedback." CIKM. [Abstract] https://arxiv.org/abs/2308.13249
- Hanna, P. (2017). "Considering Durations and Replays to Improve Music Recommender Systems." [Abstract] https://arxiv.org/abs/1711.05237
- Ivanova, Frolov, Vasilev (2025). PNFRec, "Benefiting from Negative yet Informative Feedback…" RecSys. [Abstract] https://arxiv.org/abs/2508.14786
- Cheng et al. (2026). Mixed-polarity sequences with polarity gating. arXiv 2606.15252. [Abstract] https://arxiv.org/abs/2606.15252
- Park & Lee (2022). Contrastive learning with negative preference for music recommendation. [Abstract] https://arxiv.org/pdf/2207.13909
- Yi, X. et al. (2014). "Beyond clicks: dwell time for personalization." RecSys. [Abstract] https://dblp.dagstuhl.de/rec/conf/recsys/YiHZLR14.html
- Zhan, R. et al. (2022). "Deconfounding Duration Bias in Watch-time Prediction for Video Recommendation." KDD. [Abstract] https://arxiv.org/abs/2206.06003
- CWM (2024), counterfactual watch model. KDD. [Abstract] https://ar5iv.labs.arxiv.org/html/2406.07932
- US Patent 11868391 (soft vs hard skips). [Abstract; Informal] https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11868391
- US Patent 10922351, "Dynamic feedback in a recommendation system." [Abstract; Informal] https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10922351

**Satiation, repeat consumption and relistening**
- Anderson, A., Kumar, R., Tomkins, A., Vassilvitskii, S. (2014). "The dynamics of repeat consumption." **WWW** (not KDD). [Partial: slides only] https://www.cs.toronto.edu/~ashton/slides/repeat-consumption-www2014-slides.pdf
- Benson, A. R., Kumar, R., Tomkins, A. (2016). "Modeling user consumption sequences." WWW. [Full] https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf
- Kapoor, K. et al. (2015). "Just in time recommendations: modeling the dynamics of boredom in activity streams." WSDM. [Abstract] https://experts.umn.edu/en/publications/just-in-time-recommendations-modeling-the-dynamics-of-boredom-in-/
- Kapoor, K. et al. (2013). "Measuring spontaneous devaluations in user preferences." [Abstract] https://conservancy.umn.edu/signposting/describedby/2c3fe6f2-0394-46a0-87a4-3b4e19385879
- Kotzias, D., Lichman, M., Smyth, P. (2019). "Predicting consumption patterns with repeated and novel events." IEEE TKDE. [Abstract] https://dblp.dagstuhl.de/rec/bibtex/journals/tkde/KotziasLS19
- Ren, P. et al. (2019). "RepeatNet." AAAI. [Abstract] https://arxiv.org/abs/1812.02646
- Du, N. et al. (2015). "Time-sensitive recommendation from recurrent user activities." NIPS. [Abstract] https://papers.nips.cc/paper_files/paper/2015/hash/136f951362dab62e64eb8e841183c2a9-Abstract.html
- Reiter-Haas, M. et al. (2021). "Predicting music relistening behavior using the ACT-R framework." RecSys LBR. [Full] https://arxiv.org/html/2108.02138v2
- Tran, V.-A. et al. (2024). "Transformers meet ACT-R" (PISA). RecSys. [Full, mostly] https://arxiv.org/html/2408.16578v1
- Tran, V.-A. et al. (2025). "Beyond the past: Leveraging Audio and Human Memory for Sequential Music Recommendation." RecSys. [Abstract] https://arxiv.org/abs/2507.17356
- Sguerra, B., Tran, V.-A., Hennequin, R. (2022). "Discovery dynamics: leveraging repeated exposure for user and music characterization." RecSys LBR. [Full] https://ar5iv.labs.arxiv.org/html/2210.16226
- Sguerra, B., Tran, V.-A., Hennequin, R. (2023). "Ex2Vec: characterizing users and items from the mere exposure effect." RecSys. [Full] https://ar5iv.labs.arxiv.org/html/2311.10635
- Sguerra, B. et al. (2025). "Uncertainty in repeated implicit feedback as a measure of reliability." UMAP. [Full] https://arxiv.org/html/2505.02492
- Bornstein, R. F. (1989). "Exposure and affect: overview and meta-analysis of research, 1968–1987." *Psychological Bulletin*. [Abstract] https://proquest.com/docview/614332207
- Chmiel, A., Schubert, E. (2017). "Back to the inverted-U for music preference." *Psychology of Music*. [Abstract] https://researchers.westernsydney.edu.au/en/publications/back-to-the-inverted-u-for-music-preference-a-review-of-the-liter/
- Madison, G., Schiölde, G. (2017). Repeated listening and liking. *Frontiers in Neuroscience*. [Abstract] https://pmc.ncbi.nlm.nih.gov/articles/PMC5374342
- Szpunar, K. K., Schellenberg, E. G., Pliner, P. (2004). Liking and memory for musical stimuli. [Abstract] https://pubmed.ncbi.nlm.nih.gov/14979811/
- Galak, J., Kruger, J., Loewenstein, G. (2011). "Is variety the spice of life?" *Judgment and Decision Making*. [Abstract] https://dlab.sauder.ubc.ca/sjdm/journal/11/10624/jdm10624.html
- Galak, J., Kruger, J., Loewenstein, G. (2013). "Slow down!" *Journal of Consumer Research*. [Abstract] https://ideas.repec.org/a/oup/jconrs/doi10.1086-666597.html
- Barrett, F. S. et al. (2010). "Music-evoked nostalgia." *Emotion*. [Abstract] https://www.southampton.ac.uk/~crsi/Barrett,%20grimm,%20Robins,%20Wildschut,%20Sedikides,%20&%20Janata,%202010,%20Emotion.pdf
- Krumhansl, C. L., Zupnick, J. A. (2013). Cascading reminiscence bumps. [Abstract, via review] https://pmc.ncbi.nlm.nih.gov/articles/PMC5380754
- Figueiredo, F. et al. (2016). SWIFT-FLOWS. ISMIR. [Abstract] https://www.cs.purdue.edu/homes/ribeirob/pdf/ismir2016-musictraj.pdf

**Organic vs algorithmic listening and exposure bias**
- Anderson, A., Maystre, L., Mehrotra, R., Anderson, I., Lalmas, M. (2020). "Algorithmic Effects on the Diversity of Consumption on Spotify." WWW. [Full] https://www.cs.utoronto.ca/~ashton/pubs/alg-effects-spotify-www2020.pdf
- Villermet, Q. et al. (2021). "Follow the guides: disentangling human and algorithmic curation in online music consumption." RecSys. [Full] https://arxiv.org/pdf/2109.03915
- Shakespeare, D., Roth, C. (2021). "Tracing Affordance and Item Adoption on Music Streaming Platforms." ISMIR. [Full] https://arxiv.org/html/2109.03538v2
- Matrosova, K. et al. (2024). "Do Recommender Systems Promote Local Music?" RecSys. [Full] https://arxiv.org/html/2408.16430
- Deezer-RecSys25 dataset. Zenodo 17154089. [Abstract] https://zenodo.org/records/17154089
- Gruson, A. et al. (2019). "Offline Evaluation to Make Decisions About Playlist Recommendation Algorithms." WSDM. [Full] https://pchandar.github.io/files/papers/Gruson2019.pdf
- McInerney, J. et al. (2018). "Explore, Exploit, and Explain." RecSys. [Abstract] https://dblp.org/rec/conf/recsys/McInerneyLHHBGM18
- Chaney, A. J. B., Stewart, B. M., Engelhardt, B. E. (2018). "How Algorithmic Confounding in Recommendation Systems Increases Homogeneity and Decreases Utility." RecSys. [Abstract] https://arxiv.org/abs/1710.11214
- Saito, Y. et al. (2020). "Unbiased Recommender Learning from Missing-Not-At-Random Implicit Feedback." WSDM. [Abstract] https://arxiv.org/abs/1909.03601
- Schnabel, T. et al. (2016). "Recommendations as Treatments." ICML. [Not fetched] https://arxiv.org/abs/1602.05352
- Liang, D. et al. (2016). "Modeling User Exposure in Recommendation." WWW. [Not fetched] https://arxiv.org/abs/1510.07025
- Marlin, B., Zemel, R. (2009). "Collaborative Prediction and Ranking with Non-Random Missing Data." RecSys. [Not fetched] https://doi.org/10.1145/1639714.1639717

**Yambda and datasets**
- Ploshkin, A., Tytskiy, V. et al. (2025). "Yambda-5B." RecSys resource track. [Full] https://arxiv.org/html/2505.22238
- Yambda dataset card and HF discussions #10, #14, #15, #18, #19–#24. [Full; maintainer statements Informal] https://huggingface.co/datasets/yandex/yambda ; https://huggingface.co/datasets/yandex/yambda/discussions
- Yambda Kaggle mirror. https://www.kaggle.com/datasets/ploshkin/yambda
- **Pith review of Yambda (7 Aug 2026), generated by an AI model ("deepseek-v4-flash") and not human-checked. Use only as an audit checklist, not as evidence.** [Informal; AI-generated] https://pith.science/paper/2505.22238
- Tey (2026). "Behavior-aware enhancement of music recommender systems." NTU undergraduate project. [Abstract/summary; Informal] https://dr.ntu.edu.sg/bitstreams/7be3a90b-4166-4204-9ceb-a0178f8b034f/download
- Lambdaderta/tlab_recsys (T-Lab test case). [Partial: README; Informal] https://github.com/Lambdaderta/tlab_recsys
- Arubad/Reccomendation_system (HookSeq). [Partial: README; Informal] https://github.com/Arubad/Reccomendation_system
- Kushagra514/encore. [Abstract; Informal] https://github.com/Kushagra514/encore
- Chen, L. (2026). "Familiarity-Aware Score Adjustment for Recommendation: An Empirical Study Across Five Tasks." arXiv 2612.07549. [Abstract] https://arxiv.org/abs/2612.07549
- Matveev et al. (2026). "Session-Level Optimization for Large-Scale Retrieval using REINFORCE with Multi-Step Off-Policy Correction." arXiv 2607.02818. [Abstract] https://arxiv.org/abs/2607.02818
- Jindal, Di Benedetto, Stein (2026). "Why One Size Doesn't Fit All: Improving Music Discovery and Familiar Listening with Specialized Models." WSDM. [Abstract/metadata] https://doi.org/10.1145/3779211.3793165
- OpenAlex citing-works query for Yambda. https://api.openalex.org/works?filter=cites:W4414034785|W4414887411
- MSSD withdrawal notice (AIcrowd, July 2024). https://discourse.aicrowd.com/t/is-the-data-not-available-anymore/10499
- Deezer repeat-listening dataset, Zenodo 13890194. [Abstract] https://zenodo.org/records/13890194
- VK-LSVD (2026). WWW. [Full, HTML v2] https://arxiv.org/html/2602.04567v2 ; https://huggingface.co/datasets/deepvk/VK-LSVD
- KuaiRec (2022). [Not fetched] https://arxiv.org/abs/2202.10842
- Music4All-Onion. Zenodo 6609677. [Abstract] https://zenodo.org/record/6609677
- ListenBrainz Listens Dataset (ISMIR 2024). [Abstract] https://ismir2024program.ismir.net/poster_317.html
- LFM-2b dataset page (withdrawn). https://www.cp.jku.at/datasets/LFM-2b/
- Zvuk dataset (as used in arXiv 2509.09682). [Abstract] https://arxiv.org/pdf/2509.09682

**Methodological pitfalls**
- Lerman, K. (2018). "Computational social scientist beware: Simpson's paradox in behavioral data." *J. Computational Social Science* 1:49–58. [Full] https://arxiv.org/abs/1710.08615
- Alipourfard, N., Fennell, P. G., Lerman, K. (2018). "Using Simpson's paradox to discover interesting patterns in behavioral data." ICWSM. [Abstract] https://arxiv.org/abs/1805.03094
- Jadidinejad, A. H., Macdonald, C., Ounis, I. (2021). "The Simpson's paradox in the offline evaluation of recommendation systems." ACM TOIS. [Abstract] https://arxiv.org/abs/2104.08912
- Prost, F. et al. (2022). "Simpson's paradox in recommender fairness." [Partial: introduction] https://arxiv.org/pdf/2210.07755
- **Zhou, C. (2026). "Simpson's paradox in behavioral curves: how aggregation distorts parametric models of user dynamics." arXiv 2605.11017. WITHDRAWN (v2, 23 July 2026): the central result did not reproduce. Do not cite as support.** [Abstract + withdrawal notice] https://arxiv.org/abs/2605.11017
- Bakshy, E., Eckles, D. (2013). "Uncertainty in online experiments with dependent data." KDD. [Abstract] https://arxiv.org/abs/1304.7406
- Deng, A., Knoblich, U., Lu, J. (2018). "Applying the delta method in metric analytics." KDD. [Abstract] https://arxiv.org/abs/1803.06336v2
- Dmitriev, P., Gupta, S., Kim, D. W., Vaz, G. (2017). "A dirty dozen: twelve common metric interpretation pitfalls in online controlled experiments." KDD. [Summary] https://blog.acolyer.org/2017/09/25/a-dirty-dozen-twelve-common-metric-interpretation-pitfalls-in-online-controlled-experiments/
- Ihemelandu, N., Ekstrand, M. D. (2021). "Statistical inference: the missing piece of RecSys experiment reliability discourse." [Abstract] https://arxiv.org/pdf/2109.06424
- Ihemelandu, N., Ekstrand, M. D. (2023). "Inference at scale." SIGIR. [Abstract] https://arxiv.org/abs/2305.02461v2
- Ihemelandu, N., Ekstrand, M. D. (2024). "Multiple testing for IR and recommendation system experiments." ECIR. [Abstract] https://doi.org/10.1007/978-3-031-56063-7_37
- Sakai, T. (2014). "Statistical reform in information retrieval?" SIGIR Forum. [Abstract] https://bibbase.org/network/publication/sakai-statisticalreformininformationretrieval-2014
- Urbano, J., Lima, H., Hanjalic, A. (2019). "Statistical significance testing in information retrieval." SIGIR. [Abstract] https://arxiv.org/pdf/1905.11096
- Ferrari Dacrema, M., Cremonesi, P., Jannach, D. (2019). "Are we really making much progress?" RecSys. [Abstract] https://arxiv.org/abs/1907.06902 ; TOIS follow-up https://ar5iv.labs.arxiv.org/html/1911.07698
- Robins, J. M., Hernán, M. A., Brumback, B. (2000). "Marginal structural models and causal inference in epidemiology." *Epidemiology*. [Abstract] https://www.stat.ubc.ca/~john/papers/RobinsEpi2000.pdf
- Hernán, M. A., Robins, J. M. *Causal Inference: What If*. [Partial: table of contents] https://www.hsph.harvard.edu/miguel-hernan/wp-content/uploads/sites/1268/2024/04/hernanrobins_WhatIf_26apr24.pdf
- Cole, S. R., Hernán, M. A. (2008). "Constructing inverse probability weights for marginal structural models." *Am J Epidemiol*. [Abstract] https://pmc.ncbi.nlm.nih.gov/articles/PMC2732954
- Montgomery, J. M., Nyhan, B., Torres, M. (2018). "How conditioning on posttreatment variables can ruin your experiment." *AJPS*. [Abstract] https://ajps.org/2019/06/10/conditioning-on-posttreatment-variables-can-ruin-your-experiment/
- Ji, Y., Sun, A., Zhang, J., Li, C. (2023). "A critical study on data leakage in recommender system offline evaluation." ACM TOIS. [Abstract] https://arxiv.org/abs/2010.11060v4
- Sun, A. (2023). "Take a fresh look at recommender systems from an evaluation standpoint." SIGIR. [Abstract] https://arxiv.org/abs/2210.04149v2
- Dagstuhl Seminar 23031 report (2023). [Abstract] https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume13/issue01/23031/html/DagRep.13.1.68/DagRep.13.1.68.html
- Beel, J. et al. (2023). Results-blind reviewing in recommender-systems research. [Abstract: title only] https://isg.beel.org/pubs/2023-Results-Blind-Reviewing-Beel-et-al.pdf

*Note on a conflict between source notes.* One note attributes a hazard model of artist return to Discovery Dynamics (Sguerra 2022). The full-text reading shows that paper uses a probit on P(≥30 s). The hazard model is Kapoor et al. 2013, and this report follows the full-text reading.

---

## Part 2 — Hidden States, Hazards and Provenance Sharpen E05

Four adjacent literatures point to the same practical lesson for our Yambda-50M work. Model the listener's state and each play's provenance explicitly, and estimate everything on units that are still at risk. The patterns we have already explained away (the feed-vs-organic decay asymmetry, 7-day satiation) came from conditioning on outcomes, and these literatures show how to stop doing that. **None of them offers a ready-made way to separate context skips from taste skips without labels.** Spotify measured listening intent only through surveys. No published HMM treats skips as emissions of a listening mode. No music paper fits an inhibitory point process with censoring handled. No paper formally analyses causal identification from plays plus a source flag. What the literatures do offer is validated components:

- **ACT-R activation**, a cheap and strong familiarity covariate (PISA, Ex2Vec);
- **right-censored hazards**, both discrete-time and Hawkes (Jing & Smola, Du et al.), validated on Last.fm-1K;
- **survivorship tools**: Kurland–Heagerty estimands and Benson's null model;
- **provenance and surrogacy tests** for the organic flag (Shakespeare & Roth; Maystre et al.);
- **evidence that discovery is its own task**: Jindal et al. show on Yambda-5B that the largest gains are at artist level (**+111.5% NDCG@100**).

The highest-value next steps are cheap and should come **before** the E05 sweep:

1. a provenance audit of the Never-Completed Organic Discovery target, i.e. how many "organic discoveries" were seeded by a feed play;
2. a null-simulation calibration of our survival and satiation pipelines;
3. adding ACT-R and artist-novelty baselines to the pre-registered E05 comparison set.

Session HMMs, signed-kernel Hawkes models and target-trial emulation come later. Each is specified below with a pre-registrable go/no-go rule. Expect small effects. The only randomised evidence on organic spillover (Spotify podcasts) found **+10.47%** on organic surfaces, and it faded once exposure stopped. ALS-type models gained nothing from discovery-specific training.

*Scope and reading status.* This part covers four areas that Part 1 did not: (1) latent intent and user state; (2) point-process, survival and memory models of return; (3) causal designs for the effect of exposure; (4) discovery and novelty-seeking. Part 1 already covers skip taxonomies (Meggetto 2021/2023, Lamere, Montecchio), Benson's survivorship result, Deezer's inverted U and the E05 baseline tiers. Those appear here only as brief cross-references. Paper tables tag reading depth as **Full**, **Partial**, **Abstract** (abstract, record or snippet only) or **Informal** (slides, press, blog). Numbers in the text come from Full or Partial sources unless the text says otherwise. Cost estimates for experiments are our own engineering estimates, not figures from the sources. They assume the 8 GB M1 for small jobs, Kaggle CPU or GPU sessions for larger ones, and at most five parallel Kaggle jobs. Every experiment follows the project rules: settings are chosen on the validation split only, each chosen model is evaluated once on test, a difference counts only if `paired_ci` excludes zero, random-training models are averaged over seeds, and the selection rule is written down before the sweep.

### Spotify measured intent by survey; nobody infers listening mode from logs

#### Intent changes what an interaction means, but only surveys have observed it

The best-evidenced work on listening intent comes from Spotify Home. Mehrotra et al. joined an in-app survey (one intent per session plus a 1–5 satisfaction rating) to behaviour logs. They fitted a multi-level hierarchical model in which intent decides how temporal, downstream, surface-level and derivative signals map to satisfaction ([Mehrotra et al. 2019, WWW](https://dblp.org/rec/conf/www/MehrotraLKLH19)). Their full text was not reachable. The design details come from a replication that describes it at length: about 3M US iPhone users were sampled, 4.5% responded and 8 music intents were identified. Music users "explore by playing" in a "blind exploration phase", listening without much interaction ([Bénédict et al. 2023, TORS](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/benedict-2023-intent-satisfaction.pdf)). A Spotify slide deck splits Home intents into **passive** (quick access to saved music, mood or activity, background) and **active** (discover, explore an artist). It claims intent improves satisfaction inference by 20%, a figure that appears only in the slides ([Lalmas, SlideShare](https://www.slideshare.net/mounialalmas/recommending-and-searching-spotify)).

The replication on Videoland (about 1M users, 3% response) found that intent matters less for video than for music. **Unsatisfied users are "more prone to reveal their intent via behavioral data"**, which suggests intent is most recoverable from logs exactly where skips happen. The authors name the extension we need: model intent "as latent hierarchical effects" so that satisfaction can be predicted "given behavioral data and unobserved intent". Their code is public ([Bénédict et al. 2023](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/benedict-2023-intent-satisfaction.pdf)).

Context work points the same way. Session-level context (time of day, device) and recent consumption beat static preference in CoSeRNN ([Hansen et al. 2020](https://researchprofiles.ku.dk/da/publications/contextual-and-sequential-user-embeddings-for-large-scale-music-r/)). Context-grouped sessions differ in focus, skipping and mood change ([Hausberger et al. 2025](https://hcai.test.cp.jku.at/publications/2025_06_umap_context/), abstract only).

Latent-state models of music listening do exist, but their hidden states encode **taste drift**, not listening mode. Sahoo et al.'s HMM for collaborative filtering (evaluated partly on Last.fm) and Eskandanian & Mobasher's change-point HMM both detect preference change ([Sahoo et al. 2012](https://www.aminer.org/pub/53e9b828b7602d97043e037e/a-hidden-markov-model-for-collaborative-filtering); [Eskandanian & Mobasher 2018](https://arxiv.org/abs/1810.00272)). Li et al.'s mixture HMM reaches MAP@10 0.140 against 0.128 for a plain HMM on a Kaggle artist-sequence task. It does not interpret its states and reports no significance test ([Li et al. 2018](https://ar5iv.labs.arxiv.org/html/1809.00842)). The researchers found **no HMM or switching state-space model whose hidden states are lean-back vs lean-in modes with skips or completions as emissions**. The search was capped at about 40 tool calls, so this is "not found", not "does not exist".

Two further results bear on skip modelling. Dragone et al. replaced the fixed "≥30 s = positive" bandit reward with rewards learned from streaming-time distributions of user × content co-clusters, and **expected stream rate rose by over 25%** ([Dragone et al. 2019, WWW](https://dblp.org/rec/conf/www/DragoneML19.html), abstract only). Donier models within-track skips as a Poisson process with a **U-shaped intensity**: high initially, low mid-song with spikes at musical events, then rising toward the end. The shape holds across genres and across platform-recommended vs other plays ([Donier, arXiv 2005.06987](https://ar5iv.labs.arxiv.org/html/2005.06987)).

| Paper | Data | Method | Key numbers | Code | Read |
|---|---|---|---|---|---|
| Mehrotra, Lalmas, Kenney, Lim-Meng, Hashemian, WWW 2019 | Spotify Home, ~3M surveyed users | Hierarchical satisfaction model with intent | 8 intents; "+20%" from intent (slides only) | No | Abstract (details via replication) |
| Bénédict, Odijk, de Rijke, TORS 2023 | Videoland, ~1M users | LR, XGBoost, per-intent Bayesian multilevel | Explorative vs decisive intents; unsatisfied users reveal intent | [rtlnl/streaming-intent-model](https://github.com/rtlnl/streaming-intent-model) | Full |
| Garcia-Gathright et al., SIGIR 2018 | Spotify discovery | Interviews, clustering, survey, modelling | Goals, deviation from habit and peak interactions predict discovery satisfaction | No | Abstract |
| Volokhin & Agichtein, CHIIR 2018 | Daily-activity listening intents | Short paper | Citation confirmed only | No | Metadata |
| Hansen et al. (CoSeRNN), RecSys 2020 | Spotify | Global embedding + RNN session offset | "Upwards of 10%" over the state of the art | [spotify-research/cosernn](https://www.github.com/spotify-research/cosernn) | Abstract |
| Marey, Sguerra, Moussallam (PACE), CHIIR 2024 | Deezer | Periodic multichannel consumption embeddings | Predicts activities | Not found | Abstract |
| Hausberger, Parada-Cabaleiro, Schedl, UMAP 2025 | 216 sessions | Context-grouped comparison | Skipping, focus and mood differ by context | No | Abstract |
| Sahoo, Singh, Mukhopadhyay, MISQ 2012 | Blogs, Netflix, Last.fm | HMM with NB-multinomial emissions | Beats baselines when preferences shift | No | Abstract |
| Eskandanian & Mobasher, RecSysKTL 2018 | Music streaming | HMM change points + NMF | — | No | Abstract |
| Li, Choi, Fu, Lin, 2018 | Kaggle artist sequences (972,972 users) | Mixture HMM + CF | MAP@10 0.140 vs 0.128 | No | Full |
| Dragone, Mehrotra, Lalmas, WWW 2019 | Spotify | Co-cluster-specific reward thresholds | Stream rate +25% | No | Abstract |
| Donier, arXiv 2005.06987 | Spotify | Inhomogeneous Poisson skip hazard | U-shaped, universal across contexts | No | Full |
| Lex et al., FnTIR 2021 (survey) | — | Psychology-informed RS taxonomy | Memory (ACT-R) is the only mature music construct | — | Full (§2) |

#### Why the acoustic-distance null was predictable

Part 1 reported that skipping is mostly session momentum: removing audio features from a skip predictor changed nothing (Meggetto 2023). The intent literature adds the reason. The signal that tells a context skip from a taste skip lives in **behavioural persistence and later re-exposure**, not in content. Lex et al.'s survey confirms that among psychological constructs, only memory (ACT-R recency × frequency) has a mature computational model for music. Mood and focus are inferred only from external text or self-report ([Lex et al. 2021](https://dominikkowald.info/documents/2021fnt_psych.pdf)).

So the literature supports four label-free identification levers, none validated for this purpose:

- temporal persistence of skipping within a session;
- what happens when the same track or artist comes back later (completion vs avoidance or dislike);
- the `is_organic` flag as an observed proxy for passive vs active channel;
- skip timing within the track (Donier's early-decay zone vs event spikes).

Yambda supports all four. Its `played_ratio_pct` has 1% granularity. Timestamps keep relative order at 5-second resolution over about 11 months. A single global offset is subtracted, so all users share the same relative clock ([Yambda paper v2](https://arxiv.org/html/2505.22238v2)). That shared offset makes it possible, untested, to recover an approximate daily phase from the aggregate activity trough.

#### Experiments for latent intent and user state

**I1. Skips in bursts vs isolated skips.** This is the cheap persistence test that decides whether I2 is worth building.

| Field | Specification |
|---|---|
| Hypothesis | A skip inside a run of skips (a browsing state) carries a **smaller** organic-return penalty than an isolated skip in the same E02 cell (dwell bucket × familiarity × source). |
| Data | Listens with `played_ratio_pct`, `is_organic`, timestamps. Sessions split at a 30-min gap, with a 1-h sensitivity run (Jing & Smola's convention). Outcome as in E02: 30-day organic return to the track. |
| Method | Skip-run length within ±3 plays in the session. Logistic model of organic return on E02 cells + run-length indicator + user fixed effects (so skipper-type users don't drive the contrast). User-clustered bootstrap. |
| Go/no-go | **Go** if isolated-minus-burst return difference > 0 with CI excluding zero in the 1–49% bucket in both source strata, and it survives the 1-h session gap. **No-go**: drop persistence as a skip-weight dimension and shelve I2. |
| Cost | One columnar pass + a logistic fit: under 30 min on a Kaggle CPU session. Develop locally on a sample. |
| Risk | Between-user confounding if fixed effects are omitted; the session definition is arbitrary; run length correlates with dwell. Replicate session-type proportions on the MSSD mini sample as a music second-dataset check. |

**I2. Session HMM of listening modes, validated on re-exposure.** Build only if I1 passes.

| Field | Specification |
|---|---|
| Hypothesis | A 2–4-state HMM over plays gives each skip a posterior P(browsing or lean-back mismatch). This posterior predicts the **re-exposure outcome** (a later completion vs a repeated skip or dislike of the same track or artist) better than E02 cells + I1 run length. |
| Data | I1 data plus likes/dislikes, ACT-R activation (S2) and audio-embedding novelty relative to the session. |
| Method | Encode each play as one categorical symbol: played_ratio bin {0, 1–4, 5–29, 30–49, 50–99, ≥100} × organic × new/repeat × gap bin (≤96 symbols). Fit a categorical HMM on a 2k-user training subsample. Choose K on validation users by held-out log-likelihood per event, with 3 random restarts per K. An IO-HMM variant uses `is_organic` as an input rather than an emission. Posterior features feed a logistic re-exposure model. Censoring of the re-exposure outcome is handled with S3's hazard machinery. |
| Go/no-go | **Go** if (a) the best K ≥ 2 beats K = 1 on validation held-out log-likelihood, (b) the posterior lowers held-out log-loss of the re-exposure outcome vs E02 + I1 with `paired_ci` excluding zero, and (c) the states are stable across restarts. Only then build a state-weighted skip arm for a post-E05 experiment. |
| Cost | Estimated 1–2 h per (K, seed) fit on a 10M-event subsample on Kaggle CPU; 3 K values × 3 seeds fit within the 5-job limit across two waves. |
| Risk | The states may just recode `is_organic`, so compare against a two-state "organic/feed" baseline. Label switching across restarts. Dislikes cover only users who press dislike (Part 1 caveat). |

**I3. Dragone-style normalised dwell as an E05 arm.**

| Field | Specification |
|---|---|
| Hypothesis | Measuring a skip relative to the user's own played_ratio distribution within source × audio cluster improves NCOD Recall@20 over raw dwell buckets. |
| Data | `played_ratio_pct`, `is_organic`, audio embeddings (k-means, k = 32 on training items). |
| Method | Empirical percentile of each play within (user, source, cluster), shrunk to (user, source) for cells with fewer than 20 plays. The 0% bucket stays separate (Part 1 found it behaves differently). Run as one more arm in the E05 sweep under the same pre-registered rule. |
| Go/no-go | **Go** if validation Recall@20 beats the best raw-dwell E05 arm with `paired_ci` excluding zero. Otherwise report the null. |
| Cost | Negligible beyond one more E05 arm. |
| Risk | Sparse cells for light users; one extra comparison adds to multiplicity, so declare it before the sweep. |

### Censoring-aware hazards turn satiation into a testable coefficient

#### Hawkes and survival models already run on our kind of data

Two return-time models were evaluated on **Last.fm-1K**, the dataset of our main project, and both handle right-censoring in the likelihood.

Du et al. model each user-artist pair as a Hawkes process: λ_ui(t) = λ⁰_ui + α_ui Σ exp(−(t − t_j)/σ), with nuclear-norm low-rank base and excitation matrices. The fit is convex and linear-time in data size. It was evaluated on 1,000 Last.fm users, 3,000 artists and more than 1M events, beating the survival baseline STiC on next-item rank and return-time MAE ([Du et al. 2015, NeurIPS](https://proceedings.neurips.cc/paper/2015/hash/136f951362dab62e64eb8e841183c2a9-Abstract.html); [text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2015/timesensitive_recommendation_from_recurrent_user_activities__2b72a52e.txt)).

Jing & Smola's Neural Survival Recommender outputs a time-varying hazard from an LSTM and treats right-censored gaps as exp(−∫λ). On Last.fm-1K, return-time MAE was **14.66 h against 15.64 h for a per-user Hawkes model** and 17.12 h for Poisson, and Recall@15 was 0.247 against 0.213 for HRM. Their tuning protocol is undocumented and no intervals are reported, so under our rules the NSR-vs-Hawkes gap is unverified ([Jing & Smola 2017, WSDM](https://cseweb.ucsd.edu/classes/fa17/cse291-b/reading/p515-jing.pdf)).

Kapoor et al. used Cox proportional hazards for return time, citing censoring and covariates as its advantages ([Kapoor et al. 2014, KDD](https://bibtex.github.io/KDD-2014-KapoorSSY.html), abstract only). Spotify has a WWW 2022 paper on survival models for engagement in online experiments, but only its metadata was retrieved ([Chandar et al. 2022](https://dblp.org/rec/conf/www/ChandarTMPSWCLJ22)).

Neural TPPs (RMTPP, NHP, SAHP, THP, intensity-free) are packaged in EasyTPP ([Xue et al. 2024, ICLR](https://arxiv.org/abs/2307.08097)). None has been validated on music repeat listening.

The decisive benchmark is sobering. In Ex2Vec's Deezer experiment, the Hawkes-plus-CF model SLRC scored **57.5–58.2% balanced accuracy**, about the same as ACT-R base-level and **below a "previous exposure" heuristic at 59.88%**. Ex2Vec reached 64.27% ([Sguerra et al. 2023](https://ar5iv.labs.arxiv.org/html/2311.10635)). Any new temporal model must beat plain recency first.

ACT-R is the cheapest strong prior. Base-level activation B = ln Σ (t − t_j)^−d is O(1) per update with a fixed d. Reiter-Haas et al. showed it predicts relistening, and co-occurrence and familiarity components improve R-precision further ([Reiter-Haas et al. 2021](https://arxiv.org/html/2108.02138v2), abstract only). PISA puts ACT-R weights inside Transformer attention. The learned partial-matching weights went to zero and the **base-level weights were the largest**. NDCG was 12.16% vs 9.18% on Last.fm and 11.20% vs 10.22% on Deezer, with code and the Deezer data released ([Tran et al. 2024, RecSys](https://arxiv.org/html/2408.16578v1)).

**ACT-R activation only rises with recency and frequency**, so neither it nor Du's pure-excitation Hawkes can express satiation. To express satiation, a model needs either a signed kernel or a free-sign covariate. The System-2 paper's two-timescale Hawkes (fast "moreish" vs slow "utility" kernels) is identifiable only when the two decay rates differ. It has been validated only on synthetic data ([Agarwal et al. 2024](https://arxiv.org/html/2406.01611v1)).

| Paper | Data | Method | Key numbers | Code | Read |
|---|---|---|---|---|---|
| Du, Wang, He, Sun, Song, NeurIPS 2015 | Last.fm 1k users/3k artists; Tmall; MIMIC II | Low-rank Hawkes per pair, convex | Beats STiC on rank and return MAE | Not found | Full |
| Du et al. (RMTPP), KDD 2016 | Non-music | RNN intensity | First widely used neural TPP | [tf_rmtpp](https://www.github.com/musically-ut/tf_rmtpp) (community) | Abstract |
| Xue et al. (EasyTPP), ICLR 2024 | 5 benchmarks | Library of 8 neural TPPs | — | [mirror](https://github.com/Anonymous0006/EasyTPP) | Abstract |
| Wang, Zhang, Ma et al. (SLRC), WWW 2019 | 4 datasets | Hawkes + CF, item short-term/lifetime effects | 57.5–58.2% BA in Ex2Vec benchmark | Unverified (ReChorus?) | Abstract |
| Agarwal, Usunier, Lazaric, Nickel, arXiv 2024 | Synthetic | Two-kernel Hawkes, identifiability proof | Needs β¹ ≠ β² | None | Full |
| Jing & Smola, WSDM 2017 | **Last.fm-1K**; Tianchi | LSTM hazard, right-censoring | MAE 14.66 vs 15.64 (Hawkes) h; Recall@15 0.247 | Not found | Full |
| Kapoor, Sun, Srivastava, Ye, KDD 2014 | Likely Last.fm (per Benson) | Cox PH return time | Beats regression/classification | Not found | Abstract |
| Kapoor, Subbian, Srivastava, Schrater, WSDM 2015 | Unverified | HSMM, sensitisation vs boredom states | Better revisit-time prediction | Not found | Abstract |
| Chandar et al. (Spotify), WWW 2022 | Spotify experiments | Survival models for engagement | — | Not found | Metadata |
| Reiter-Haas et al., RecSys 2021 LBR | Music | Five ACT-R components | Co-occurrence + familiarity improve R-precision | [socialcomplab](https://arxiv.org/html/2108.02138v2) (reported) | Abstract |
| Sguerra, Tran, Hennequin (Ex2Vec), RecSys 2023 | Deezer, 3.6k users/878 items | ACT-R decay inside inverted-U interest | BA 64.27 vs 59.88 heuristic | [deezer/ex2vec](https://github.com/deezer/ex2vec) | Full |
| Tran, Salha-Galvan, Sguerra, Hennequin (PISA), RecSys 2024 | Last.fm; Deezer 3.4M users | ACT-R-guided Transformer | NDCG 12.16 vs 9.18 (Last.fm) | [deezer/recsys24-pisa](https://github.com/deezer/recsys24-pisa) | Full (first 100k chars) |
| Benson, Kumar, Tomkins, WWW 2016 | **Last.fm-1K** and others | Copying model, no boredom | Final gap ≈3.5× first gap, reproduced by the null | Not checked | Full |
| Kurland et al., Stat Sci 2009 | Biostatistics | Unconditional / partly / fully conditional estimands | — | — | Partial |
| Wen, Muniz Terrera, Seaman, 2017 | Biostatistics | MI vs likelihood vs IPW vs AIPW for partly conditional | Each unbiased only under its own assumptions | — | Partial |

#### Benson's artefact is the precedent for our migration finding

Benson et al. proved that growing gaps before abandonment arise from **conditioning on an extinction event**, with no boredom mechanism in the model ([Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf); Part 1). Ex2Vec's repetition classes are defined by each pair's *total* repeat count, which is a future outcome. Its only censoring adjustment is truncating the last 20% of the window ([Sguerra et al. 2023](https://ar5iv.labs.arxiv.org/html/2311.10635)).

Biostatistics supplies the missing vocabulary:

- **Unconditional estimands** treat post-dropout values as if they existed.
- **Partly conditional estimands** average among units still active at time t. They are "serial cross-sectional snapshots", not individual trajectories.
- **Fully conditional estimands** stratify by dropout time, which is what Ex2Vec's classes do.

IPW reweights observed units to stand in for those censored ([Kurland et al. 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2812934)), and augmented IPW adds robustness ([Wen et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5971107/)). For us, **"stopped playing the artist" is the terminal event**, part of the outcome. The end of the data window or user churn is censoring. The honest satiation test is therefore the hazard of the next play given history up to t, estimated over all pairs at risk at t. Trajectories aligned to the last play do not give that test.

#### Experiments for return, engagement and memory

**S1. Null-model calibration of every existing pipeline.**

| Field | Specification |
|---|---|
| Hypothesis | Our satiation (E03), decay-asymmetry, nostalgia-bounce and skip-return pipelines produce near-zero effects on data with no psychological mechanism. |
| Data | Yambda-50M listens. Null A: shuffle play timestamps within user, preserving activity volume. Null B: Benson's copying model fitted to Yambda's repeat rate. |
| Method | Rerun each pipeline unchanged on 20 replicates of each null. |
| Go/no-go | A published effect stands if the real estimate lies outside the 95% range of the null replicates. If any null reproduces ≥50% of a real effect's magnitude, that analysis must be redesigned before it is written up. |
| Cost | 40 reruns of existing code: roughly 1–2 h of Kaggle CPU, split across two jobs. |
| Risk | Null A also destroys session structure, which makes it too weak for I1-type analyses. Null B needs a fitted copying model. Report both. |

**S2. ACT-R activation replaces raw familiarity counts.**

| Field | Specification |
|---|---|
| Hypothesis | (a) Activation explains E02's skip × familiarity interaction better than count bins. (b) An activation ranker is a strong E05 baseline for the heard-but-never-completed candidate pool. |
| Data | Timestamps and plays. Compute activation from all-source plays and from organic-only plays. |
| Method | B = ln Σ (t − t_j)^−0.5, with t in hours and d fixed at 0.5 a priori (the ACT-R and PISA default). (a) Refit the E02 organic-return model with activation deciles and compare held-out log-loss. (b) Add an activation-only ranker and an activation + ItemKNN blend to E05 Tier 3. |
| Go/no-go | (a) **Go** if held-out log-loss falls with `paired_ci` excluding zero. (b) The arm is a mandatory comparator: E05's skip arms must beat it on validation. |
| Cost | One incremental pass: minutes. |
| Risk | The choice of d. Report sensitivity at d ∈ {0.3, 0.7} on validation only, never to reselect after test. |

**S3. Discrete-time hazard of organic return with censoring and a free-sign recent-exposure term.** This is the core model. It turns satiation and skip meaning into coefficients that can be estimated on all pairs at risk.

| Field | Specification |
|---|---|
| Hypotheses | **H3a:** given activation, plays in the last 7 days have no negative (satiation) coefficient on the hazard of the next organic play, which is the expected outcome given E03. **H3b:** for familiar organic tracks, a skip's effect on return hazard is largest in the first days and decays ("not now"). For unfamiliar tracks it persists ("taste"). |
| Data | (user, track) and (user, artist) pairs at risk after each play, in daily bins (relative time is enough). Event: next organic play. Censoring: end of the user's window. User churn is handled by IPCW from a Kaplan–Meier model of user last activity. |
| Method | Person-period logistic regression on sampled at-risk periods with inverse sampling weights. Covariates: time-since-last-play spline, activation, last-play dwell × source × familiarity, the free-sign recent-count term, and rec-driven plays since the last organic play (a time-varying confounder). Interactions with time-since for H3b. User-clustered bootstrap. |
| Go/no-go | **H3a:** satiation is supported only if the recent-count coefficient is negative with CI excluding zero on validation users and then on test users. Otherwise we report "no short-term satiation after conditioning on recency", the pre-registered falsification. **H3b:** supported if the skip × time-since interaction CI excludes zero in the decaying direction for familiar organic tracks only. |
| Cost | 5–20M sampled person-periods × ~50 float32 columns: roughly 30 min–2 h on Kaggle CPU. |
| Risk | Unmeasured recommender behaviour between plays (see C2). The daily bin is coarse for looping behaviour. Deezer found a P(listen) peak at about one track length, which needs a separate within-day term (Part 1). |

**S4. Signed-kernel Hawkes for excitation vs inhibition (optional).**

| Field | Specification |
|---|---|
| Hypothesis | An inhibitory kernel, λ = μ + Σ[α₁e^{−β₁Δ} − α₂e^{−β₂Δ}]₊, does not improve held-out likelihood over excitation only. If it does, β₂ gives a satiation half-life. |
| Method | Baseline μ from user × artist popularity. Parameters shared within E02 cells. Numba O(n) recursion. Grid over β to respect System-2 identifiability (β₁ ≠ β₂). Run a parametric recovery check on simulated data first. |
| Go/no-go | Claim inhibition only if the per-user held-out log-likelihood gain has `paired_ci` excluding zero on validation and test, **and** the recovery check retrieves α₂ within ±25%. |
| Cost | A few hours of Kaggle CPU. |
| Risk | The positive-part clip makes the compensator non-smooth. S3 answers the same question more cheaply, so run S4 only if S3 finds a negative coefficient. |

**S5. Fixed-cohort, partly conditional engagement trajectories.**

| Field | Specification |
|---|---|
| Hypothesis | The decline phase of an Ex2Vec-style inverted U (completion vs exposure number) shrinks or vanishes on Yambda when estimated on fixed cohorts at risk rather than stratified by eventual length. |
| Data | Pairs first heard in an entry window whose full horizon H (e.g. 60 days) falls inside the data. |
| Method | Completion at exposure n among pairs with ≥ n exposures, reported with at-risk counts and IPCW for user censoring, shown side by side with Ex2Vec-style stratification. Optional shared-frailty GLMM to separate "low-engagement pairs leave sooner" from "engagement falls within a pair". |
| Go/no-go | Pre-register "the decline is compositional" if the post-peak slope in the partly conditional estimand has a CI covering zero while the stratified curves decline. |
| Cost | Cheap and descriptive: under 1 h. |
| Risk | Partly conditional means are descriptive, not causal. Check the headline on Deezer's released data (Part 1, section c), per the project's second-dataset rule. |

### Plays plus a source flag identify a rec-driven play's effect, not exposure's

#### The strongest designs show most attributed consumption would happen anyway

Natural experiments agree that naive attribution overstates recommender influence. Sharma, Hofman & Watts used sudden traffic shocks to focal Amazon products as instruments. About 30% of traffic came through recommendations, but the causal CTR was about 3%, so **"at least 75%" of recommendation clicks would have occurred anyway** ([Sharma et al. 2015, EC](https://ar5iv.arxiv.org/html/1510.05569)). Their split-door criterion generalises this. The outcome is split into a recommender-driven part and a direct part that share confounders, which turns identification into an independence test. It found **50–80%** of recommender traffic was non-causal, depending on category, and ships as an R package ([Sharma et al. 2018, AoAS](https://arxiv.org/abs/1611.09414)).

In music, Aguiar & Waldfogel's playlist-cutoff and cross-country designs show that New Music Friday placement substantially raises success ([NBER w24713](https://www.nber.org/papers/w24713), summary only). A Korean chart RDD finds 11–13% more new listeners at the top-100 cutoff, read as salience ([JEBO PDF](https://www.cmu.edu/entertainment-analytics/documents/bestseller-lists-and-product-discovery-in-music-streaming-jebo.pdf), snippet only). Yambda logs neither ranks nor positions, so these designs do not transfer.

The randomised evidence is thin and specific. In Holtz et al.'s Spotify experiment (852,937 premium users), personalised podcast recommendations raised podcast streams 28.90%. Streams from Home rose 55.75%, while streams from **non-Home organic surfaces rose 10.47% (±4.16%)**. After the experiment ended, effects "quickly shrink in magnitude, and in some cases disappear entirely". Principal stratification attributes the gain to more users starting to stream at all ([Holtz et al. 2020](https://ide.mit.edu/sites/default/files/publications/SSRN-id3555927.pdf)).

Maystre, Russo & Zhao add the distinction that matters most for our target:

- **New items.** A user is "unlikely to organically discover" a specific new item, so discoveries via a recommendation "can be (essentially) fully credited" to it.
- **Familiar items.** For resurfaced items, "a lot of these listens would occur organically anyway".
- **Surrogacy.** They assume, and validate by calibration, that a discovery's downstream stickiness does not depend on whether it came from a banner or from search ([Maystre et al. 2024](https://arxiv.org/pdf/2302.03561)).

Shakespeare & Roth give the operational adoption measure for logs like ours. On about 2.7k Deezer users, they define songs first played via algorithmic or editorial sources and later played organically. Reassigning those adopted streams to their originating source moves every user class's centroid **"towards A and E poles"**: users are "more algorithmic and editorial than first thought, albeit indirectly" ([Shakespeare & Roth 2021, ISMIR](https://archives.ismir.net/ismir2021/paper/000080.pdf)).

| Paper | Data | Method | Key numbers | Code | Read |
|---|---|---|---|---|---|
| Sharma, Hofman, Watts, EC 2015 | Bing toolbar, 23.4M Amazon visits | Shock-IV | ~25% of rec clicks causal; ~8% of traffic | — | Full |
| Sharma, Hofman, Watts, AoAS 2018 | Amazon | Split-door criterion | 50–80% non-causal | [splitdoor R](https://www.github.com/amit-sharma/splitdoor-causal-criterion) | Abstract |
| Holtz, Carterette, Chandar, Nazari, Cramer, Aral, 2020 (venue unverified) | Spotify RCT, 852,937 users | Randomised shelf + principal strata | Home +55.75%, organic +10.47%, fades post-test | — | Full |
| Maystre, Russo, Zhao, arXiv 2302.03561 v3 2024 | Spotify podcast holdbacks | Surrogacy + Markov engagement states | +81% 60-day listening time (Home banner) | — | Full |
| Shakespeare & Roth, ISMIR 2021 | Deezer, 2,701 users | Adoption provenance α, ρ/φ | α_A 0.25–0.28 (very organic) vs 0.09–0.10 (algorithmic) | None | Full |
| Aguiar & Waldfogel, NBER w24713 | Spotify playlists | Cutoff RDD, cross-country FE, IV | NMF #1 ≈ 13M extra streams | — | Abstract |
| JEBO bestseller-list paper (authors unverified) | Korean platform | Chart-rank RDD | +11–13% new listeners at top-100 | — | Abstract |
| Friedberg et al., arXiv 2205.06363 | Marketplace | Rank-RDD critique, marketplace IV | RDD valid only near score ties | — | Abstract |
| Villermet et al., RecSys 2021 | Deezer, 8,639 users | Organic/algorithmic/editorial diversity | Algorithmic and editorial push diversity in opposite directions | — | Abstract |
| Datta, Knox, Bronnenberg, Mktg Sci 2018 | ~5k-user panel | Before/after streaming adoption | Plays +49%, artists +32% at 6 months | — | Abstract |
| Sato et al., RecSys 2019 / RecSys 2020 / ECIR 2021 | Public sets | Uplift via IPS, matching | Need recommendation logs | — | Abstract |
| Bonner & Vasile (CausE), RecSys 2018 | — | Biased + randomised exposure | Needs randomised sample | [criteo-research/CausE](https://github.com/criteo-research/CausE) | Abstract |
| Wang, Liang, Charlin, Blei, RecSys 2020 | Ratings | Deconfounder | Beats IPS | — | Abstract |
| Krauth, Wang, Jordan (CAFL), TORS | Simulation | Adjust for system predictions | — | — | Abstract |
| TrialEmulation (arXiv 2402.12083) | — | Sequential target trials (R) | — | R package | Abstract |

#### What plays plus a flag can and cannot identify

**No found recsys or streaming paper applies marginal structural models, the g-formula or target-trial emulation to logged exposure.** No paper formally analyses identification from "consumption + source flag, no impressions". The statements below are the researchers' reasoning from potential-outcomes theory and should be checked by a methods reviewer.

Uplift estimators need recommendation logs ([Sato et al. 2019](https://recsys.acm.org/recsys19/session-6/)). CausE needs randomised exposure ([Bonner & Vasile 2018](https://ar5iv.labs.arxiv.org/html/1706.07639)). Yambda has neither, so **the effect of exposure is not identified**. What is identified, under sequential ignorability given history, is the effect of a **rec-driven play**. That play is a mediator bundling "the system served it" with "the user did not skip past it". CAFL's argument that feedback loops act only through the system's own predictions makes conditioning on a rich history representation a plausible, unprovable approximation ([Krauth et al.](https://arxiv.org/abs/2207.01616)). Split-door needs only the two outcome series, so it is the design best matched to Yambda's flag. Its exclusion assumption conflicts with Holtz's measured spillover unless windows are short.

One detail of our own data could change this picture. Part 1 found **0% plays** with under half the dislike rate of 1–49% skips, although the dataset card says ratios run 1–100. If 0% events concentrate in the feed and follow auto-advance timing, they are **quasi-impressions**: items served and passed over. They would give a partial exposure log for that surface and a lower bound on uplift.

One framing carries over directly. Part 1's context-migration artefact is a textbook case of **time-varying confounding**: earlier feed plays change later organic behaviour, which in turn changes what the feed serves. (An earlier version also tied E02's flat skip penalty for recommended plays to Shakespeare & Roth's "auto-pilot, akin to radio" listeners. E07 Q1 withdrew that contrast, because it holds only in percentage points.)

#### Experiments for causal effects of exposure

**C1. Provenance audit of the E05 target, including the 0%-as-impression check.**

| Field | Specification |
|---|---|
| Hypothesis | A material share of Never-Completed Organic Discoveries had an earlier rec-driven play of the same track or artist. E05 arms rank seeded and clean discoveries differently. |
| Data | `is_organic`, `played_ratio_pct`, and the full pre-target history of each target pair. |
| Method | For each target, flag earlier rec-driven plays of the track (any dwell, including 0%) and of the artist. Compute Shakespeare & Roth's ρ/φ and α_A (λ = 0.5). Report the 0% share by source, the gap-to-next-event distribution of 0% plays, and whether 0% feed plays precede later organic plays at a different rate from 1–4% plays. |
| Go/no-go | A gating decision, fixed before E05: if seeded targets are ≥10% of all targets, E05 reports Recall@20 separately for clean and seeded strata with `paired_ci` in each. Below 10%, a single footnote suffices. If ≥80% of 0% events are non-organic and their gaps match auto-advance, 0% plays are treated as impressions in C2. |
| Cost | Minutes. |
| Risk | "Organic" includes library playlists built from earlier recommendations, so seeding is under-counted. Off-platform exposure is invisible. |

**C2. Sequential target-trial emulation: does a rec-driven play cause later organic listening?**

| Field | Specification |
|---|---|
| Hypothesis | For pairs where the artist is new to the user, a rec-driven completed play raises P(organic play of the artist within 30 days) relative to no rec play. A rec-driven skip has a smaller effect: positive at 0–5 s dwell (mere exposure), null or negative from about 15 s. |
| Data | Daily trials for eligible pairs (artist never played organically; candidate artists limited to each user's ItemKNN top-200 to keep positivity). Confounders: the user's recent organic plays in the artist's audio-embedding cluster, activity level, and the artist's previous-day organic and rec counts across other users. |
| Method | Pooled logistic propensity for treatment on day t (none / rec-completed / rec-skipped by dwell). Stabilised IPTW truncated at the 1st/99th percentiles, cross-checked with g-computation. User-clustered bootstrap. **Negative-control outcome:** organic plays of the artist before time zero. **Negative-control exposure:** rec plays of a popularity-matched unrelated artist. Report E-values. |
| Go/no-go | Interpret effects only if both negative controls have CIs covering zero (pre-registered). Claim "rec plays seed organic listening" only if the test-set effect CI then excludes zero. |
| Cost | 1–3 h of Kaggle CPU on sampled person-days. |
| Risk | Unmeasured confounding: searches, impressions and likes outside the window drive both the recommender and the user. Positivity fails for feed-only users. The estimand is a play effect, not an exposure effect. |

**C3. Path-independence (surrogacy) test for rec-seeded discoveries.**

| Field | Specification |
|---|---|
| Hypothesis | Given the engagement state after the first three plays (completions, like, dislike, activation), rec-first and organic-first discoveries have the same later organic return. |
| Method | Within-user comparison among users with both discovery paths. Stratify on engagement state. Run S3's hazard with a path indicator. TOST equivalence with a ±10% relative margin, declared in advance. |
| Go/no-go | **Go** (keep rec-seeded organic discoveries in the E05 target as genuine preferences) if the 90% CI of the path ratio lies inside ±10%. Otherwise E05's headline uses the clean stratum from C1. |
| Cost | Cheap once S3 exists. |
| Risk | Users who search differ from feed listeners; the within-user restriction lowers power. |

**C4. Split-door / Shock-IV on track-level rec surges (exploratory).**

| Field | Specification |
|---|---|
| Hypothesis | For familiar tracks, well under half of a surge's rec-driven plays are incremental to organic demand. For tracks new to the listeners, most are incremental (Maystre's split). |
| Method | Track-day series of rec vs organic plays across users. Shocks: rec plays ≥5× the track's median and ≥5× the previous day, with organic plays of the same track flat (Sharma's filter). Estimate incremental later organic plays among exposed users. |
| Go/no-go | **Pre-check:** proceed only if ≥200 qualifying shocks exist in Yambda-50M. Otherwise move to Yambda-500M or drop. |
| Cost | The pre-check takes minutes. |
| Risk | 10k users are probably too few for track-level surges. No dates means no release alignment. Within-window spillover breaks the exclusion restriction. |

### Discovery is a separate task, and artist novelty carries the largest gains

#### Training for discovery beats filtering a general model, but only in sequential models

Jindal et al. trained gSASRec and ALS for four tasks on Deezer and **Yambda-5B** (915,937 users after filtering, played ratio ≥20%): track discovery, familiar track, artist discovery and familiar artist. On Yambda-5B, on-task gSASRec beat a general model with post-hoc filtering by **+43.3% NDCG@100 for track discovery and +111.5% for artist discovery**, but only +2.7% and +6.9% on the familiar tasks. Keeping only tracks later played ≥5 times ("k-condensed", close to "discoveries that stuck") lifted artist discovery to +158.6%. **ALS gained nothing from on-task training (−18.8% to +1.5%)**, and shuffling input order cost gSASRec 19.5–57.6% ([Jindal et al. 2026, WSDM Companion](https://cdn.amazon.science/0f/1e/4e4c2d7e482699c0f8960b3f74ee/scipub-approval152134-43312831-why-one-size-doesnt-fit-all-improving-music-discovery-and-familiar-listening-with-specialized-models.pdf)).

Mehrotra's Spotify A/B tests (28M users in Test 1) show the trade-off online. A track-familiarity ranker raised satisfaction 13.6% but cut discovery 13.9%. Hierarchical OWA was the only win-win: satisfaction +8.34%, skips −5.08%, discovery +2.90%. **Going from 0% to 10% discoveries per session kept or slightly raised satisfaction.** Completion-rate differences between discovery and familiar tracks varied widely by user and session ([Mehrotra 2021, CIKM](https://www.gwern.net/doc/reinforcement-learning/exploration/2021-mehrotra.pdf)).

Chen's preprint applies one validation-selected score adjustment per familiar/new group across five tasks, one of which is Yambda. It reports mean relative NDCG gains of 0.9–30.7% across three seeds, with code ([arXiv 2612.07549](https://arxiv.org/abs/2612.07549), abstract only; Yambda's own number unseen).

The repeat/explore literature explains why discovery is hard. PISA's NDCG on new items is **5.5% vs 11.5% on repeats (Last.fm) and 3.1% vs 11.1% (Deezer)** ([Tran et al. 2024](https://arxiv.org/html/2408.16578v1)). Li et al. find that neural sequential models carry an inherent repetitive bias, and that shared input/output embeddings worsen it. Masking repeats lifts SASRec Recall@1 on explore-next users from 0.033 to 0.104, but that evidence comes from e-commerce data ([Li et al. 2023, SIGIR](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/li-2023-repetition.pdf)).

Individual differences are real but only weakly tied to self-report. Spotify's generalist–specialist score (play-weighted cosine to the user's embedding centroid) is similar a year apart at the extremes. Controlling for activity, specialists churn more: +30 pp vs +5 pp for generalists among the least active users. **Organic listening is more diverse than programmed listening for most users** ([Anderson et al. 2020, WWW](https://www.cs.utoronto.ca/~ashton/pubs/alg-effects-spotify-www2020.pdf)). On 4,070 surveyed Deezer users, self-reported interest in unfamiliar music correlated only ρ = 0.06 with weekly cluster exploration and ρ = 0.19 with diversity. Users entered new genre clusters through tracks about 26% more popular than the cluster average ([Moscati et al. 2025, UMAP](https://arxiv.org/html/2505.03568v1)). Kapoor et al. found novelty preference varies within users over time and can be predicted from past interactions ([Kapoor et al. 2015, RecSys](https://experts.umn.edu/en/publications/i-like-to-explore-sometimes-adapting-to-dynamic-user-novelty-pref/), abstract only).

| Paper | Data | Method | Key numbers | Code | Read |
|---|---|---|---|---|---|
| Jindal, Di Benedetto, Stein, WSDM Companion 2026 | Deezer; **Yambda-5B** | On-task gSASRec/ALS, k-condensation | Yambda T1 +43.3%, T3 +111.5% NDCG@100; ALS no gain | None | Full |
| Mehrotra, CIKM 2021 | Spotify, >100M users; A/B 28M | Hierarchical OWA over familiarity/similarity/discovery | SAT +8.34%, skips −5.08%, discovery +2.90% | None | Full |
| Chen, arXiv 2612.07549 (2026) | KuaiLive, Twitch, **Yambda**, VTuber, KuaiRec | Familiar/new score adjustment | 0.9–30.7% mean NDCG gain | [repo](https://github.com/LiangChen-SJTU/familiarity-aware-recommendation) | Abstract |
| Anderson, Maystre, Mehrotra, Anderson, Lalmas, WWW 2020 | Spotify, tens of millions | GS-score, organic vs programmed | Specialists churn +30 pp vs +5 pp (low activity) | None | Full |
| Moscati, Afchar, Schedl, Sguerra, UMAP 2025 | Deezer, 4,070 users, 28.7M events | Survey-linked exploration | ρ = 0.06 (exploration), 0.19 (diversity) | [hcai-mms](https://github.com/hcai-mms/familiarizing_with_music) | Full |
| Kapoor, Kumar, Terveen, Konstan, Schrater, RecSys 2015 | Probably Last.fm (unconfirmed) | Regression on dynamic novelty preference | — | None | Abstract |
| Li, Vardasbi, Yates, de Rijke, SIGIR 2023 | Diginetica, Yoochoose | Repeat/explore analysis, 3R masking | SASRec R@1 0.033 → 0.104 | [liming-7](https://github.com/liming-7/Repetition-exploration-SR) | Full |
| Tran et al. (PISA), RecSys 2024 | Last.fm, Deezer | ACT-R Transformer | New-item NDCG 5.5% vs 11.5% repeat | [deezer](https://github.com/deezer/recsys24-pisa) | Full |
| Kowald et al., EPJ Data Sci 2021 | LFM-BeyMS, >2k users | HDBSCAN subgroups | Openness correlates with accuracy | Zenodo/GitHub | Abstract |
| McInerney et al. (Bart), RecSys 2018 | Spotify | Explainable contextual bandit | Significant engagement lift | None | Abstract |
| Stamenkovic et al. (SMORL), WSDM 2022 | 4 session models | Multi-objective RL | No numbers in abstract | — | Abstract |
| Ren et al. (LAFB), WWW 2026 | YouTube | Familiarity-bias post-ranking | Deployed | — | Abstract |

#### Experiments for discovery and novelty-seeking

**D1. Organic discovery propensity: stability and E05 heterogeneity.**

| Field | Specification |
|---|---|
| Hypothesis | A user's organic first-listen share is stable across the two halves of their training window. E05's skip-arm gain varies by propensity tercile. |
| Data | Training-window plays; audio embeddings for an organic-only GS-score. |
| Method | Primary measure (declared to limit multiplicity): the share of organic plays that are first listens. Secondary measures: adoption rate (rec-first tracks later played organically), organic GS-score, and Mehrotra receptivity (new-track minus familiar-track completion). Split-half Spearman ρ. Stratify E05 validation results by primary-measure tercile and test the arm × tercile interaction with `paired_ci`. |
| Go/no-go | Use propensity as a per-user blend weight only if split-half ρ ≥ 0.5 **and** the interaction CI excludes zero on validation. Otherwise report it as a descriptive stratification only. |
| Cost | Minutes. |
| Risk | NCOD targets per tercile may be few, so report target counts. Anderson's warning applies: computing propensity on all plays mostly measures feed usage. |

**D2. Three-pool candidate offsets: new artist, new track by a known artist, heard but never completed.**

| Field | Specification |
|---|---|
| Hypothesis | Separate validation-fitted additive offsets per pool explain much of any gain E05 attributes to skip semantics, and the artist-novelty split carries most of it (Jindal's T3 > T1). |
| Method | Chen-style offsets on ItemKNN and on the best E05 arm, using a coarse grid and the selection rule declared before the sweep. |
| Go/no-go | Pre-register: an E05 skip arm "adds skip semantics" only if it beats ItemKNN + pool offsets with `paired_ci` excluding zero. |
| Cost | Negligible. |
| Risk | Offsets fitted on a small validation set are noisy; the grid needs to stay coarse. |

**D3. Discovery-only training for a from-scratch SASRec.**

| Field | Specification |
|---|---|
| Hypothesis | SASRec trained on organic first-occurrence sequences (k-condensed, k ∈ {1, 3, 5}) beats full-history SASRec + filter on NCOD Recall@20. ALS does not gain (a control replicating Jindal's null). |
| Method | Built from scratch per project convention, with separate input and output embeddings (Li et al.). Five seeds per setting on Kaggle GPU. Report the seed spread. |
| Go/no-go | **Go** if the seed-averaged validation gain has `paired_ci` excluding zero and exceeds the seed spread. It must also beat ItemKNN to matter. |
| Cost | Estimated under an hour per seed on Kaggle GPU; 15 runs in three waves of five. |
| Risk | Jindal's gains come from 5B-scale data and NDCG@100. At 10k users, a sequential model may not beat ItemKNN at all. |

**D4. Mere exposure through skipped exposures.**

| Field | Specification |
|---|---|
| Hypothesis | For heard-but-never-completed candidates, P(later organic play) rises with one or two prior partial exposures and falls after that (Ex2Vec's rising arm), mainly for 0% and early feed skips. This would refine E02's uniform skip penalty. |
| Method | A fixed cohort of pairs whose first exposure was a rec skip. S3's hazard with a time-varying spline in partial-exposure count, adjusted with C2's confounders. |
| Go/no-go | Add a non-monotone exposure-count feature to the D2 pool-3 scorer only if the spline's slope over counts 1–2 is positive with CI excluding zero on validation users. |
| Cost | Cheap once S3 exists. |
| Risk | The recommender re-serves tracks it predicts the user will like, which confounds count with latent interest. |

### Audit provenance and calibrate the pipeline before E05 runs

The ordering follows two principles: fix anything that changes E05's pre-registration before the sweep, and run cheap gates before expensive models.

| Order | Experiment | Why at this point | Cost | Unlocks |
|---|---|---|---|---|
| 1 | **C1** provenance audit + 0% check | Decides whether E05 needs clean/seeded strata and whether 0% plays are impressions; must be fixed before pre-registration | Minutes | E05 strata, C2, C3 |
| 2 | **S1** null calibration | Protects the existing Part 1 claims (satiation, migration, no bounce) before write-up | 1–2 h | Safe write-up |
| 3 | **S2(b) + D2** baselines | ACT-R and three-pool offsets must be in E05's comparison set before the sweep, or a gain cannot be attributed to skip semantics | Minutes | E05 |
| 4 | **E05** (with optional **I3** arm) | The planned headline experiment | As planned | D1 |
| 5 | **D1** propensity stratification | Explains heterogeneity in E05 results at near-zero cost | Minutes | Blend weights |
| 6 | **I1** burst vs isolated | Cheap gate for the HMM line | < 30 min | I2 |
| 7 | **S3** discrete-time hazard | Unifies skip meaning and satiation with censoring; shared infrastructure for C3, D4, I2 | 0.5–2 h | C3, D4, S4 |
| 8 | **C3**, **D4** | Answer "are rec-seeded discoveries real?" and "do skipped exposures prime discovery?" | Cheap | Target definition |
| 9 | **C2** target trial | The main causal claim; needs C1's impression decision and S3's machinery | 1–3 h | Paper section |
| 10 | **I2**, **D3**, **S5** | Expensive or descriptive extensions, each gated above | Hours | — |
| 11 | **S4**, **C4** | Optional; run only if S3 finds inhibition or C4's pre-check passes | Hours | — |

Steps 1–3 cost under a day together. They are the only ones that can change what E05 means, so they go first. Headline conclusions from S3, C3 and D1 need a second-dataset check under the project rules. Yambda-500M is the cheapest (nesting with 50M unverified). Deezer's released logs suit S5, and the MSSD mini sample suits I1's session-type check (Part 1, section c).

### Conclusion

Part 1 reframed skips as a mixture. Part 2 shows that each adjacent field has already built a tool for one component of that mixture, but none has assembled them. Survey-based intent research explains *why* a skip's meaning depends on mode. ACT-R and hazard models explain *when* a return is expected regardless of mode. The causal literature explains which of those returns the feed would have produced anyway. The opening for this project is the combination: a censoring-aware hazard of organic return in which dwell, familiarity, source, skip persistence and provenance enter together, validated against a null simulation instead of against intuition. No published music paper does this. Our previous null results (no satiation, migration artefact) become a strength here, because they show the pipeline can reject a plausible story.

The less obvious implication concerns the E05 target. If many Never-Completed Organic Discoveries turn out to be seeded by feed plays, the most interesting skips are not the ones that predict avoidance. They are the brief feed skips that act as **unacknowledged exposures**, priming a later organic choice. That would change the recommender question from "how negative is a skip?" to "when is a skip a free impression?". Only C1 and D4 can tell, and both cost minutes.

### Citation corrections found by the researchers

| Citation | As commonly given or as briefed | Corrected / verified |
|---|---|---|
| Mehrotra, "Algorithmic Balancing of Familiarity, Similarity, & Discovery in Music Recommendations" | RecSys 2019 | **CIKM 2021**, pp. 3996–4005, DOI 10.1145/3459637.3481893, single author. Mehrotra's RecSys 2019 paper (with Carterette) is "Recommendations in a marketplace", a different paper |
| Du et al., "Time-Sensitive Recommendation From Recurrent User Activities" | KDD 2015 | **NeurIPS (NIPS) 2015**, pp. 3492–3500. The proceedings list Du, Wang, He, Sun, Song; the PDF header omits Sun |
| arXiv 2612.07549, familiarity-aware score adjustment | A music/Yambda study | **Five tasks: KuaiLive, Twitch, Yambda, VTuber, KuaiRec; only Yambda is music.** Author is Liang Chen (surname Chen); cite as Chen (2026), not "Liang 2026" |
| Jindal, Di Benedetto, Stein | WSDM main track / Yambda-50M | **WSDM Companion '26** (DOI 10.1145/3779211.3793165), using **Yambda-5B**, not 50M |
| Holtz et al., Spotify engagement–diversity field experiment | ACM EC | Venue unverified; cite arXiv 2003.08203 / SSRN 3555927 |
| Maystre, Russo, Zhao, long-term audio recommendations | Published venue | Only arXiv 2302.03561 v3 (July 2024) verified |
| Krauth, Wang, Jordan (CAFL) | TORS 2025 | Sources disagree on 2025 vs 2026 (dblp key "KrauthWJ26") |
| Moscati et al., "Familiarizing with Music" | arXiv 2025 | **UMAP 2025**, DOI 10.1145/3699682.3728333 |
| Donier, "The universality of skipping behaviours…" | Journal paper | Venue not stated; cite arXiv 2005.06987. The researchers noted internal parameter inconsistencies |
| Ex2Vec decay exponent | d = 0.5 | The paper is inconsistent on the sign (0.5 vs −0.5) |
| Mehrotra et al. WWW 2019, "+20% from intent" | Paper result | Appears only in a Spotify slide deck; the full paper was not seen |
| Kapoor et al. KDD 2014 and RecSys 2015 datasets | Last.fm | Probable but unconfirmed for both |
| Korean bestseller-list RDD (JEBO) | — | Authors not verified |
| "10-s skip weighted 3.2× a like, ~14-day suppression" | Industry fact | Unverifiable secondary web article; do not cite |
| arXiv 2609.34576 (partitioning time in target-trial emulation) | — | 2026 preprint; peer review unverified |
| Anderson et al., "Dynamics of repeat consumption" | KDD 2014 | **WWW 2014** (already corrected in Part 1) |

### References

Tags: **[Full]** full text read; **[Partial]** slides, README or partial text; **[Abstract]** abstract, record or snippet only; **[Informal]** not peer reviewed.

**Latent intent, user state and context**
- Mehrotra, R., Lalmas, M., Kenney, D., Lim-Meng, T., Hashemian, G. (2019). "Jointly Leveraging Intent and Interaction Signals to Predict User Satisfaction with Slate Recommendations." WWW. [Abstract] https://dblp.org/rec/conf/www/MehrotraLKLH19 ; https://ir.webis.de/anthology/2019.wwwconf_conference-2019.116/
- Bénédict, G., Odijk, D., de Rijke, M. (2023). "Intent-Satisfaction Modeling: From Music to Video Streaming." ACM TORS. [Full] https://irlab.science.uva.nl/wp-content/papercite-data/pdf/benedict-2023-intent-satisfaction.pdf ; code https://github.com/rtlnl/streaming-intent-model
- Lalmas, M. "Recommending and searching @ Spotify." Slides. [Informal] https://www.slideshare.net/mounialalmas/recommending-and-searching-spotify
- Garcia-Gathright, J., St. Thomas, B., Hosey, C., Nazari, Z., Diaz, F. (2018). "Understanding and Evaluating User Satisfaction with Music Discovery." SIGIR. [Abstract] https://www.aminer.org/pub/5b67b46f17c44aac1c8631ba/understanding-and-evaluating-user-satisfaction-with-music-discovery
- Volokhin, S., Agichtein, E. (2018). "Understanding Music Listening Intents During Daily Activities…" CHIIR. [Abstract: metadata] https://ir.webis.de/anthology/2018.chiir_conference-2018.48
- Hansen, C. et al. (2020). "Contextual and Sequential User Embeddings for Large-Scale Music Recommendation" (CoSeRNN). RecSys. [Abstract] https://researchprofiles.ku.dk/da/publications/contextual-and-sequential-user-embeddings-for-large-scale-music-r/ ; code https://www.github.com/spotify-research/cosernn
- Marey, Sguerra, Moussallam (2024). "Modeling Activity-Driven Music Listening with PACE." CHIIR. [Abstract] https://arxiv.org/abs/2405.01417
- Hausberger, Parada-Cabaleiro, Schedl (2025). "Why Context Matters…" UMAP. [Abstract] https://hcai.test.cp.jku.at/publications/2025_06_umap_context/
- Sahoo, N., Singh, P. V., Mukhopadhyay, T. (2012). "A Hidden Markov Model for Collaborative Filtering." MIS Quarterly. [Abstract] https://www.aminer.org/pub/53e9b828b7602d97043e037e/a-hidden-markov-model-for-collaborative-filtering
- Eskandanian, F., Mobasher, B. (2018). "Detecting Changes in User Preferences using Hidden Markov Models for Sequential Recommendation Tasks." RecSysKTL. [Abstract] https://arxiv.org/abs/1810.00272
- Li, Choi, Fu, Lin (2018). "Music Sequence Prediction with Mixture Hidden Markov Models." [Full] https://ar5iv.labs.arxiv.org/html/1809.00842
- Meggetto, F. et al. (2021). "On Skipping Behaviour Types in Music Streaming Sessions." CIKM. [See Part 1] https://strathprints.strath.ac.uk/78436/
- Meggetto, F. et al. (2023). "Why People Skip Music?…" CHIIR. [See Part 1] https://arxiv.org/abs/2301.03881
- Lex, E., Kowald, D., Seitlinger, P., Tran, T. N. T., Felfernig, A., Schedl, M. (2021). "Psychology-informed Recommender Systems." FnTIR 15(2). [Full, §2] https://dominikkowald.info/documents/2021fnt_psych.pdf
- Dragone, P., Mehrotra, R., Lalmas, M. (2019). "Deriving User- and Content-specific Rewards for Contextual Bandits." WWW. [Abstract] https://dblp.org/rec/conf/www/DragoneML19.html
- Donier, J. "The universality of skipping behaviours on music streaming platforms." arXiv 2005.06987. [Full] https://ar5iv.labs.arxiv.org/html/2005.06987
- Yandex (2025). Yambda-5B dataset paper. arXiv 2505.22238 v2, with Hugging Face dataset card. [Full] https://arxiv.org/html/2505.22238v2 ; https://huggingface.co/datasets/yandex/yambda

**Point processes, survival and memory**
- Du, N., Wang, Y., He, N., Sun, J., Song, L. (2015). "Time-Sensitive Recommendation From Recurrent User Activities." NeurIPS. [Full] https://proceedings.neurips.cc/paper/2015/hash/136f951362dab62e64eb8e841183c2a9-Abstract.html
- Du, N., Dai, H., Trivedi, R., Upadhyay, U., Gomez-Rodriguez, M., Song, L. (2016). RMTPP. KDD. [Abstract] https://people.mpi-sws.org/~manuelgr/pubs/rmtpp.pdf
- Xue, S. et al. (2024). "EasyTPP." ICLR. [Abstract] https://arxiv.org/abs/2307.08097
- Wang, C., Zhang, M., Ma, W. et al. (2019). "Modeling Item-Specific Temporal Dynamics of Repeat Consumption for Recommender Systems" (SLRC). WWW. [Abstract] https://unpaywall.org/10.1145%2F3308558.3313594
- Agarwal, A., Usunier, N., Lazaric, A., Nickel, M. (2024). "System-2 Recommenders." arXiv 2406.01611. [Full] https://arxiv.org/html/2406.01611v1
- HyperHawkes (2025). WWW. [Abstract] https://dbis-informatik.uibk.ac.at/sites/default/files/2025-05/3696410.3714896.pdf
- Jing, H., Smola, A. J. (2017). "Neural Survival Recommender." WSDM. [Full] https://cseweb.ucsd.edu/classes/fa17/cse291-b/reading/p515-jing.pdf
- Kapoor, K., Sun, M., Srivastava, J., Ye, T. (2014). "A hazard based approach to user return time prediction." KDD. [Abstract] https://bibtex.github.io/KDD-2014-KapoorSSY.html
- Kapoor, K., Subbian, K., Srivastava, J., Schrater, P. (2015). "Just in Time Recommendations: Modeling the Dynamics of Boredom in Activity Streams." WSDM. [Abstract] https://ir.webis.de/anthology/2015.wsdm_conference-2015.29/
- Chandar, P. et al. (2022). "Using Survival Models to Estimate User Engagement in Online Experiments." WWW. [Abstract: metadata] https://dblp.org/rec/conf/www/ChandarTMPSWCLJ22
- Reiter-Haas, M. et al. (2021). "Predicting Music Relistening Behavior Using the ACT-R Framework." RecSys LBR. [Abstract] https://arxiv.org/html/2108.02138v2
- Sguerra, B., Tran, V.-A., Hennequin, R. (2023). "Ex2Vec: Characterizing Users and Items from the Mere Exposure Effect." RecSys. [Full] https://ar5iv.labs.arxiv.org/html/2311.10635 ; code https://github.com/deezer/ex2vec
- Tran, V.-A., Salha-Galvan, G., Sguerra, B., Hennequin, R. (2024). "Transformers Meet ACT-R: Repeat-Aware and Sequential Listening Session Recommendation" (PISA). RecSys. [Full] https://arxiv.org/html/2408.16578v1 ; code https://github.com/deezer/recsys24-pisa
- Deezer (2025). "Beyond the past" (ACT-R activation for new tracks from audio). arXiv 2507.17356. [Abstract] https://arxiv.org/html/2507.17356v1
- Benson, A. R., Kumar, R., Tomkins, A. (2016). "Modeling User Consumption Sequences." WWW. [Full] https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf
- Kurland, B. F. et al. (2009). Estimands for longitudinal data truncated by death (building on Kurland & Heagerty 2005). Statistical Science, doi 10.1214/09-STS293. [Partial] https://pmc.ncbi.nlm.nih.gov/articles/PMC2812934
- Wen, L., Muniz Terrera, G., Seaman, S. R. (2017). Methods for partly conditional estimands with dropout. [Partial] https://pmc.ncbi.nlm.nih.gov/articles/PMC5971107/

**Causal effects of exposure**
- Sharma, A., Hofman, J. M., Watts, D. J. (2015). "Estimating the Causal Impact of Recommendation Systems from Observational Data." EC. [Full] https://ar5iv.arxiv.org/html/1510.05569
- Sharma, A., Hofman, J. M., Watts, D. J. (2018). "Split-door criterion." Annals of Applied Statistics 12(4). [Abstract] https://arxiv.org/abs/1611.09414 ; code https://www.github.com/amit-sharma/splitdoor-causal-criterion
- Holtz, D., Carterette, B., Chandar, P., Nazari, Z., Cramer, H., Aral, S. (2020). "The Engagement-Diversity Connection: Evidence from a Field Experiment on Spotify." [Full] https://ide.mit.edu/sites/default/files/publications/SSRN-id3555927.pdf ; https://arxiv.org/abs/2003.08203
- Maystre, L., Russo, D., Zhao, Y. (2024). "Optimizing Audio Recommendations for the Long-Term: A Reinforcement Learning Perspective." arXiv 2302.03561 v3. [Full] https://arxiv.org/pdf/2302.03561
- Shakespeare, D., Roth, C. (2021). "Tracing Affordance and Item Adoption on Music Streaming Platforms." ISMIR. [Full] https://archives.ismir.net/ismir2021/paper/000080.pdf
- "Bestseller lists and product discovery in music streaming." Journal of Economic Behavior & Organization. [Abstract] https://www.cmu.edu/entertainment-analytics/documents/bestseller-lists-and-product-discovery-in-music-streaming-jebo.pdf
- Aguiar, L., Waldfogel, J. (2018). "Platforms, Promotion, and Product Discovery: Evidence from Spotify Playlists." NBER w24713. [Abstract] https://www.nber.org/papers/w24713
- Aguiar, L., Waldfogel, J., Zeijen (2024). NBER w33048. [Abstract] https://www.nber.org/papers/w33048
- Friedberg, R. et al. (2022). "Causal Estimation of Position Bias in Recommender Systems Using Marketplace Instruments." arXiv 2205.06363. [Abstract] https://arxiv.org/pdf/2205.06363
- Villermet, Q., Poiroux, J., Moussallam, M., Louail, T., Roth, C. (2021). "Follow the guides." RecSys. [Abstract] https://arxiv.org/abs/2109.03915v1
- Datta, H., Knox, G., Bronnenberg, B. J. (2018). "Changing Their Tune." Marketing Science 37(1). [Abstract] https://pubsonline.informs.org/doi/pdf/10.1287/mksc.2017.1051
- Sato, M. et al. (2019). "Uplift-based Evaluation and Optimization of Recommenders." RecSys. [Abstract] https://recsys.acm.org/recsys19/session-6/
- Sato, M. et al. (2020). "Unbiased Learning for the Causal Effect of Recommendation." RecSys. [Abstract] https://arxiv.org/abs/2008.04563
- Sato, M. et al. (2021). "Causality-Aware Neighborhood Methods for Recommender Systems." ECIR. [Abstract] https://arxiv.org/pdf/2012.09442
- Bonner, S., Vasile, F. (2018). "Causal Embeddings for Recommendation" (CausE). RecSys. [Abstract] https://ar5iv.labs.arxiv.org/html/1706.07639 ; code https://github.com/criteo-research/CausE
- Wang, Y., Liang, D., Charlin, L., Blei, D. M. (2020). "Causal Inference for Recommender Systems." RecSys. [Abstract] https://www.cs.columbia.edu/%7Eblei/papers/WangLiangCharlinBlei2020.pdf
- Krauth, K., Wang, Y., Jordan, M. I. "Breaking Feedback Loops in Recommender Systems with Causal Inference." ACM TORS. [Abstract] https://arxiv.org/abs/2207.01616
- Gao, C. et al. "Causal Inference in Recommender Systems: A Survey." arXiv 2208.12397. [Abstract] https://arxiv.org/pdf/2208.12397
- Clare, P. J. et al. Systematic review of time-varying confounding methods. IJE. [Abstract] https://academic.oup.com/ije/article/48/1/254/5144425
- TrialEmulation R package. arXiv 2402.12083. [Abstract] https://arxiv.org/pdf/2402.12083
- "Partitioning Time in Target Trial Emulation." arXiv 2609.34576. [Abstract; preprint] https://arxiv.org/pdf/2609.34576
- FCSRec (2025). IJCAI. [Abstract] https://www.ijcai.org/proceedings/2025/389
- CSRec. arXiv 2409.05872. [Abstract] https://arxiv.org/pdf/2409.05872
- "Beyond Skipping." Zenodo 22026092. [Abstract; Informal] https://zenodo.org/records/22026092

**Discovery, novelty-seeking and exploration**
- Jindal, Di Benedetto, Stein (2026). "Why One Size Doesn't Fit All: Improving Music Discovery and Familiar Listening with Specialized Models." WSDM Companion. [Full] https://cdn.amazon.science/0f/1e/4e4c2d7e482699c0f8960b3f74ee/scipub-approval152134-43312831-why-one-size-doesnt-fit-all-improving-music-discovery-and-familiar-listening-with-specialized-models.pdf
- Mehrotra, R. (2021). "Algorithmic Balancing of Familiarity, Similarity, & Discovery in Music Recommendations." CIKM. [Full] https://www.gwern.net/doc/reinforcement-learning/exploration/2021-mehrotra.pdf ; https://ir.webis.de/anthology/2021.cikm_conference-2021.481/
- Mehrotra, R., Xue, N., Lalmas, M. (2020). "Bandit based optimization of multiple objectives on a music streaming platform." KDD. [Abstract] https://unpaywall.org/10.1145%2F3394486.3403374
- Chen, L. (2026). "Familiarity-Aware Score Adjustment for Recommendation: An Empirical Study Across Five Tasks." arXiv 2612.07549. [Abstract] https://arxiv.org/abs/2612.07549 ; code https://github.com/LiangChen-SJTU/familiarity-aware-recommendation
- Anderson, A., Maystre, L., Mehrotra, R., Anderson, I., Lalmas, M. (2020). "Algorithmic Effects on the Diversity of Consumption on Spotify." WWW. [Full] https://www.cs.utoronto.ca/~ashton/pubs/alg-effects-spotify-www2020.pdf
- Moscati, M., Afchar, D., Schedl, M., Sguerra, B. (2025). "Familiarizing with Music: Discovery Patterns for Different Music Discovery Needs." UMAP. [Full] https://arxiv.org/html/2505.03568v1 ; code https://github.com/hcai-mms/familiarizing_with_music
- Kapoor, K., Kumar, V., Terveen, L., Konstan, J. A., Schrater, P. (2015). "'I like to explore sometimes': Adapting to Dynamic User Novelty Preferences." RecSys. [Abstract] https://experts.umn.edu/en/publications/i-like-to-explore-sometimes-adapting-to-dynamic-user-novelty-pref/
- Li, M., Vardasbi, A., Yates, A., de Rijke, M. (2023). "Repetition and Exploration in Sequential Recommendation." SIGIR. [Full] https://irlab.science.uva.nl/wp-content/papercite-data/pdf/li-2023-repetition.pdf ; code https://github.com/liming-7/Repetition-exploration-SR
- Kowald, D. et al. (2021). "Support the Underground: Characteristics of Beyond-Mainstream Music Listeners." EPJ Data Science 10:14. [Abstract] https://arxiv.org/abs/2102.12188v1
- Bauer, C., Schedl, M. (2019). Global and country-specific mainstreaminess. PLOS ONE. [Abstract] https://pmc.ncbi.nlm.nih.gov/articles/PMC6294554
- Sguerra, B. et al. (2022). "Discovery Dynamics: Leveraging Repeated Exposure for User and Music Characterization." [See Part 1] https://arxiv.org/pdf/2210.16226
- "Soundtracks of Our Lives: How Age Influences Musical Preferences." UMAP Adjunct 2025. [Informal: press release] https://www.gu.se/en/news/we-get-less-favourite-songs-as-we-age
- McInerney, J. et al. (2018). "Explore, Exploit, and Explain" (Bart). RecSys. [Abstract] https://static1.squarespace.com/static/5ae0d0b48ab7227d232c2bea/t/5ba85dac7817f764cdda68f4/1537760712983/bart_recsys.pdf
- Hansen, C., Mehrotra, R., Hansen, C., Brost, B., Maystre, L., Lalmas, M. (2021). "Shifting Consumption towards Diverse Content on Music Streaming Platforms." WSDM. [Abstract: metadata] https://ir.webis.de/anthology/2021.wsdm_conference-2021.30
- Stamenkovic, D. et al. (2022). SMORL. WSDM. [Abstract] https://arxiv.org/abs/2110.15097
- Ren et al. (2026). "Learning to Alleviate Familiarity Bias in Video Recommendation" (LAFB). WWW. [Abstract] https://arxiv.org/abs/2602.07987
- Abdollahpouri, H., Essinger, S. (2018). "Towards effective exploration/exploitation in sequential music recommendation." arXiv 1812.03226. [Not read] https://arxiv.org/pdf/1812.03226
