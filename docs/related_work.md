# Related work

How the discovery work (E08) compares with earlier studies. Last searched in December 2026.

**In short:** most of the ideas here have been studied separately. I did not find a study that puts them together: using how a listener skipped an artist to decide who gets a second chance, judging it by whether they come back, and reporting smaller artists separately. That is what one round of searching turned up, not proof that nobody has done it. Companies may also do this without publishing it.

Each source is marked by how it was read: **[Read]** means I searched the full text and read the relevant passages, not every page; **[Abstract]** means only the abstract.

## What others had already shown

**A skip is not always a no.** This is well established, so it is not a finding of this project.
- SoundCloud researchers found that skips "strongly correlate with positive interactions", and chose not to use them as negative signals ([Demir et al. 2017](https://arxiv.org/abs/1706.00218)) [Read].
- Deezer researchers noted that people skip their favourite tracks at almost the same rate as others ([Afchar and Hennequin 2020](https://arxiv.org/abs/2008.11406)) [Read].
- A 2026 user study offered "Listen", "Not now" and "Skip". "Not now" was mostly about mood or context, even for tracks people liked, while "Skip" mostly meant they disliked the sound or style ([*Beyond Skipping*](https://doi.org/10.5281/zenodo.25230798), authors not named on the record) [Abstract].

**Hearing something again can help.** In a six-week study of 19 Spotify users, the more often a new song was suggested, the more likely they were to return to it ([Manolovitz and Ogihara 2020](https://archives.ismir.net/ismir2020/paper/000013.pdf)) [Read]. The authors also argue that songs dropped after an uncertain first listen are missed opportunities. This is the closest earlier version of the "second chance" idea, for songs and not artists, and it does not use skips from logs.

**A discovery should be judged by whether people come back.**
- The study above proposed a "retention rate" for this.
- Spotify optimised podcast recommendations for long-term listening, and found that the shows people are most likely to try are often not the ones they stick with ([Maystre et al.](https://arxiv.org/abs/2302.03561)) [Read].
- *Music Discovery Quality and the Value of Familiarity* uses repeated listening to judge how good a discovery was, and predicts it from how familiar the music is to the listener ([Escobedo et al., RecSys 2026](https://doi.org/10.1145/3773078.3841296)) [Abstract]. **This is the closest recent paper to the idea of loved discoveries.** Its abstract does not mention skips or smaller artists.

**New artists need their own model.** Training for artist discovery, not filtering a general model, more than doubled accuracy for one model type on Yambda-5B ([Jindal et al. 2026](https://doi.org/10.1145/3779211.3793165)) [Read]. They count the next new artist played, not whether the listener returns, and leave out plays under 20% of a track, which removes many skips.

**Smaller artists are served worse.** Two common models were less accurate for less popular artists ([Trainor and Turnbull 2023](https://arxiv.org/abs/2309.11671)) [Read]. Adjusting a ranking to favour less popular items is also a known method ([Abdollahpouri et al. 2019](https://arxiv.org/abs/1901.07555)) [Abstract], so the fixed boost used here is not new.

## Where others found something different

**Using skips as negatives has helped elsewhere.** Here, penalising songs similar to skipped ones made recommendations very slightly worse. Other studies report gains from treating skips or dislikes as negatives:
- when predicting the next track in a session ([Seshadri and Knees 2023](https://arxiv.org/abs/2309.11623); [Seshadri et al. 2024](https://arxiv.org/abs/2409.07367)) [Read]
- in internet radio, where explicit dislikes as negatives improved accuracy, and skips helped as an extra *input* ([Mei et al. 2024](https://arxiv.org/abs/2406.04488)) [Read]

These don't contradict each other directly. They ask what should play next in this session; this project asks which new artists someone will return to over the next month. The result here covers only the penalties that were tested, and should not be read as "negative feedback never helps". The radio study agrees with this project on one point: skips are useful information to give a model.

A 2026 study of 100 listeners adds a caution. Over half of the gain from a skip-aware model came from predicting tracks the original listener had *skipped*, and people did not significantly prefer its suggestions ([*Is the Next Track Always Right?*](https://doi.org/10.5281/zenodo.24282785), authors not named on the record) [Abstract]. Gains on past data, including the ones here, may not be gains people notice.

## What this project adds

As far as I found:
1. **Skipped and half-heard artists as a source of recommendations,** tested against standard models on later returns.
2. **A measure of what the details of a skip are worth.** Knowing how far someone got, how often they tried and who chose the song found 6% more loved discoveries than knowing only when.
3. **Splitting discoveries into second chances and first meetings,** which need different methods.
4. **A large test, planned in advance,** with smaller artists reported separately. It ran once, on 140,891 listeners not used before.

## What was searched

Searches covered skips as feedback, repeated exposure, discovery and returning to artists, artist popularity bias, items shown but not chosen, and work using Yambda. They were in English. The arXiv listing of papers that use Yambda could not be loaded, so recent ones may be missing. One paper on turning an artist's potential listeners into adopters, using Last.fm data (*Two-Sided Value-Based Music Artist Recommendation in Streaming Music Services*), looked relevant but could not be opened.
