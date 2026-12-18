# A Skip Is Not a No

*What skipped songs say about the music people come to love, and how smaller artists can be heard more.*

I've had a lot of downs in my life, and every time, it's music that picks me back up. It connects people, breaks language barriers, helps them understand other cultures, and brings out the best in them.

I always wanted to learn music, but for lots of reasons I never got the chance. So when I see someone with the talent to make it or perform it, I feel immense joy, respect, and gratitude.

That's why I started this. I want to help people find artists they might never have come across, and explore and experience new music. And I hope that in turn helps those artists believe in their work, and inspires them to keep going.

It starts with something small that we all do.

You're listening to a new playlist. A song by someone you've never heard starts, and 40 seconds in you skip it. Should your music app ever show you that artist again?

It's easy to read a skip as a "no". I spent this project testing that on listening logs from Yandex Music, and the answer changed how I think about skips:

- **Artists people have skipped are some of the best places to look for artists they will love.**
- **How someone skipped matters,** not only that they did.
- **Smaller artists gain the most** when a recommender pays attention to this.

## What I Wanted to Measure

Most recommenders are judged on whether people play what they suggest. I cared about something slower: whether a person finds an artist and *keeps coming back*.

So I counted **loved discoveries**. Someone chooses to play a song by an artist whose songs they had never finished before, then comes back to that artist by choice on at least two later days in the next month. ("Finished" means played at least halfway.)

I also tracked **smaller artists** separately: everyone outside the group of big artists that takes 80% of all plays. They get only 20% of plays, but they made up **29% of loved discoveries** in an early count. So a lot of the music people come to love is music that rarely gets played. (Any single discovery of a smaller artist was slightly *less* likely to last: 20% did, against 23% for bigger ones.)

## What a Skip Really Says

**At first, a skip looks like bad news.** When someone was recommended a song they had never finished before, they chose to play and finish it again within 30 days 7.5% of the time if they had finished it, and 3.7% if they had skipped it.

So I tried the obvious thing: push songs down when they resemble recent skips. **It didn't help.** Recommendations got very slightly worse.

The reason may be in what a skip is compared with. Next to a song you finished, a skipped song looks weak. Next to a similar song you've *never heard*, it looks strong: people were about **three times as likely** to later choose and finish a recommended song they had skipped (2.1% against 0.7%). A skip at least means the song reached you, and perhaps that it was close to your taste.

That led to a very simple recommender: **show people the artists they recently sampled but never finished a song by.** On new listeners, it found as many loved discoveries as the best standard model I had tried by then, and far more by smaller artists.

## Putting It Together

There turned out to be two kinds of loved discovery:

- **Second chances:** artists you had started before, but never finished a song by.
- **First meetings:** artists you had never started at all.

Simple methods were good at one or the other. So I trained a model to choose 20 artists for each person, drawing on both. It looks at what similar listeners play, how big and fast-growing an artist is, how their music sounds, and how you skipped them: how long ago, how far you got, how often you tried, and whether you chose the song yourself.

One thing was a choice of values, not of maths. I gave smaller artists a fixed boost. In early tests it cost about 3% of loved discoveries overall, and found 43% more by smaller artists. I thought that was worth it.

## Did It Work?

Before building any of these recommenders, I set aside 540,054 listeners, and did not look at their results until everything was fixed. Then I ran one test, on a later period than the model had learned from. 140,891 of those listeners had at least one loved discovery to find.

This is the share of their loved discoveries that appeared in a list of 20 artists:

![Share of loved discoveries found in a list of 20 artists. Popular artists: 6.1% for all artists, 0.0% for smaller artists; Artists they recently sampled: 8.1% for all artists, 5.1% for smaller artists; Standard model (ALS): 9.7% for all artists, 0.6% for smaller artists; Simple mix of the two above: 11.2% for all artists, 4.2% for smaller artists; The new model: 15.4% for all artists, 10.6% for smaller artists.](final_test.svg)

| List of 20 | All artists | Smaller artists |
|---|---|---|
| Popular artists | 6.1% | 0.0% |
| Artists they recently sampled | 8.1% | 5.1% |
| Standard model (ALS) | 9.7% | 0.6% |
| Simple mix of the two above | 11.2% | 4.2% |
| The new model, without the boost | 15.9% | 6.7% |
| **The new model** | **15.4%** | **10.6%** |

**It found 38% more than the simple mix, and two and a half times as much by smaller artists.**

The second number owes a lot to the boost, which the simple mix didn't have. Without it, the model still found more of both: 42% more overall, and 58% more by smaller artists.

I also checked, on an earlier group of listeners, what happens if a simple mix gives smaller artists a similar share of places. The model still found roughly 40% to 90% more by them, depending on the mix. A mix made almost entirely of smaller artists came close, within 14%, but found far less overall. That check came after I had seen the results, so treat it as a rough guide.

The standard model's 0.6% stands out. It finds plenty of music people love, but almost none of it by smaller artists. If you judge a recommender only by its overall score, you may never notice.

**And skips mattered.** I compared versions of the model, without the boost, that knew different things:

- Knowing about skips at all was worth **21%** more loved discoveries.
- Knowing *how* they skipped, not just when, was worth **6%** on its own. When I shuffled those details between artists, almost all of that gain disappeared.

The details help choose who deserves a second chance. They don't help with artists you've never tried.

## Where It Falls Short

- **Lists became more alike.** The 100 most shown artists took 39% of all places, against 20% in the simple mix.
- **It is slightly worse at second chances** than the mix (by 6%), because it gives some of those places to first meetings.
- **The smallest artists are still hard to reach.** For artists under 100 listeners in the sample, the model found only 4.4%. Most were never among the artists it could choose from.
- **Sound alone was not the answer.** I hoped audio similarity would bring up smaller artists that listening data misses. Giving it places in the pool of artists to choose from made that pool worse.

## What This Doesn't Show

- **It looks back at what people did.** It doesn't prove that showing these lists would lead to more loved discoveries. Only a live test could.
- **People's choices were shaped by Yandex's own recommender,** which I did not compare against.
- **It is one service, over about ten months.** Other places and platforms may differ. I looked for a second public music log to check this on. It would need the same listeners over several months, with artists, times and skips. I didn't find one I could use.
- **"Smaller" means smaller in this data,** not a measure of how well known someone is.
- **I can't say why anyone skipped.** Taste, mood and a busy moment all look the same in a log.

**If you have listening logs from another service, I'd love to see this tested there.** You wouldn't need to share any data: the test could run on your side, and the overall results would be enough. The plan to follow is written down in the notes below. I'd want to know the answer whichever way it goes: please [open an issue on GitHub](https://github.com/shravnchandr/music_discovery/issues).

## If You Build Music Recommenders

1. **Don't treat a skip as a no.** Penalising songs similar to skipped ones didn't help here. Giving skipped artists a second chance did, in tests on past listening.
2. **Report smaller artists separately.** An overall score can hide that they are missing.
3. **Ask for smaller artists directly.** Asking the same standard model for 500 smaller artists, not 500 artists of any size, more than doubled how many of people's first meetings with them were in reach.
4. **Decide openly how much to favour them.** There is no neutral setting. Leaving it at zero is also a choice.

## If You Love Music

Go back to someone you skipped. Most won't be for you, but one of them might be an artist you keep. And somewhere, that artist gets one more reason to keep going.

---

### Notes

- **Data:** [Yambda-5B](https://huggingface.co/datasets/yandex/yambda), an open, anonymised dataset from Yandex Music (Ploshkin et al., 2025, [arXiv:2505.22238](https://arxiv.org/abs/2505.22238)).
- **Method:** the plan for the final test was written down before it ran, and it ran once. The table shows Recall@20, averaged over listeners. The 95% interval for the 38% gain is 36.4% to 39.3%; for smaller artists it is 146% to 160% more.
- **To repeat the test elsewhere:** follow the plan for E08 step 7 in the [experiment log](experiments/e08-loved-discoveries.md). It needs a listener ID, artist, time, how much of each song was played, and whether the listener chose it. A simple skipped-or-not flag would cover part of it.
- **Earlier work:** others have shown that a skip isn't always a dislike, and that hearing a song again can help it stick. Some studies also found that treating skips as negatives helps predict the next song. [Related work](related_work.md) explains what this project adds.
- **The boost for smaller artists** was chosen from earlier tests on other listeners.
- **Everything, including what failed,** is in [EXPERIMENTS.md](../EXPERIMENTS.md). Main sources: E07 for what a skip says, E08 steps 1 to 7 for discovery, and E08 step 8 for the comparison with mixes that give smaller artists a similar share of places.
- **How this was made:** I did this project with the help of AI tools for the code, analysis and writing, and independent reviews caught several mistakes along the way.
