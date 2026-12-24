---
title: "Lab: Social Cognition, Empathy, and Creativity: Whose Knowledge, Whose Feeling?"
unit: "IV"
lesson: 16
type: lab
tags: [theory of mind, false belief, trust, creativity, false consensus, moral judgment, numpy, pandas]
difficulty: introductory
duration: "60 mins"
---

# Lab: Social Cognition, Empathy, and Creativity: Whose Knowledge, Whose Feeling?

**Goal:** build a machine that keeps two accounts, its own and another person's, and damage it; see what a person who stops trusting no longer hears;
ask what a count of new ideas counts; and then read what thousands of real people answered about their peers and about two trains. This lab goes
with the concept page
[Social Cognition, Empathy, and Creativity: Whose Knowledge, Whose Feeling?](l16_concept_social_cognition_empathy_creativity.qmd), which has the
sources of what is said there about people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Step 1 go with the class; Steps 2 and 3 and the two exercises of *Your Turn* are for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u04_emotion_behavior/l16_lab_social_cognition_empathy_creativity.ipynb)

## Setup

- **One download.** Exercise 1 of *Your Turn* downloads a table of 25 MB. Nothing else is downloaded, and Colab has NumPy and pandas.
- **What is real here.** Steps 1 to 3 are invented: they show what a model does. Exercises 1 and 2 use the answers of real people.
- **The estimate.** From $k$ yes among $n$ answers, the rule of
  [section 2 of the concept page](l16_concept_social_cognition_empathy_creativity.qmd#c2-own) estimates a share of $\frac{k + 1}{n + 2}$. It is as
  if one yes and one no had been heard before the first answer.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and computes one estimate.

```python
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

print(f"3 yes among 8 answers: an estimate of {(3 + 1) / (8 + 2):.2f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
3 yes among 8 answers: an estimate of 0.40
~~~
</details>

The share of yes in these eight answers is $\frac{3}{8}$, about 0.38. The estimate is a little nearer to one half. You will meet the rule again in
Step 2, where the answers are promises kept or broken.
<!-- #endregion -->

## Step 1: A machine that keeps two accounts

An invented story: Rosa puts her keys in the drawer, as Luis sees. She leaves. Luis moves them to the bag. She comes back. Where will she look?

To answer, a machine needs two accounts of the same keys: where they are, and where Rosa last saw them. In the cell below, `KEYS` is the story, as a
list of moves: each one has a place and the set of people who saw it. The function `account` gives the last place that a person saw. The function
`ask` prints three answers: where the person will look, where the keys are now, and where they were at first.

The machine can be damaged in two ways. With `own=True` it uses only one account, its own. With `hold=1` it holds only the last move of the story; if
the person did not see that move, it answers with what it knows itself. The cell asks the whole machine, and then the two damaged ones.

```python
KEYS = [("drawer", {"Rosa", "Luis"}), ("bag", {"Luis"})]    # place, who saw it

def account(story, person):
    """The last place where the person saw the keys."""
    places = [place for place, saw in story if person in saw]
    return places[-1] if places else None

def ask(story, person="Rosa", own=False, hold=None):
    """Three answers; own: only one account; hold: only the last moves held."""
    held = story[-hold:] if hold else story
    now = held[-1][0]
    look = now if own else account(held, person) or now
    print(f"{person} will look: {look}; now: {now}; at first: {held[0][0]}")

ask(KEYS)
ask(KEYS, own=True)
ask(KEYS, hold=1)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
Rosa will look: drawer; now: bag; at first: drawer
Rosa will look: bag; now: bag; at first: drawer
Rosa will look: bag; now: bag; at first: bag
~~~
</details>

The whole machine says that Rosa will look in the drawer, although it knows that the keys are in the bag. Both damaged machines send her to the bag:
what the machine knows has leaked into its account of Rosa. The damage is not the same in the two, and the answer about Rosa does not show it.
<!-- #endregion -->

**Your part.**

**(a)** The two damaged machines give the same wrong answer about Rosa. Which question tells them apart?

**(b)** Change the story: write `seen`, the story in which Rosa sees the move, and ask the three machines. Which is now wrong about Rosa?

**(c)** Complete `moves`, a story of three moves in which Rosa will look in the bag and Luis on the shelf.

**(d)** Judge: "The machine passed `seen`, so it reads beliefs."

```python
# Complete the blanks, then uncomment.
# seen = [("drawer", {"Rosa", "Luis"}), ("bag", {____})]                       # (b)
# ask(seen)
# ask(seen, own=True)
# ask(seen, hold=1)
# moves = [("drawer", {"Rosa", "Luis"}), ("bag", {____}), ("shelf", {____})]   # (c)
# ask(moves)
# ask(moves, "Luis")
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
seen = [("drawer", {"Rosa", "Luis"}), ("bag", {"Rosa", "Luis"})]
ask(seen)
ask(seen, own=True)
ask(seen, hold=1)
moves = [("drawer", {"Rosa", "Luis"}), ("bag", {"Rosa", "Luis"}),
         ("shelf", {"Luis"})]
ask(moves)
ask(moves, "Luis")
~~~

~~~text
Rosa will look: bag; now: bag; at first: drawer
Rosa will look: bag; now: bag; at first: drawer
Rosa will look: bag; now: bag; at first: bag
Rosa will look: bag; now: shelf; at first: drawer
Luis will look: shelf; now: shelf; at first: drawer
~~~

**(a)** Where the keys were at first. The machine with only its own account says the drawer, which is right: it still holds the whole story. The
machine that holds one move says the bag. Where the keys are now does not tell them apart: both say the bag.

**(b)** None. All three say the bag, and the keys are there. When Rosa knows what the machine knows, the leak does not show.

**(c)** `{"Rosa", "Luis"}` and then `{"Luis"}`. For the bag, `{"Rosa"}` is right too: Luis misses that move and sees the next one.

**(d)** Not supported. With `own=True` the machine passes `seen` too, and it uses no account of Rosa at all.
</details>
<!-- #endregion -->

## Step 2: Who stops hearing

This is the invented loan of [section 5 of the concept page](l16_concept_social_cognition_empathy_creativity.qmd#c5-trust): lending a bike. If the
promise to bring it back is kept, the loan brings 15 points; if it is broken, it costs 10; not lending gives 0. The break-even is
$\frac{10}{15 + 10} = 0.40$. A person lends while the estimate that the promise will be kept is not under it.

The function `trust` follows 4,000 people, each with one partner, for 30 meetings:

- `keeps` is how often the partner keeps a promise;
- `start` is the yes and the no heard before the first meeting: one and one, as in the rule;
- `hears` says whether the result is learned also without lending. With `hears=False`, a person who does not lend hears nothing.

It prints how many would still lend after the last meeting, and the mean points of a meeting. The first partner keeps 8 promises in 10, so he deserves
trust. How many of the 4,000 will still trust him at the end?

```python
def trust(keeps, hears=False, start=(1, 1), people=4000, meetings=30):
    """Lend while the estimate is not under the break-even; +15 kept, -10 broken."""
    rng = np.random.default_rng(16)
    kept = rng.random((meetings, people)) < keeps
    yes, no = np.full(people, start[0]), np.full(people, start[1])
    points = 0
    for now in kept:
        lends = yes / (yes + no) >= 10 / (15 + 10)
        points += np.where(now, 15, -10)[lends].sum()
        learns = lends | hears  # who does not lend hears nothing
        yes, no = yes + (learns & now), no + (learns & ~now)
    lends = yes / (yes + no) >= 10 / (15 + 10)
    print(f"{100 * lends.mean():.0f}% still trust;",
          f"{points / people / meetings:+.1f} points a meeting")

trust(0.8)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
78% still trust; +7.9 points a meeting
~~~
</details>

The other 22% no longer trust a partner who keeps 8 promises in 10. For most of them the first promise was broken: the estimate fell to
$\frac{1}{3}$, about 0.33, under the break-even. They stopped lending, heard nothing more, and the estimate stayed where it was.
<!-- #endregion -->

**Your part.**

**(a)** Predict, then run `trust(0.8, hears=True)`: the same partner, but everybody learns what he does, lending or not.

**(b)** Now a partner under the break-even, who keeps 3 promises in 10: run `trust(0.3)` and `trust(0.3, hears=True)`. There are two errors, to
distrust a partner who deserves trust and to trust one who does not. Which error does silence protect? Why do more people still trust this partner when
they hear?

**(c)** Complete `trust(0.8, start=(____, 1))` with the least whole number for which a broken first promise does not end the trust.

**(d)** Judge: "I stopped trusting him and never had a bad day since, so I was right about him."

```python
# Uncomment one line at a time; in (c), complete the blank first.
# trust(0.8, hears=True)        # (a)
# trust(0.3)                    # (b)
# trust(0.3, hears=True)        # (b)
# trust(0.8, start=(____, 1))   # (c)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
trust(0.8, hears=True)
trust(0.3)
trust(0.3, hears=True)
trust(0.8, start=(2, 1))
~~~

~~~text
100% still trust; +9.9 points a meeting
2% still trust; -0.3 points a meeting
15% still trust; -0.8 points a meeting
99% still trust; +9.9 points a meeting
~~~

**(a)** 100%, and +9.9 points a meeting, not +7.9. The partner is the same. What changed is what people hear.

**(b)** Silence protects the wrong distrust: in the worked run it lasted to the end in 22% of the people, and in (a) in almost nobody. A wrong trust
mostly ends in both cases, and 2% or 15% is left. Whoever is silent stops for good at the first estimate under the break-even. Whoever hears can come
back over it by chance, after some promises kept.

**(c)** 2. After one broken promise the estimate is 2 of 4, one half, and that is not under 0.40. With 1 it is 1 of 3. At the end 99% still trust
him.

**(d)** Not supported. With nothing lent, nothing is heard: with a good partner there would have been no bad day either.
</details>
<!-- #endregion -->

## Step 3: More ideas, more new ideas

How many uses can you find for a brick? One way to score the answers is to count the **new** ideas: those that nobody else in the group gave. What does
that number count?

The function `score` is an invented model. Everybody draws uses for a brick in the same way from one list of 300, a few common and many rare. In the
code, `p=chance` makes the first ideas of the list more likely, `replace=False` keeps a person from giving the same idea twice, and `~np.isin(a, b)`
marks the ideas of `a` that are not in `b`. The other people give 8 each. One more person gives `ideas` of them, and `score` prints how many are new
and what percentage that is, on average over 2,000 tries.

```python
def score(ideas, others=50, tests=2000):
    """Ideas from one list of 300; new: none of the other people gave it."""
    rng = np.random.default_rng(16)
    chance = 1 / np.arange(1, 301)  # the first ideas are the common ones
    chance = chance / chance.sum()
    def give(n):
        return rng.choice(300, size=n, replace=False, p=chance)
    taken = np.concatenate([give(8) for person in range(others)])
    new = np.mean([(~np.isin(give(ideas), taken)).sum() for test in range(tests)])
    print(f"{ideas} ideas: {new:.1f} new, {100 * new / ideas:.0f}% of them")

score(8)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
8 ideas: 1.5 new, 18% of them
~~~
</details>

This person gives 8 ideas, as each of the 50 others did, and draws them as they did. Even so, 18% of the ideas are new, on average. In this model a new
idea is a matter of chance.
<!-- #endregion -->

**Your part.**

**(a)** Run `score(4)` and `score(16)`. What happens to the number of new ideas? And to their share?

**(b)** Run `score(8, others=10)` and `score(8, others=200)`. Did the way of having ideas change?

**(c)** Complete `score(____)` with the least number of ideas that gives 2 new ones or more on average, with 50 other people.

**(d)** Name two things that the model leaves out.

**(e)** Judge: "He gave 16 ideas and I gave 4, and he had over four times as many new ones, so he is four times as creative."

```python
# Uncomment one line at a time; in (c), complete the blank first.
# score(4)                 # (a)
# score(16)                # (a)
# score(8, others=10)      # (b)
# score(8, others=200)     # (b)
# score(____)              # (c)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
score(4)
score(16)
score(8, others=10)
score(8, others=200)
score(11)
~~~

~~~text
4 ideas: 0.7 new, 17% of them
16 ideas: 3.3 new, 21% of them
8 ideas: 3.5 new, 44% of them
8 ideas: 0.3 new, 4% of them
11 ideas: 2.1 new, 19% of them
~~~

**(a)** On average the number goes from 0.7 to 3.3. The share moves little, from 17% to 21%.

**(b)** No. The 8 ideas are drawn from the same list in the same way, and 44% of them are new beside 10 people, 4% beside 200. New means new in this
group.

**(c)** 11. With 10 ideas the mean is 1.9.

**(d)** For example: whether an idea is of use, and how one idea leads to another.

**(e)** Not supported. Here both draw from the same list in the same way, and the count is still over four times as high. He gave more ideas.
</details>
<!-- #endregion -->

## Your Turn

Try each one before you open its solution. Exercise 2 uses what the first cell of Exercise 1 makes.

### Exercise 1: What do your peers do? 7,205 people

[Many Labs 2](https://doi.org/10.1177/2515245918810225), by Klein and others (2018), collected answers at many sites. Its data are
[on OSF](https://osf.io/fanre/), under the license [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Here you use one of its tables.

One of its questions: a crew has filmed you as you praise a supermarket. Would you sign a release, so that the film can be used in an advertisement? And
what percentage of your peers would sign?

The next cell is given. It downloads the table and keeps in `film` the people with an estimate and an answer of their own. It also defines three
functions. `estimates` prints the mean estimate of those who would sign and of those who would not, and then the truth of these answers. `gaps` gives,
site by site, the first group's mean minus the second's. In it, `unstack` turns the two answers into two columns, one row for each site. `allowed` is
for Exercise 2.

```python
URL = "https://osf.io/download/cwjp3/?version=1"
path = Path("/tmp/many_labs_2_slate_1.csv")
if not path.exists():
    urllib.request.urlretrieve(URL, path)  # 25 MB
names = {"source": "site", "ross.s1.1_1_TEXT": "guess", "ross.s1.2": "own",
         "haus1.1": "turn", "haus1.1t_3": "turn_s",
         "haus2.1": "push", "haus2.1t_3": "push_s"}
data = pd.read_csv(path, usecols=list(names)).rename(columns=names)
film = data[data.guess.between(0, 100) & data.own.notna()]    # own: 1 signs, 2 not

def estimates(rows):
    """What each group estimates that its peers would do, and the truth."""
    for code, who in [(1, "would sign"), (2, "would not")]:
        group = rows[rows.own == code]
        print(f"{who}: {len(group)} people,",
              f"mean estimate {group.guess.mean():.0f}%")
    print(f"in fact {100 * (rows.own == 1).mean():.0f}% would sign;",
          f"mean of all estimates {rows.guess.mean():.0f}%")

def gaps():
    """Site by site: mean estimate of those who would sign minus the others'."""
    means = film.groupby(["site", "own"]).guess.mean().unstack()
    return means[1] - means[2]

def allowed(act):
    """Who calls the act permissible, answers in under 4 seconds left out."""
    rows = data[data[act].notna() & (data[act + "_s"] >= 4)]
    print(f"{act}: {100 * (rows[act] == 1).mean():.0f}% of {len(rows)} people")

print(len(data), "people,", data.site.nunique(), "sites;",
      len(film), "with an estimate")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
7263 people, 74 sites; 7205 with an estimate
~~~
</details>

Before you go on, write down your own answers: would you sign, and what percentage of your peers would?
<!-- #endregion -->

**(a)** Run `estimates(film)`. How far is each group from the truth of these answers? And the mean of all?

**(b)** Perhaps people who would sign live where more people sign: a third cause, the site. In how many sites is the gap over 0? What is its mean?
**Hint:** `gaps()` gives one number for each site.

**(c)** By [section 2 of the concept page](l16_concept_social_cognition_empathy_creativity.qmd#c2-fair), people who have only their own answer would be
33 points apart. Does the gap here show an error? What else would you ask them?

**(d)** Judge: "Most people think that others are like them, and they are wrong."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
estimates(film)
gap = gaps()
print(f"gap over 0 in {(gap > 0).sum()} of {len(gap)} sites;",
      f"mean {gap.mean():.0f} points")
~~~

~~~text
would sign: 3892 people, mean estimate 69%
would not: 3313 people, mean estimate 43%
in fact 54% would sign; mean of all estimates 57%
gap over 0 in 73 of 74 sites; mean 23 points
~~~

**(a)** 54% would sign. Those who would sign estimate 69%, 15 points over; those who would not estimate 43%, 11 points under. The mean of all is 57%,
3 points from the truth.

**(b)** In 73 of 74 sites, with a mean of 23 points. Here people are compared with others of their own site, and the gap is still there: the site does
not explain it.

**(c)** The gap between the two groups is 26 points (23 within the sites), less than 33, so it does not show one. Ask them what else they know, for example how many other people they have heard. And
compare the effect of their own answer with that of another person's answer. In
[a study that did so](https://doi.org/10.1037//0022-3514.67.4.596), their own affected the estimate more.

**(d)** Too strong. A version that fits: "On average, people estimate more of what they would do." These are means of two
groups, so they do not say what most people think. Each group is off, by 15 and 11 points, toward its own answer. By (c), a fair count of that answer
can set two groups even further apart, so this does not show an error of reasoning.
</details>
<!-- #endregion -->

### Exercise 2: Two trains, the same deaths

The same table has the answers to two stories. In both, a train will kill five people.

- **Turn:** a person on board turns the train to another track, where it kills one.
- **Push:** a person pushes a large man in front of the train. He dies, and the train stops.

Is the act permissible? Nobody in the table answered both. The function `allowed` prints the percentage of yes, and leaves out the answers given in under
4 seconds.

**(a)** What does the model of [section 4 of the concept page](l16_concept_social_cognition_empathy_creativity.qmd#c4-blame), with its two weights,
belief and harm, predict for the two acts? Then run `allowed("turn")` and `allowed("push")`. What do people say?

**(b)** Name two things in which the acts differ. Can these data say which one counts? What stories would?

**(c)** Judge each claim:

1. "71% of people would turn the train."
2. "People judge an act only by what happens."
3. "The model of two weights is wrong."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
allowed("turn")
allowed("push")
~~~

~~~text
turn: 71% of 3614 people
push: 18% of 3488 people
~~~

**(a)** It predicts the same judgment. In both, the person knows that one will die and five will live, and so it happens. People judge them apart: 71% of
3,614 people call the turn permissible, and 18% of 3,488 people the push.

**(b)** For example: in the turn the death is a side effect, and in the push it is the means; the turn is done from far away, and the push by one's own
hands. These data do not say which one counts, because the two change together. Stories that change one thing at a time would.

**(c)**

1. Not supported. They call the act permissible, which does not say that they would do it. In
   [a study with a real case](https://doi.org/10.1177/0956797617752640), in which people believed that mice would get a shock, their answers on paper
   did not predict what they did.
2. Not supported. The deaths are the same, and the judgments are not.
3. Too strong. A version that fits: "It leaves out how the harm comes about."
</details>
<!-- #endregion -->

## Summary

- Two kinds of damage gave the same wrong answer about Rosa. A question about the start of the story told them apart, and a story in which she knew
  everything hid both.
- In the model, a person who stopped lending heard nothing more, so the distrust of a good partner stayed.
- The number of new ideas went up with the number of ideas given, and down with the size of the group. The way of having ideas was the same for everybody.
- On average, people estimated more of what they would do. The gap was smaller than that of people who have only their own answer, so by itself it did not
  show an error.
- Two acts with the same deaths were judged very differently, and a model of belief and harm did not predict it.
- To practice by hand, go to the [exercise page](l16_exercises_social_cognition_empathy_creativity.qmd). Lesson 17 is about psychosis, hallucinations
  and belief.
