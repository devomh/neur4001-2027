---
title: "Lab: Executive Function and Personality: Holding, Stopping, Choosing"
unit: "IV"
lesson: 15
type: lab
tags: [executive function, stroop, stop signal, inhibition, iowa gambling task, bayes, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Executive Function and Personality: Holding, Stopping, Choosing

**Goal:** hold a rule against a habit, measure a brake that nobody sees and damage it, and then see what 617 healthy people take in a card game.
This lab goes with the concept page
[Executive Function and Personality: Holding, Stopping, Choosing](l15_concept_executive_function_personality.qmd), which has the sources of what is
said there about people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Step 1 go with the class; Steps 2 and 3 and the two exercises of *Your Turn* are for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u04_emotion_behavior/l15_lab_executive_function_personality.ipynb)

## Setup

- **One download.** Exercise 1 of *Your Turn* downloads an archive of 273 kB. Nothing else is downloaded, and Colab has NumPy.
- **What is real here.** Steps 1 to 3 are simulated: they show what a model does. Exercises 1 and 2 use the cards that real people took. Exercise 2
  adds invented numbers, and says which.
- **Four words for Step 1.** The **habit** is a strong, practised answer. The **skill** is how well the other answer is practised. The **help** is
  what the rule adds to that other answer while you hold the rule in mind. The **margin** is skill plus help, minus the habit.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and computes one margin.

```python
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

print(f"skill 2, help of the rule 6, habit 5: a margin of {2 + 6 - 5:+}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
skill 2, help of the rule 6, habit 5: a margin of +3
~~~
</details>

The margin is over zero: with this help, the answer that the rule asks for is stronger than the habit. Without any help the margin would be $-3$.
<!-- #endregion -->

## Step 1: A rule that helps, a rule that does not

The rule is "say the color of the ink". The word RED is printed in blue ink, and the habit is to read it. As in
[section 1 of the concept page](l15_concept_executive_function_personality.qmd#c1-rule), the strengths are invented: skill 2, habit 5. The model turns
the margin into a probability:

$$P = \frac{1}{1 + e^{-\text{margin}}}$$

When the word and the ink agree, as RED in red ink, the habit gives the right answer too, so it is added and not taken away. The function `right`
gives the probability of the right answer, and `sheet` prints it for both kinds of word. The cell compares a rule held well, with a help of 6, and
a rule held badly, with a help of 1. Before you run, predict which of the four percentages will be low.

```python
def right(rule, habit=5, skill=2, conflict=True):
    """The probability of the answer that the rule asks for."""
    margin = skill + rule + (-habit if conflict else habit)
    return 1 / (1 + np.exp(-margin))

def sheet(rule, **strengths):
    """Right answers when word and ink disagree, and when they agree."""
    apart = right(rule, **strengths)
    same = right(rule, conflict=False, **strengths)
    print(f"right answers: {100 * apart:.0f}% when word and ink disagree,",
          f"{100 * same:.0f}% when they agree")

sheet(6)
sheet(1)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
right answers: 95% when word and ink disagree, 100% when they agree
right answers: 12% when word and ink disagree, 100% when they agree
~~~
</details>

One number of the four is low: the weak rule, when word and ink disagree. When they agree, both rules look the same, because the habit gives the
right answer there.
<!-- #endregion -->

**Your part.** Predict each result, then uncomment its line and run.

**(a)** A help of 3. Which of the two numbers shows that the rule is weak?

**(b)** The help stays at 1, but naming ink has been practised a lot: the skill is 7. What did practice do?

**(c)** What is the least whole help that gives 80% or more when word and ink disagree? The skill and the habit are again 2 and 5.

**(d)** The help is 6 and the habit is 9. The rule is as strong as in the worked run. What changed?

```python
# Uncomment one line at a time; in (c), complete the blank first.
# sheet(3)                        # (a)
# sheet(1, skill=7)               # (b)
# print(f"{right(____):.2f}")     # (c)
# sheet(6, habit=9)               # (d)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
sheet(3)
sheet(1, skill=7)
print(f"help 4: {right(4):.2f}; help 5: {right(5):.2f}")
sheet(6, habit=9)
~~~

~~~text
right answers: 50% when word and ink disagree, 100% when they agree
right answers: 95% when word and ink disagree, 100% when they agree
help 4: 0.73; help 5: 0.88
right answers: 27% when word and ink disagree, 100% when they agree
~~~

**(a)** The first, 50%. The margin is $2 + 3 - 5 = 0$: the two answers are equally strong. The second number stays at 100%, because with no conflict the
habit gives the right answer.

**(b)** Practice did what the rule did: 95% and 100%, as in the worked run with a help of 6. In both, the margin is +3 when word and ink disagree.

**(c)** 5. A help of 4 gives 0.73, which is not enough.

**(d)** The habit is stronger, so the same rule is now too weak: 27% when word and ink disagree. A low score here does not say that the rule
got weaker.
</details>
<!-- #endregion -->

## Step 2: Measure a brake that nobody sees

In a stop task, an arrow says "press". In some trials a **stop signal** comes a little later, after a **delay**, and says "do not press". If the person
presses all the same, it is a **failed stop**. When a stop succeeds there is nothing to time: no press comes. So how long does the **brake** take?

The model of [section 2 of the concept page](l15_concept_executive_function_personality.qmd#c2-race) is a race. The press and the stop run
separately, and whichever finishes first decides. If 30% of the stops fail, the stop finished at about the moment by which 30% of the presses are
done. That moment, minus the delay, is the **stopping time**.

The function `race` simulates one person: 4,000 trials with the arrow alone, and 4,000 with a stop signal. `go` is the mean time of a press, `stop` is
the mean time that the brake takes, and both vary from trial to trial. The line `limit = ...` uses only what an experimenter sees: the presses alone,
and the share of failed stops. The delay, which the experimenter sets, is taken away in the last line. The brake put in takes 210 ms on average.
Will the experimenter find it?

```python
def race(go=450, stop=210, delay=200, n=4000):
    """n presses alone, n with a stop signal: what is seen, the time it gives."""
    rng = np.random.default_rng(15)
    def presses():
        return go - 50 + rng.normal(0, 50, n) + rng.exponential(50, n)
    alone, signal = presses(), presses()
    escaped = signal < delay + rng.normal(stop, 15, n)    # the press finished first
    limit = np.quantile(alone, escaped.mean())            # the k-th fastest press
    print(f"failed stops {100 * escaped.mean():.0f}%;",
          f"mean press {alone.mean():.0f} ms,",
          f"in failed stops {signal[escaped].mean():.0f} ms;",
          f"stopping time {limit - delay:.0f} ms")

race()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
failed stops 30%; mean press 451 ms, in failed stops 377 ms; stopping time 214 ms
~~~
</details>

The experimenter finds 214 ms, near the 210 put in. It is not equal, because presses and brake vary from trial to trial. No
single stop was timed: the number comes from the whole set of trials.
<!-- #endregion -->

**Your part.** Predict, then run.

**(a)** Change only the delay, to 150 and then to 300. What happens to the failed stops? And to the stopping time?

**(b)** In the worked run, compare the mean of the presses in failed stops with the mean of all the presses alone. Why are the first ones faster?

**(c)** Which delay, among 150, 200, 250 and 300, gives failed stops nearest to one half?

**(d)** Judge: "With a delay of 300 ms she fails most stops, so she has little control."

```python
# Uncomment one line at a time; in (c), complete the blank first.
# race(delay=150)      # (a)
# race(delay=300)      # (a)
# race(delay=____)     # (c)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
race(delay=150)
race(delay=300)
race(delay=250)
~~~

~~~text
failed stops 9%; mean press 451 ms, in failed stops 342 ms; stopping time 214 ms
failed stops 82%; mean press 451 ms, in failed stops 426 ms; stopping time 208 ms
failed stops 60%; mean press 451 ms, in failed stops 406 ms; stopping time 211 ms
~~~

**(a)** The failed stops go from 9% to 82%, and the stopping time hardly moves: 214 and 208 ms. Here the share follows the delay, not the brake,
which was the same in both runs.

**(b)** 377 ms against 451. A press escapes only if it finishes before the stop does, so the fast ones escape and most of the slow ones are held back.

**(c)** 250 ms: 60% of the stops fail, 10 points from one half. With 200 ms it was 30%, 20 points away.

**(d)** Not supported. The brake is the same one that let only 9% escape with a delay of 150 ms. The signal came too late.
</details>
<!-- #endregion -->

## Step 3: Break the brake

Now damage the model. The function is `race` again. In the worked run it gave 30% of failed stops, a mean press of 451 ms and a stopping time of
214 ms.

**(a)** Damage it in two ways, one at a time: a brake that takes 260 ms (`stop`), and then presses that take 400 ms on average (`go`).
Predict which of the two gives more failed stops, then run. Which number says whose brake is slower?

**(b)** A person has the slow brake, 260 ms, and waits before pressing: a mean press of 500 ms. Compare the failed stops with those of the worked run.

**(c)** What does this model leave out? Name two things.

**(d)** Judge: "He fails no more stops than other people, so his brake is as good as theirs."

```python
# Complete each blank, then uncomment the line.
# race(stop=____)              # (a)
# race(go=____)                # (a)
# race(stop=____, go=____)     # (b)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
race(stop=260)
race(go=400)
race(stop=260, go=500)
~~~

~~~text
failed stops 60%; mean press 451 ms, in failed stops 406 ms; stopping time 261 ms
failed stops 60%; mean press 401 ms, in failed stops 356 ms; stopping time 211 ms
failed stops 30%; mean press 501 ms, in failed stops 427 ms; stopping time 264 ms
~~~

**(a)** Neither: 60% both times. A brake 50 ms slower and presses 50 ms faster change the race by the same amount. The stopping
time tells them apart: 261 ms against 211, so the first brake is the slower one. The mean press, 451 against 401 ms, shows who acts faster.

**(b)** 30% again, as in the worked run. But the stopping time is 264 ms, not 214. The wait hides the slow brake.

**(c)** For example: why a person wants to act, whether the signal was noticed, and what the person feels.

**(d)** Not supported. He may wait, as the person of (b) does. The share of failed stops does not tell, and the stopping time does.
</details>
<!-- #endregion -->

## Your Turn

Try each one before you open its solution. Exercise 2 uses the table `cards` that the first cell of Exercise 1 makes.

### Exercise 1: What 617 healthy people take

[Data from 617 Healthy Participants Performing the Iowa Gambling Task](https://doi.org/10.5334/jopd.ak), by Steingroever and others, collects ten
studies of the card game of [section 3 of the concept page](l15_concept_executive_function_personality.qmd#c3-decks). The archive is
[on OSF](https://osf.io/8t7rm/), under the license [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Here you use the first 95 cards
of each person.

The game was not the same in all ten. Seven used the decks of section 3, in one of two variants. In the other three, the article says, "the good decks
become gradually better, whereas the bad decks become gradually worse". For this lesson we counted the points on the cards that people took, study by
study, from the archive's files of wins and losses:

| Deck | Points a card, on average, in the ten studies |
|---|---|
| A | loses 26 to 34 |
| B | loses 27 to 64: about the same as A, or worse |
| C and D | win 23 to 30 |

The next cell is given. It downloads the archive and makes `cards`, with one row for each person and one column for each card. The numbers 1 to 4 are
the decks A to D. It also defines two functions: `decks(first, last)` prints the share of each deck from one card to another, and `favorites()` prints
how many people took each deck most often.

```python
URL = "https://osf.io/download/5pfey/?version=4"
path = Path("/tmp/steingroever_igt_v4.zip")
if not path.exists():
    urllib.request.urlretrieve(URL, path)
folder = zipfile.ZipFile(path)
names = [f"IGTdataSteingroever2014/choice_{n}.csv" for n in (95, 100, 150)]
tables = [np.genfromtxt(folder.open(name), delimiter=",", skip_header=1)
          for name in names]
cards = np.vstack([table[:, 1:96] for table in tables])   # 1 to 4 for decks A to D

def decks(first=1, last=95):
    """The share of each deck, from one card to another."""
    part = cards[:, first - 1:last]
    print(", ".join(f"{name} {100 * (part == deck).mean():.0f}%"
                    for deck, name in enumerate("ABCD", 1)))

def favorites():
    """How many people took each deck most often; a tie counts for each deck."""
    counts = np.array([(cards == deck).sum(axis=1) for deck in range(1, 5)])
    most = (counts == counts.max(axis=0)).sum(axis=1)
    print(", ".join(f"{name} {people}" for name, people in zip("ABCD", most)))

print(len(cards), "people,", cards.shape[1], "cards each")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
617 people, 95 cards each
~~~
</details>

The article describes all of them as healthy. What they do is a comparison for any other group, not a sign of damage.
<!-- #endregion -->

**(a)** By the means, which decks should a person take? Write down what you expect healthy people to do, then run `decks()` and `favorites()`. What do
they take?

**(b)** In the game of section 3, A and B have the same mean; in these studies B's is about the same or worse. What sets B apart from A, that could
explain why more people take it?

**(c)** Run `decks(1, 19)` and `decks(77, 95)`, the first 19 cards and the last 19. What was learned, and what was not?

**(d)** Judge: (1) "Healthy people learn to leave the losing decks." (2) "B is his favorite deck: he does not care about the future, a frontal sign."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
decks()
favorites()
decks(1, 19)
decks(77, 95)
~~~

~~~text
A 15%, B 32%, C 23%, D 30%
A 20, B 277, C 111, D 226
A 21%, B 36%, C 19%, D 24%
A 12%, B 28%, C 28%, D 32%
~~~

**(a)** C and D. But B, a losing deck, is the most taken, with 32% of the cards. It is also the most common favorite: of 277 people, against 226 for D,
111 for C and 20 for A. These four add to more than 617, because a tie counts for each deck.

**(b)** How often it loses. In the game of section 3, B and D lose on one card in ten, and A and C on five in ten. The ten studies are close to this. By our
counts from the archive's files of wins and losses, B and D lost on 9 to 11% of the cards taken from them, and A and C on 47 to 62%. A
person who takes B seldom sees a loss.

**(c)** The two losing decks together fall from 57% to 40% of the cards. A falls to little more than half of what it was, from 21% to 12%: that
was learned. B only falls from 36% to 28%, and at the end it is still taken about as often as C, a good deck.

**(d)** (1) Too strong. A version that fits: "In time they take fewer cards from the losing decks, and still 40% at the end." (2) Not supported. B is the
most common favorite among healthy people. And these data have nobody with damage to compare with.
</details>
<!-- #endregion -->

### Exercise 2: A line that calls people impaired

Somebody proposes a line for this game: "under half of the cards from C and D, impaired". Test the line on the 617 healthy people of Exercise 1.

**(a)** The share of good cards of each person is `good = np.isin(cards, [3, 4]).mean(axis=1)`. What share of the healthy people falls under 0.5? And
under 0.4?

**(b)** Now three invented assumptions. Of the people with damage to the ventromedial prefrontal cortex (the part of the front of the frontal lobe that is
low and near the midline), 90% fall under the first line. Of the people sent for the test, 1 in 10 has such damage. The other nine score like these
healthy people. How probable is the damage after a score under the line?

**(c)** With the line at 0.4, 40% of the people with the damage fall under it (invented too). Is that line better? What is lost?

**(d)** Judge: "He is under the line, so his ventromedial prefrontal cortex is damaged."

**Hint:** use the rule in odds, from [Lesson 4](../u01_foundations/l04_concept_neural_coding_evidence.qmd#c1-bayes). The odds before are 1 to 9. Multiply
them by the ratio: the share under the line with the damage, divided by the share without it. Odds of $o$ are a probability of $\frac{o}{1 + o}$.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
good = np.isin(cards, [3, 4]).mean(axis=1)
for line, hit in [(0.5, 0.9), (0.4, 0.4)]:
    healthy = (good < line).mean()
    ratio = hit / healthy
    odds = ratio / 9
    print(f"line {line}: {100 * healthy:.0f}% of the healthy under it;",
          f"ratio {ratio:.1f}, odds {odds:.2f},",
          f"probability {odds / (1 + odds):.2f}")
~~~

~~~text
line 0.5: 45% of the healthy under it; ratio 2.0, odds 0.22, probability 0.18
line 0.4: 17% of the healthy under it; ratio 2.4, odds 0.27, probability 0.21
~~~

**(a)** 45% and 17%. The first line calls nearly half of these healthy people impaired.

**(b)** 0.18. The ratio is 2.0, so the odds go from 1 to 9, which is 0.11, to 0.22. Damage elsewhere in the frontal lobe, or to both amygdalae, can
lower the score too ([section 3 of the concept page](l15_concept_executive_function_personality.qmd#c3-damage)). If some of the nine have it, the ratio
may be lower still.

**(c)** Hardly better: the ratio is 2.4 and the probability 0.21. And this line misses 60% of the people with the damage, where the first missed 10%.

**(d)** Too strong. A version that fits: "The damage is somewhat more probable than before the test, and still much less probable than not." With these
numbers it was 0.10 before the score, and it is 0.18 after.
</details>
<!-- #endregion -->

## Summary

- In the model, a weak rule shows where the habit gives the wrong answer. When word and ink agreed, a rule held badly looked as good as one held well.
- The time of a stop can be measured without seeing one: from the presses, the delay and the share of failed stops.
- The same share of failed stops came from a slow brake and from fast presses, and waiting hid a slow brake. The stopping time told them apart.
- Healthy people took many cards from a losing deck whose losses are rare. In time they took fewer, and did not stop.
- A line on that game's score called nearly half of the healthy people impaired. With the invented numbers, a score under it made the damage a little
  more probable, and still improbable.
- To practice by hand, go to the [exercise page](l15_exercises_executive_function_personality.qmd). Lesson 16 is about social cognition, empathy and
  creativity.
