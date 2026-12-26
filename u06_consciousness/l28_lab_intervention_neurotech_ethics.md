---
title: "Lab: Intervention, Neurotechnology and Research Ethics: Better Than What?"
unit: "VI"
lesson: 28
type: lab
tags: [treatment, placebo, randomized-trial, neuromodulation, brain-computer-interface, neuroethics]
difficulty: introductory
duration: "60 mins"
---

# Lab: Intervention, Neurotechnology and Research Ethics: Better Than What?

**Goal:** see people get better with nothing done, and split an improvement into its parts; deal the results of a trial again, to see how often the lot alone does as much; silence a cell of a small decoder and mend the reading; and then compare groups in the counts of a real trial. This lab goes with the concept page [Intervention, Neurotechnology and Research Ethics: Better Than What?](l28_concept_intervention_neurotech_ethics.qmd), which has the sources of what is said there about treatments and devices.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked runs and question (a) of Steps 1, 2 and 3 go with the class; the rest is for later. Where a question says "predict" or "guess", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u06_consciousness/l28_lab_intervention_neurotech_ethics.ipynb)

## Setup

- **What is invented and what is real.** Steps 1 to 3 are invented models: we chose their people, their results and their cells. The one exception is a pair of percents in Step 2, from a published trial. Exercise 1 has the counts of a real trial.
- **Nothing to download.** The counts are typed in their cell.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of [Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-people). **Fits the evidence:** the claim says no more than the evidence shows. **Too strong:** the evidence supports a weaker version of the claim itself, with the same subject and direction, and a smaller size, a narrower condition or a "can". **Not supported:** the evidence goes against it, or there is none, and no such version is left.

The next cell has the imports, a seeded generator for the draws of Exercise 1, and the people of [Enrolled in the worst month](l28_concept_intervention_neurotech_ethics.qmd#c2-worst): four people with migraine. Each has a usual number of headache days, and a month is that number plus a **swing** of -4, 0 or +4 days, all equally likely.

```python
from itertools import combinations, product
import numpy as np

rng = np.random.default_rng(28)
USUAL = (14, 16, 18, 20)     # four people: headache days in their usual month
SWING = (-4, 0, 4)           # a month is this far from the usual, equally often
print(len(USUAL) * len(SWING), "possible first months, all as likely")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
12 possible first months, all as likely
~~~
</details>

The swings average 0, so whatever the first month was, each person's next month is on average the usual one.
<!-- #endregion -->

## Step 1: Better anyway

A study enrolls whoever has a first month at the **line** or over it. The function `enrolled` goes through the 12 possible first months, keeps those that reach the line, and gives two means: the first month of those kept, and the month that is expected next, which is their usual one. Nobody is treated.

The function `improvement` has the [three parts of an improvement](l28_concept_intervention_neurotech_ethics.qmd#c2-parts), in points of relief: the **course** (4), which comes with nothing done; the **belief** of being treated, from 0 to 1, times what the **expectation** gives (5); and the treatment's own **effect** (3), only if it is given.

The cell runs two lines, 10 and 20 days. Then it gives the improvement of four groups, and the difference between a group with the medicine and one with a placebo, twice. In `blind kept` the belief is the same in both groups; in `blind broken` it is higher in the group with the medicine, for instance because a side effect tells.

```python
def enrolled(line, usual=USUAL, swing=SWING):
    """Mean first month of those at the line or over it, and the mean next."""
    pairs = product(usual, swing)
    chosen = [(u, u + s) for u, s in pairs if u + s >= line]
    first = sum(month for _, month in chosen) / len(chosen)
    later = sum(u for u, _ in chosen) / len(chosen)
    return first, later

def improvement(given, belief, course=4, expect=5, effect=3):
    """The course, the belief times the expectation, and the effect if given."""
    return course + belief * expect + given * effect

for line in (10, 20):
    first, later = enrolled(line)
    print(f"line {line}: {first:.1f} days at first, {later:.1f} expected next")

for name, given, belief in (("nothing", 0, 0), ("placebo", 0, 1),
                            ("given unknown", 1, 0), ("given known", 1, 1)):
    print(f"{name:14s}{improvement(given, belief):3d}")
print("blind kept:  ", improvement(1, 0.5) - improvement(0, 0.5))
print("blind broken:", improvement(1, 0.9) - improvement(0, 0.5))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
line 10: 17.0 days at first, 17.0 expected next
line 20: 21.5 days at first, 18.5 expected next
nothing         4
placebo         9
given unknown   7
given known    12
blind kept:   3.0
blind broken: 5.0
~~~
</details>

- **The line.** A line of 10 days leaves nobody out, and the mean does not change. With a line of 20 the mean is expected to fall by 3 days, and nobody did anything: the line kept more months that had swung up than months that had swung down.
- **The four groups.** The group that gets the medicine and knows it improves by 12 points, and only 3 of them are the medicine's own effect. The group with the placebo improves by 9: 4 of them come with nothing done.
- **The two differences.** With the same belief in both groups, the course and the expectation cancel, and the difference is the effect, 3. With more belief in the group with the medicine, the difference is 5: 2 of those points come from the belief.
<!-- #endregion -->

**(a)** Now the study enrolls from 22 days. Who can be enrolled? Work out both means by hand, and predict: is the fall larger or smaller than from 20 days, and why? Then run `enrolled(22)`.

```python
# (a) TODO: your prediction first;
#     then print the two means that enrolled(22) gives
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
first, later = enrolled(22)
print(f"line 22: {first:.1f} days at first, {later:.1f} expected next")
~~~

~~~text
line 22: 23.0 days at first, 19.0 expected next
~~~

Only two first months reach the line, 22 and 24: those of the people whose usual months are 18 and 20, each swung up by 4. Their mean is 23 at first, and 19 is expected next.

The fall is 4 days, larger than the 3 days from a line of 20, because the line is more extreme. From 20 days, one of the four first months enrolled was a usual one (20, with a swing of 0). From 22, both had swung up by 4 days, and that whole swing is expected to go.
</details>
<!-- #endregion -->

**(b)** The belief in the group with the medicine is now 0.7. Complete the belief of the placebo group so that the difference is the medicine's own effect.

**(c)** In a trial of another medicine the belief is 0.9 in its group and 0.2 in the placebo group, and the groups end 3.5 points apart. Judge: "So the medicine acts." Use `improvement` with `effect=0`.

```python
# (b) Complete the blank, then uncomment.
# print(improvement(1, 0.7) - improvement(0, ____))

# (c) TODO: the difference between the groups if the medicine has no effect
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
print(improvement(1, 0.7) - improvement(0, 0.7))
print(improvement(1, 0.9, effect=0) - improvement(0, 0.2, effect=0))
~~~

~~~text
3.0
3.5
~~~

**(b)** The blank is 0.7. With the same belief in both groups, only the effect is left in the difference.

**(c)** **Not supported.** With no effect at all, the model gives the same 3.5 points: they can come from the belief alone. This trial cannot say whether the medicine acts. First its blind has to be mended, so that the two groups believe the same.
</details>
<!-- #endregion -->

## Step 2: Deal again

Now the groups are made by lot, and we ask [how often the lot alone](l28_concept_intervention_neurotech_ethics.qmd#c3-deal) would give a difference as large. Suppose that the treatment did nothing: then each person would have had the same result in either group. So the results stay as they are, and the names of the groups are dealt again in every possible way.

The function `deals` counts the deals in which the treated have a sum at least as large as the real one, and all the deals. As in Lesson 4, we call a result **rare** if it comes in 5% of the deals or fewer. The function `needed` gives the **number needed to treat**: one over the difference between the shares who respond, that is, how many people are treated, on average, for one more response than without the treatment.

The first trial has six people, with these points of relief: 8, 6 and 4 for the treated, and 5, 2 and 1 for the others. The second has the same results twice over (`A + A` joins two lists), so it has twelve people. The last line uses the shares who responded in [a trial with a sham](l28_concept_intervention_neurotech_ethics.qmd#c3-trial): rehabilitation of the arm after a stroke, 47% with pulses to the vagus nerve and 24% with a sham.

```python
def deals(treated, others):
    """How many deals of these results give as large a sum, and of how many."""
    results = treated + others
    sums = [sum(group) for group in combinations(results, len(treated))]
    return sum(s >= sum(treated) for s in sums), len(sums)

def needed(treated, others):
    """The number needed to treat, from the two shares who respond."""
    return 1 / (treated - others)

A, B = [8, 6, 4], [5, 2, 1]
for treated, others in ((A, B), (A + A, B + B)):
    hits, ways = deals(treated, others)
    print(f"{len(treated)} a group: {hits} of {ways}, {hits / ways:.1%}")
print(f"47% against 24%: number needed to treat {needed(0.47, 0.24):.1f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
3 a group: 2 of 20, 10.0%
6 a group: 10 of 924, 1.1%
47% against 24%: number needed to treat 4.3
~~~
</details>

- **Three a group.** Two of the 20 deals do as much: the real one, and the one in which the treated have 8, 6 and 5. That is 10% of the deals, so the result is not rare.
- **Six a group.** The means of the two groups are the same as before, and so is the difference between them. But now only 1.1% of the deals do as much: the result is rare. The same difference says more when it comes from more people.
- **The number needed to treat.** The shares are 23 points apart. So about 4.3 people get the pulses, on average, for one more response than with the sham.
<!-- #endregion -->

**(a)** Another invented trial, by lot: four treated people, `[9, 6, 5, 3]`, and four others, `[7, 4, 2, 1]`. Guess first: in what share of the deals does the lot alone give as much? Then run `deals`. Is the result rare?

```python
# (a) TODO: your guess first; then run deals on the two lists
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
hits, ways = deals([9, 6, 5, 3], [7, 4, 2, 1])
print(f"{hits} of {ways}, {hits / ways:.1%}")
~~~

~~~text
11 of 70, 15.7%
~~~

The lot alone does as much in 11 of the 70 deals, 15.7%: the result is not rare. That does not show that the treatment does nothing. It shows that this trial cannot tell its effect from the lot.
</details>
<!-- #endregion -->

**(b)** Half of the people treated respond. Complete the share of the others so that the number needed to treat is 5.

```python
# (b) Complete the blank, then uncomment.
# print(f"{needed(0.5, ____):.1f}")
```

<!-- #region -->
<details><summary>Solution of (b)</summary>

~~~python
print(f"{needed(0.5, 0.3):.1f}")
~~~

~~~text
5.0
~~~

The blank is 0.3. A number needed to treat of 5 is one over 0.2, so the groups are 20 points apart: 50% and 30%.
</details>
<!-- #endregion -->

## Step 3: Read, break, mend

A **brain-computer interface** turns a recording of the brain into a command without the muscles. Its **decoder** is the part that reads the cells. [The lesson's decoder](l28_concept_intervention_neurotech_ethics.qmd#c4-decoder) is invented, and has four cells: `right`, `left`, `up` and `down`, numbered 0, 1, 2 and 3. A real decoder reads many more cells and learns its weights.

- **From the movement to the rates.** An attempted movement is a pair $(x, y)$, each number from $-1$ to $1$: right is $(1, 0)$, down is $(0, -1)$ and rest is $(0, 0)$. At rest each cell gives 10 spikes a second. An attempted movement in a cell's own direction adds up to 8, and one in the opposite direction takes up to 8 away. The function `rates` gives the four rates; the cells listed in `silent` give 0 whatever is attempted.
- **From the rates to the movement.** The function `read` takes each cell's distance from its rest, multiplies it by the cell's weights and adds the products.

The cell reads three attempted movements in three ways: with all the cells and the old weights; with the `right` cell silent and the old weights; and with the `right` cell silent and new weights, in which `right` no longer counts and `left` counts double.

```python
AIMS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])      # right, left, up, down
REST, GAIN = 10, 8

def rates(move, silent=()):
    """Spikes a second of the four cells for an attempted move (x, y)."""
    out = REST + GAIN * AIMS @ np.array(move)
    out[list(silent)] = 0
    return out

def read(rate, weights):
    """The move that the decoder reads: each cell's distance from rest, weighted."""
    return ((rate - REST) @ weights).tolist()

OLD = AIMS / (2 * GAIN)
NEW = OLD.copy()
NEW[0], NEW[1] = 0, AIMS[1] / GAIN        # the right cell out, the left one doubled

for name, move in (("right", (1, 0)), ("rest", (0, 0)), ("up", (0, 1))):
    print(f"{name:6s}all cells {read(rates(move), OLD)},",
          f"right silent {read(rates(move, [0]), OLD)},",
          f"new weights {read(rates(move, [0]), NEW)}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
right all cells [1.0, 0.0], right silent [-0.125, 0.0], new weights [1.0, 0.0]
rest  all cells [0.0, 0.0], right silent [-0.625, 0.0], new weights [0.0, 0.0]
up    all cells [0.0, 1.0], right silent [-0.625, 1.0], new weights [0.0, 1.0]
~~~
</details>

- **All cells.** Each of the three movements is read as it was attempted.
- **`right` silent, old weights.** The decoder takes the silence for a rate far under the rest, as if the person were attempting left. So the cursor drifts left even at rest, at -0.625, and an attempt to go right comes out as -0.125, a little to the left. Up still reads 1.0 in its own direction, with the same drift added.
- **`right` silent, new weights.** The three movements are read as attempted again. `left` still carries the direction: its rate falls when the person attempts right, and rises when the person attempts left.
<!-- #endregion -->

**(a)** Now `up` (cell 2) falls silent, and `right` works. Predict, then run with the weights `OLD`: what is read at rest, and when the person attempts down, `(0, -1)`?

```python
# (a) TODO: your prediction first; then read rest and down with cell 2 silent
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
for name, move in (("rest", (0, 0)), ("down", (0, -1))):
    print(f"{name}: {read(rates(move, [2]), OLD)}")
~~~

~~~text
rest: [0.0, -0.625]
down: [0.0, -1.125]
~~~

At rest the cursor drifts down. An attempt to go down is read as -1.125, past the -1 that was attempted: down is too fast. With `up` working, its rate would fall from 10 to 2 when the person attempts down; silent, it is at 0, further from its rest.
</details>
<!-- #endregion -->

**(b)** Complete the new weights for a silent `up`, and check them for up, down and rest.

**(c)** Now `up` and `down` are both silent. Compare `rates((0, 1), [2, 3])` with `rates((0, 0), [2, 3])`. Which weights can tell the two apart?

```python
# (b) Complete the blank, then uncomment.
# mended = OLD.copy()
# mended[2], mended[3] = 0, AIMS[3] / ____
# for name, move in (("up", (0, 1)), ("down", (0, -1)), ("rest", (0, 0))):
#     print(f"{name:5s}{read(rates(move, [2]), mended)}")

# (c) TODO: print the two sets of rates
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
mended = OLD.copy()
mended[2], mended[3] = 0, AIMS[3] / GAIN
for name, move in (("up", (0, 1)), ("down", (0, -1)), ("rest", (0, 0))):
    print(f"{name:5s}{read(rates(move, [2]), mended)}")

print("up:  ", rates((0, 1), [2, 3]))
print("rest:", rates((0, 0), [2, 3]))
~~~

~~~text
up   [0.0, 1.0]
down [0.0, -1.0]
rest [0.0, 0.0]
up:   [10 10  0  0]
rest: [10 10  0  0]
~~~

**(b)** The blank is `GAIN`: `down` is read alone, with its old weight doubled, and the three movements come out as attempted.

**(c)** None. The four rates are the same for up and for rest, and a decoder has only the rates to read: the same rates give the same reading with any weights. New weights mend the reading only while another cell still carries the direction.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: A third comparison, and small trials

The **International Stroke Trial** assigned 19,435 people with a stroke by lot to aspirin or not. The counts in the next cell were made on 2026-12-25 from the supplement of [Sandercock and others (2011)](https://doi.org/10.1186/1745-6215-12-101), "The International Stroke Trial database", which is published under a Creative Commons Attribution license (CC BY).

- **What is counted.** In each pair, the first number is the people who were **dead or dependent** on others at six months, and the second is all the people of that group. So a lower share is better.
- **Who is left out.** From all three comparisons, the 150 people whose outcome is unknown. From the second, 362 more, and from the third, 981 more, for whom the table has no yes or no.
- **Two rows you have met.** The concept page compares [aspirin by lot, and sent home on aspirin](l28_concept_intervention_neurotech_ethics.qmd#c3-three). Only the first row compares the groups that the lot made.

The function `share` gives the share dead or dependent. The function `small(n)` draws 4000 invented trials with `n` people a group, in which the true shares are those of the lot's table, and gives the share of the trials where aspirin looks no better: as many people dead or dependent with it as without it, or more. Run the cell as it is.

```python
# (dead or dependent at six months, people): International Stroke Trial, counted
# from the supplement of Sandercock and others (2011), CC BY
COUNTS = {
    "aspirin by lot": {"yes": (6000, 9639), "no": (6125, 9646)},
    "sent home on aspirin": {"yes": (6234, 11479), "no": (5599, 7444)},
    "aspirin in the 3 days before": {"yes": (2591, 3917), "no": (8944, 14387)},
}

def share(pair):
    """The share of the people who were dead or dependent."""
    return pair[0] / pair[1]

def small(n, trials=4000):
    """Of trials with n people a group, the share where aspirin looks no better."""
    lot = COUNTS["aspirin by lot"]
    with_it = rng.binomial(n, share(lot["yes"]), trials)
    without = rng.binomial(n, share(lot["no"]), trials)
    return (with_it >= without).mean()

for name in ("aspirin by lot", "sent home on aspirin"):
    yes, no = COUNTS[name]["yes"], COUNTS[name]["no"]
    print(f"{name}: {share(yes):.1%}; without: {share(no):.1%}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
aspirin by lot: 62.2%; without: 63.5%
sent home on aspirin: 54.3%; without: 75.2%
~~~
</details>

Both rows point the same way, with fewer people dead or dependent with aspirin. By lot the difference is 1.3 points; between those sent home on aspirin and the rest it is 20.9.
<!-- #endregion -->

**(a)** With `share`, compute the two shares for "aspirin in the 3 days before" the stroke, and their difference. Which way does it point, against the lot? The people who had taken it were 73 years old on average, and the others 71.

**(b)** Run `small` for 100, 1000 and 5000 people a group.

**(c)** Judge each claim:

1. "Taking aspirin in the days before a stroke makes its outcome worse."
2. "In a trial with 100 people a group aspirin did not look better, so it does nothing."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
before = COUNTS["aspirin in the 3 days before"]
yes, no = share(before["yes"]), share(before["no"])
print(f"{yes:.1%}; without: {no:.1%}; {100 * (yes - no):.1f} points apart")

for n in (100, 1000, 5000):
    print(f"{n} a group: aspirin looks no better in {small(n):.0%}")
~~~

~~~text
66.1%; without: 62.2%; 4.0 points apart
100 a group: aspirin looks no better in 46%
1000 a group: aspirin looks no better in 29%
5000 a group: aspirin looks no better in 11%
~~~

**(a)** 66.1% with aspirin before the stroke and 62.2% without: about 4 points more people dead or dependent with it. By lot, there were fewer with aspirin, so this points the other way round. (The share with aspirin by lot is also 62.2%. That is a coincidence: the groups are different.)

**(b)** This run gives 46%, 29% and 11%. The draws vary a little, so yours can differ if you run the cell again. Worked out exactly, without draws, the shares are about 46%, 29% and 10%.

**(c)**

1. **Not supported.** Nobody was assigned to take aspirin before the stroke. Those who took it were older, and probably took it for a reason, a diseased heart or vessels. That is a third cause: it can lead both to the aspirin and to a worse outcome.
2. **Not supported.** In these draws the shares do differ, by 1.3 points, and still aspirin looks no better in nearly half of the trials with 100 people a group. A small trial misses so small a difference nearly half of the time, so its result says very little about whether there is one.
</details>
<!-- #endregion -->

## Summary

- People who are enrolled because they are at their worst are expected to be better the next time, with nothing done, if what is measured swings. In the model, the more extreme line gave the larger fall.
- In the model, the difference between the medicine and the placebo is the medicine's own effect when course and belief are the same in both groups. With no effect at all, a broken blind gave 3.5 points.
- The same difference was not rare with three people a group, and rare with six. The number needed to treat is one over the difference between the shares who respond.
- In the lesson's decoder a silent cell pushes the cursor even at rest. New weights mended it while the opposite cell still carried the direction, and no weights could once both were silent.
- In the counts of a real trial, the groups made by lot, the groups sent home with or without aspirin, and the groups that had or had not taken it before gave three different answers. Only the first comparison was made fair by the lot.
- This is the last lesson. Its [case file and the other exercises](l28_exercises_intervention_neurotech_ethics.qmd) are on the exercise page.
