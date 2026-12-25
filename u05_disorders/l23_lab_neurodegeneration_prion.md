---
title: "Lab: Neurodegeneration and Prion Disease: Copies, a Reserve and a Line"
unit: "V"
lesson: 23
type: lab
tags: [neurodegeneration, dementia, prion, alzheimer, reliable-change, openneuro, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Neurodegeneration and Prion Disease: Copies, a Reserve and a Line

**Goal:** count the silent years of a protein that copies itself; see two people with the same loss cross a line in different years; find how far two
visits of an unchanged person can differ by chance; and then read the real scores of 88 people. This lab goes with the concept page
[Neurodegeneration and Prion Disease: Copies, a Reserve and a Line](l23_concept_neurodegeneration_prion.qmd), which has the sources of what is said
there about people and diseases.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked runs and question (a) of Steps 1, 2 and 3 go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u05_disorders/l23_lab_neurodegeneration_prion.ipynb)

## Setup

- **What is real here.** Steps 1 to 3 are invented models: their protein, their people and their test are numbers that we chose. The table of
  Exercise 1, which Exercise 2 uses again, is real.
- **One cell downloads.** The given cell of Exercise 1, in *Your Turn*, downloads a table of 1.7 kB. Colab has every package.
- **What this lab is not.** Nothing here diagnoses anyone, and no score in it is a test to take at home. Someone who is worried about their memory, or
  about another person's, should talk to a doctor.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of
[Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-people). **Fits the evidence:** the claim says no more than the evidence
shows. **Too strong:** the evidence supports a weaker version of the claim itself, with the same subject and direction, and a smaller size, a narrower
condition or a "can". **Not supported:** the evidence goes against it, or there is none, and no such version is left. If a claim is too strong,
rewrite it so that it fits.

The next cell has the imports, and the first years of the copies of [the concept page](l23_concept_neurodegeneration_prion.qmd#c2-copies). One unit of
a protein has taken a wrong shape: it is the **seed**. In the model, each misfolded unit gives its shape to normal units of the same protein. The
**copy rate** is how many new misfolded units each one makes in a year, and here it is 1.

```python
import urllib.request
from pathlib import Path

import numpy as np

seed, rate = 1, 1.0
print(f"after 1 year: {seed * (1 + rate):.0f},",
      f"after 10: {seed * (1 + rate) ** 10:.0f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
after 1 year: 2, after 10: 1024
~~~
</details>

With a rate of 1, every unit adds one more each year, so the number doubles: 2 after one year, and ten doublings give 1024.
<!-- #endregion -->

## Step 1: How long is it silent?

In the model, signs begin when the misfolded units reach a **line**, and here the line is 1000000000 units. The time before that is the **silent
time**. Two functions:

- `copies` gives the number of misfolded units after some years, $s(1 + c)^t$, with the seed $s$ and the copy rate $c$;
- `silent` turns that around, and gives the years until the line $N$: $\frac{\ln(N/s)}{\ln(1 + c)}$. It is for a seed under the line and a rate over 0.

The run takes one seed and a rate of 1.

```python
LINE = 1000000000  # the units at which signs begin

def copies(years, seed=1, rate=1.0):
    """The misfolded units: each one makes `rate` new ones a year."""
    return seed * (1 + rate) ** years

def silent(line, seed=1, rate=1.0):
    """The years until the units reach the line, starting from `seed` of them."""
    return np.log(line / seed) / np.log(1 + rate)

print(f"after 20 years {copies(20):.0f}, after 30 years {copies(30):.0f}")
print(f"silent years {silent(LINE):.1f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
after 20 years 1048576, after 30 years 1073741824
silent years 29.9
~~~
</details>

After 20 of the 29.9 silent years, the units are only about a thousandth of the line. The last ten years multiply them by 1024, and that takes them
over it. In the model, the signs come late and then fast, although the rule is the same every year.
<!-- #endregion -->

**(a)** Predict, and then run `silent(LINE, seed=1000000)`. How many years earlier do the signs begin than with one seed?

**(b)** Complete `silent(LINE, rate=____)` with the copy rate, to two decimals, that gives about 90 silent years.

**(c)** With that rate, run `copies(30, rate=...)`. At about 30 years the fast protein, with its rate of 1, passed the line. How far under the line is
the slow one then?

**(d)** Kuru is a prion disease whose silent time can exceed 50 years. Someone says: "The model shows why kuru
could stay silent for 50 years." Judge the claim. What does the model leave out?

```python
# (a) Predict first. Then uncomment the line and run it.
# print(f"{silent(LINE, seed=1000000):.1f}")

# (b) Complete the line, and uncomment it.
# print(f"{silent(LINE, rate=____):.1f}")

# (c) Complete the line with the rate of (b), and uncomment it.
# print(f"{copies(30, rate=____):.0f}")
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
early = silent(LINE, seed=1000000)
print(f"(a) {early:.1f} years, {silent(LINE) - early:.1f} earlier")
print(f"(b) {silent(LINE, rate=0.26):.1f} years")
print(f"(c) {copies(30, rate=0.26):.0f} units")
~~~

~~~text
(a) 10.0 years, 19.9 earlier
(b) 89.7 years
(c) 1026 units
~~~

**(a)** 10.0 years, which is 19.9 years earlier. A seed a million times larger does not make the silent time a million times shorter: it starts where
one seed arrives after about 20 years, and from there the two grow in the same way.

**(b)** 0.26. The rate has to make $(1 + c)^{90}$ equal to the line, and that gives $1 + c \approx 1.259$. A rate of about a quarter of the first one
makes the silent time about three times as long.

**(c)** 1026 units, about a millionth of the line. Somebody who counted signs alone would see nothing in this person, and the protein has been
multiplying for 30 years.

**(d)** **Too strong.** What fits: "A number that multiplies can stay silent that long." The model of (b) is silent for longer than 50 years, so a long
silence is possible with nothing but copies. It does not show that this is what happened in kuru. The model leaves out that cells clear away
proteins, that there is only so much space and so much normal protein, and that cells are damaged on the way. It also does not say what sets the line
and the rate: we chose both. What is known of kuru is on [the concept page](l23_concept_neurodegeneration_prion.qmd#c2-prion).
</details>
<!-- #endregion -->

## Step 2: A reserve and a line

Now the other side: not the protein, but what the person can still do. In this model a person has an **ability** in points, 30 at most, and the
degeneration takes the same number of points each year, the **loss**. Daily life needs 24 points: that is the line here. In the model, dementia begins
in the first whole year in which the ability is **under** the line. Exactly at the line is not under it.

The two people of [the concept page](l23_concept_neurodegeneration_prion.qmd#c1-reserve) lose 2 points a year. Person A starts at 30, and person B at 26.

```python
def ability(year, start, loss):
    """The points the person still reaches, of 30."""
    return start - loss * year

def crosses(start, loss, line=24):
    """The first whole year in which the ability is under the line."""
    for year in range(101):
        if ability(year, start, loss) < line:
            return year
    return "never"

for start in (30, 26):
    print("start", start, " year 3:", ability(3, start, 2),
          " under the line from year", crosses(start, 2))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
start 30  year 3: 24  under the line from year 4
start 26  year 3: 20  under the line from year 2
~~~
</details>

At year 3 both have lost 6 points. Person A is exactly at the line, and not yet under it; person B has been under it since year 2. The same loss gives
dementia two years apart in this model, because the two started at different heights. So the loss alone does not tell you who has dementia.
<!-- #endregion -->

**(a)** Predict, and then run `crosses(28, 2)`. In which year is this person first under the line, and why not a year sooner?

**(b)** Complete `crosses(30, ____)` with the smallest whole loss that takes person A under the line in person B's year.

**(c)** Run `crosses(30, 0.5)`. Which is the first year under the line?

**(d)** Someone says: "In this model a person with a high start cannot get dementia." Judge the claim.

```python
# (a) Predict first. Then uncomment the line and run it.
# print(crosses(28, 2))

# (b) Complete the line, and uncomment it.
# print(crosses(30, ____))

# (c) Uncomment the line and run it.
# print(crosses(30, 0.5))
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("(a)", crosses(28, 2), " ability in year 2:", ability(2, 28, 2))
print("(b)", crosses(30, 4), " with a loss of 3:", crosses(30, 3))
print("(c)", crosses(30, 0.5))
print("(d)", crosses(30, 0.05))
~~~

~~~text
(a) 3  ability in year 2: 24
(b) 2  with a loss of 3: 3
(c) 13
(d) never
~~~

**(a)** Year 3. A year sooner the ability is exactly 24, the line, and that is not under it.

**(b)** 4 points a year, twice person B's loss. With 3 points a year, person A is exactly at the line in year 2, and under it only in year 3.

**(c)** Year 13. After 12 years the loss is 6 points, and the ability is exactly at the line.

**(d)** **Too strong.** What fits: "With the same loss, a high start can put it off." With any loss over 0, the ability goes under the line in the end,
from any start. The `never` of a loss of 0.05 is not a protection: `crosses` looks only 100 years ahead, and this loss needs more than that.
</details>
<!-- #endregion -->

## Step 3: Two visits, and a thousand of them

A cognitive **decline** is a fall of one person's scores, and it takes at least two visits to see one. But a score carries an error, and a difference
between two visits carries the error of both. This step asks how far two visits of a person who has **not** changed can differ.

- `sd` is the spread of the scores among healthy people, and `r` is the test's reliability: 1 would be a test with no error.
- `change_line` prints the error of one score, `sd` times $\sqrt{1 - r}$; the error of a difference, `sd` times $\sqrt{2(1 - r)}$; and the **90% line**,
  1.645 times the error of the difference. Of the differences that chance alone gives, 90% are closer to 0 than this line.
- `falls` invents 1000 people who do not change, sees each of them twice, and counts those whose second score is lower by `drop` or more. Its `rng_seed`
  only fixes the random numbers: it is not the seed of Step 1.

The run is the person of [the concept page](l23_concept_neurodegeneration_prion.qmd#c4-change), who fell by 2 points on a test with a spread of 2.5 and a
reliability of 0.8.

```python
def change_line(sd, r, z=1.645):
    """The 90% line: how far two visits of an unchanged person differ by chance."""
    one, both = sd * np.sqrt(1 - r), sd * np.sqrt(2 * (1 - r))
    print(f"error of one score {one:.2f}, of a difference {both:.2f},"
          f" line {z * both:.2f}")
    return z * both

def falls(sd, r, drop, n=1000, rng_seed=23):
    """Two visits of n unchanged people: how many fall by `drop` or more."""
    rng = np.random.default_rng(rng_seed)
    true = rng.normal(0, sd * np.sqrt(r), n)
    error = sd * np.sqrt(1 - r)
    first = true + rng.normal(0, error, n)
    second = true + rng.normal(0, error, n)
    return int((second - first <= -drop).sum())

limit = change_line(2.5, 0.8)
print("a fall of 2 points:", "beyond chance" if 2 > limit else "within chance")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
error of one score 1.12, of a difference 1.58, line 2.60
a fall of 2 points: within chance
~~~
</details>

The line is 2.60 points, so a fall of 2 is within what chance gives to a person who has not changed. That does not show a decline. It does not show
that there is none, either: a real fall of 2 points would look the same on this test.
<!-- #endregion -->

**(a)** Predict, and then run `change_line(2.5, 0.95)`. What does a more reliable test do to the line?

**(b)** Complete `change_line(2.5, ____)` with the reliability, to two decimals, that puts the line at about two points.

**(c)** Run `falls(2.5, 0.8, 3)`, and then the same with 5. Of a thousand people who have not changed, how many fall by three points or more, and how many
by five or more?

**(d)** Someone says: "Our clinic saw 30 of 1,000 patients fall by three points this year, so the disease is spreading." Judge the claim, and say what
you would ask for.

```python
# (a) Predict first. Then uncomment the line and run it.
# limit = change_line(2.5, 0.95)

# (b) Complete the line, and uncomment it.
# limit = change_line(2.5, ____)

# (c) Uncomment the line and run it.
# print(falls(2.5, 0.8, 3), falls(2.5, 0.8, 5))
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
limit = change_line(2.5, 0.95)
limit = change_line(2.5, 0.88)
print(falls(2.5, 0.8, 3), falls(2.5, 0.8, 5))
~~~

~~~text
error of one score 0.56, of a difference 0.79, line 1.30
error of one score 0.87, of a difference 1.22, line 2.01
31 1
~~~

**(a)** The line shrinks to 1.30, half of what it was. The error of a difference carries $\sqrt{1 - r}$, and $1 - r$ went from 0.2 to 0.05, a quarter of it.
On this test, a fall of 2 points would be beyond chance.

**(b)** 0.88, which puts the line at 2.01.

**(c)** 31 people fall by three points or more, and 1 by five or more. Nobody in this run has changed.

**(d)** **Not supported.** On a test like this one, about that many people who have not changed fall by three points, so the 30 falls need no disease at
all. And a fall of scores in people who are already patients does not count how many people have a disease. Ask for a comparison: people who have not
changed, seen twice on the same test, with the same time between the visits. Their falls are what chance and practice give.
</details>
<!-- #endregion -->

## Your Turn

Now a real table. The code of these exercises is yours: the solutions are there to compare with, after you try.

### Exercise 1: Eighty-eight people

The table comes from a dataset of EEG recordings, *A dataset of EEG recordings from Alzheimer's disease, frontotemporal dementia and healthy subjects*, by
Miltiadous and others: [OpenNeuro ds004504, version 1.0.9](https://openneuro.org/datasets/ds004504/versions/1.0.9), with the license
[CC0](https://creativecommons.org/publicdomain/zero/1.0/). We do not use the recordings, only the table of its participants: 88 people seen at one
hospital's department of neurology. They are people with Alzheimer's disease, people with frontotemporal dementia, and healthy people. For each one we
take the group, the age and the score of the Mini-Mental State Examination, a short test of memory and thinking that goes from 0 to 30; higher is better.

Run the next cell as it is. It makes `people`, a list with a group, a score and an age for each person, and `scores`, which gives the scores of one group.

```python
URL = ("https://raw.githubusercontent.com/OpenNeuroDatasets/ds004504/"
       "1.0.9/participants.tsv")
path = Path("/tmp/ds004504_participants.tsv")
if not path.exists():
    urllib.request.urlretrieve(URL, path)
rows = [line.split("\t") for line in path.read_text().splitlines()]
g, m, a = [rows[0].index(name) for name in ["Group", "MMSE", "Age"]]
people = [(row[g], int(row[m]), int(row[a])) for row in rows[1:]]
NAMES = {"A": "Alzheimer's disease", "F": "frontotemporal dementia",
         "C": "healthy"}

def scores(group):
    """The scores of one group, as an array."""
    return np.array([points for name, points, _ in people if name == group])

for group in NAMES:
    v = scores(group)
    print(f"{len(v):3d} {NAMES[group]:24s} {v.min()} to {v.max()}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
 36 Alzheimer's disease      4 to 23
 23 frontotemporal dementia  18 to 27
 29 healthy                  30 to 30
~~~
</details>

Each line has the number of people, the group, and its lowest and highest score. The two groups of patients overlap: both reach the band from 18 to 23.
<!-- #endregion -->

**(a)** Print each group's mean, its spread, `v.std(ddof=1)`, and how many of its people score in the band from 18 to 23. The README of the dataset
reports a spread of 8.22 for the frontotemporal group. Which number should a page print, yours or that one, and why?

**(b)** Look at the spread of the healthy group. What does it say of how those people were chosen?

**(c)** Print the mean age of each group. What does it make unlikely?

**(d)** Judge each claim:

1. "The score measures how much of the brain is lost."
2. "These three groups are the people who walk into a clinic."
3. "A person scoring 21 has Alzheimer's disease."

**Hint:** with `low` and `high` for the ends of the band, `((v >= low) & (v <= high)).sum()` counts the people in it. The ages are the third number of
each entry of `people`.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
low, high = 18, 23
for group in NAMES:
    v = scores(group)
    band = ((v >= low) & (v <= high)).sum()
    ages = np.array([age for name, _, age in people if name == group])
    print(f"{NAMES[group]:24s} mean {v.mean():.2f}, spread {v.std(ddof=1):.2f},"
          f" in the band {band}, age {ages.mean():.1f}")
~~~

~~~text
Alzheimer's disease      mean 17.75, spread 4.50, in the band 23, age 66.4
frontotemporal dementia  mean 22.17, spread 2.64, in the band 14, age 63.7
healthy                  mean 30.00, spread 0.00, in the band 0, age 67.9
~~~

**(a)** The means are 17.75, 22.17 and 30.00, and the spreads 4.50, 2.64 and 0.00. In the band there are 23 people with Alzheimer's disease, 14 with
frontotemporal dementia and no healthy person. A page should print 2.64, the number of the file, because anyone can compute it again from the table. The
8.22 of the README does not match the table that comes with it.

**(b)** All 29 have 30 points, the top of the test, as if they had been chosen for it. Healthy people in general would not show a spread of 0. So the gap
between them and the patients looks cleaner here than it would be with other healthy people.

**(c)** The mean ages are 66.4, 63.7 and 67.9 years, within five years of each other. So age hardly explains the gap between the scores: the healthy group is
even the oldest of the three, on average.

**(d)**

1. **Not supported.** The score says what the person can do on a test. Nothing in this table measures a brain, so it has no evidence of how much is lost.
2. **Not supported.** The patients come from one department of neurology and already had a diagnosis, and the healthy people all sit at the top of the
   test. People who walk into a clinic because something worries them are neither.
3. **Too strong.** What fits: "A person scoring 21 can have Alzheimer's disease." The score is in the band that both groups of patients reach, so it does
   not name the disease.
</details>
<!-- #endregion -->

### Exercise 2: A line through them

A line turns a score into a yes or a no. This exercise tests some lines on the same 88 people, and counts what each one catches and what it misses. It
uses `scores` and `NAMES` of Exercise 1.

**(a)** Take a line of 24 points, as in Step 2. For each group, print how many people are under it. How many patients are at the line or over it?

**(b)** Find the lowest whole line that has every patient of this table under it. How many healthy people does it catch?

**(c)** Count the healthy people under a line of 30, and under a line of 31. Why do the two counts differ?

**(d)** Judge each claim:

1. "A score under the line means dementia."
2. "A line can part these patients from these healthy people with no error."
3. "So this test would find dementia in a clinic."

**Hint:** `(v < line).sum()` counts the scores under a line.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for line in (24, 27, 28, 30, 31):
    under = [int((scores(group) < line).sum()) for group in NAMES]
    print("under", line, " Alzheimer's", under[0],
          " frontotemporal", under[1], " healthy", under[2])
~~~

~~~text
under 24  Alzheimer's 36  frontotemporal 14  healthy 0
under 27  Alzheimer's 36  frontotemporal 22  healthy 0
under 28  Alzheimer's 36  frontotemporal 23  healthy 0
under 30  Alzheimer's 36  frontotemporal 23  healthy 0
under 31  Alzheimer's 36  frontotemporal 23  healthy 29
~~~

**(a)** Under 24 there are 36 people with Alzheimer's disease, 14 with frontotemporal dementia and 0 healthy people. The other 9 patients, all with
frontotemporal dementia, are at the line or over it: this line misses them.

**(b)** 28. The highest score of a patient is 27, so a line of 27 still misses one person. The line of 28 catches 0 healthy people.

**(c)** 0 under a line of 30, and all 29 under a line of 31. "Under" is strict, and every healthy person has exactly 30.

**(d)**

1. **Too strong.** What fits: "In this table, everyone under the line was a patient." The line is this lesson's choice. And dementia is a syndrome, a
   picture that includes what the person can no longer do alone in daily life; a score is [not that](l23_concept_neurodegeneration_prion.qmd#c1-words).
2. **Fits the evidence.** The line of 28 does it. That says more about how these groups were chosen than about the test: there is no healthy person here
   with 29 points or fewer.
3. **Too strong.** What fits: "It found the patients of this table with a line of 28." Here the healthy people sit at the top of the test and the patients
   had been diagnosed before. A clinic can also see
   people between the two, and this table does not show what the line would do with them.
</details>
<!-- #endregion -->

## Summary

- In the copy model, one seed that doubles each year is silent for 29.9 years. A million times the seed took 19.9 years off; a slower copy rate, 0.26,
  made the silence about three times as long.
- In the reserve model, two people with the same loss go under the line in different years, because they start at different heights. A high start puts
  it off, and does not prevent it.
- Two visits carry two errors. On the invented test, a fall of 2 points was within chance, and 31 of 1000 unchanged people fell by three points or more.
- In the real table, both groups of patients reach the band from 18 to 23, so a score there does not name a disease. A line parted patients from healthy people
  with no error, in groups that were chosen far apart.
- Lesson 24 is next: some infectious and autoimmune diseases can look like a fast degeneration.
