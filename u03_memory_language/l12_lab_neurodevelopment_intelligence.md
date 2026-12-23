---
title: "Lab: Neurodevelopment and Intelligence: What One Number Hides"
unit: "III"
lesson: 12
type: lab
tags: [neurodevelopment, intelligence, norms, profile, heritability, twins, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Neurodevelopment and Intelligence: What One Number Hides

**Goal:** follow the score of one child for five birthdays, count how many healthy people have a large gap between their best and their worst
score, and change the schools of simulated twins without touching their genes. This lab goes with the concept page
[Neurodevelopment and Intelligence: What One Number Hides](l12_concept_neurodevelopment_intelligence.qmd), which has the sources of what is
said there about real people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Step 1 go with the class; Steps 2 and 3 and the two exercises of *Your Turn* are for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u03_memory_language/l12_lab_neurodevelopment_intelligence.ipynb)

## Setup

- **One download.** Exercise 1 of *Your Turn* downloads a table of 16 kB. Nothing else is downloaded, and Colab has NumPy.
- **The people in this lab are invented or simulated,** except in Exercise 1, whose table is of real children without their names.
- **Two words.** The **right answers** are what is counted in a test. The **score** is a number on a scale with mean 100 and standard
  deviation (SD) 15, and it compares the right answers with those of people of the same age.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and computes one score. In an invented test, the children of 8 years get 20 right on average, with an SD of
5: these two numbers are the **norms** of that age. A child of 8 gets 25 right.

```python
import urllib.request
from pathlib import Path

import numpy as np

print("25 right at 8 years: a score of", 100 + 15 * (25 - 20) / 5)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
25 right at 8 years: a score of 115.0
~~~
</details>

The child is 5 right answers over the mean of the age. That is one SD, and one SD is 15 points on the scale of the score.
<!-- #endregion -->

## Step 1: The same child, five birthdays

In the same invented test, the mean child of an age gets 4 times the age, minus 12, right: 12 at 6 years, 20 at 8 and 28 at 10. The SD is 5 at
every age from 6 to 10. The cell has three functions:

- `norms(age)` gives the mean and the SD of an age.
- `score(right, age)` turns a number of right answers into a score, by the norms of that age.
- `follow(right, per_year)` starts with a child of 6 who gets `right` answers right, adds `per_year` more every year, and prints the score at
  each birthday.

The last line follows Ana, an invented child. At 6 she gets 12 right, as the mean child does, and she gains 2 right answers a year. Before you
run it, predict: does her score rise, stay or fall?

```python
def norms(age):
    """Mean and SD of the right answers at this age, from 6 to 10 (invented)."""
    return 4 * age - 12, 5

def score(right, age):
    """The score of a number of right answers, by the norms of this age."""
    mean, sd = norms(age)
    return 100 + 15 * (right - mean) / sd

def follow(right, per_year):
    """A child from 6 to 10 who gets per_year more right answers every year."""
    for age in range(6, 11):
        print(f"age {age:2}: {right:2} right, score {score(right, age):.0f}")
        right += per_year

follow(12, per_year=2)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
age  6: 12 right, score 100
age  7: 14 right, score 94
age  8: 16 right, score 88
age  9: 18 right, score 82
age 10: 20 right, score 76
~~~
</details>

The two columns go in opposite directions. Ana answers more questions right at every birthday, and her score falls by 6 points each time. The
score does not say how much she knows. It says where she stands among children of her age, and the mean of the age rises faster than she does.
[Section 1 of the concept page](l12_concept_neurodevelopment_intelligence.qmd#c1-norms) follows her at three of these ages.
<!-- #endregion -->

**Now you.** Another invented child gets 6 right at 6 years. Predict first, then complete the lines and run them.

**(a)** This child gains 4 right answers a year. What happens to the score, and why?

**(b)** Which is the least whole number of answers a year with which this child has a score of 100 or more at 10?

**(c)** Go back to Ana at 10, with 20 right. At which age is 20 right a score of 100? What is this age called?

**(d)** Judge: "In the worked run the score falls every year, so the child is forgetting."

```python
# Complete each blank, then uncomment the line.
# follow(6, per_year=____)       # (a)
# follow(6, per_year=____)       # (b): try more than one number
# print(score(20, ____))         # (c)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("(a)")
follow(6, per_year=4)
print("(b)")
follow(6, per_year=5)
print()
follow(6, per_year=6)
print("(c)")
print(score(20, 8))
~~~

~~~text
(a)
age  6:  6 right, score 82
age  7: 10 right, score 82
age  8: 14 right, score 82
age  9: 18 right, score 82
age 10: 22 right, score 82
(b)
age  6:  6 right, score 82
age  7: 11 right, score 85
age  8: 16 right, score 88
age  9: 21 right, score 91
age 10: 26 right, score 94

age  6:  6 right, score 82
age  7: 12 right, score 88
age  8: 18 right, score 94
age  9: 24 right, score 100
age 10: 30 right, score 106
(c)
100.0
~~~

**(a)** It stays at 82. This child gains what the mean child gains, 4 right answers a year, so the distance to the mean stays the same.

**(b)** 6 a year, which gives a score of 106 at 10. With 5 a year the child comes closer to the mean, but has 94 at 10.

**(c)** 8 years. It is called the **test age**: the age whose mean child gets that many right. Ana, at 10, has a test age of 8 in this test.

**(d)** Not supported. The right answers rise every year, by 2. The score falls because the mean of the age rises by 4.
</details>
<!-- #endregion -->

## Step 2: How common is a gap?

A **profile** is a person's scores in several abilities, and here its **gap** is the best score minus the worst. When somebody shows you a
large gap, you need to know how often healthy people have one. This cell simulates 100,000 healthy people and counts.

`gaps` makes each score from two parts: `common`, one number for each person that goes into all of the person's tests, and `own`, one number for
each test. The size of `common` is set so that any two tests correlate at `r`. Then `max(axis=1)` and `min(axis=1)` take the best and the
worst score of each row, that is, of each person. `line` is the gap that you ask about.

The last line runs it with 4 tests that correlate at 0.5. Predict: what percentage of these people have a gap of 15 points or more?

```python
def gaps(tests=4, r=0.5, line=15, n=100000):
    """Best minus worst score of n healthy people; the tests correlate at r."""
    rng = np.random.default_rng(12)
    common = rng.normal(size=(n, 1))
    own = rng.normal(size=(n, tests))
    scores = 100 + 15 * (np.sqrt(r) * common + np.sqrt(1 - r) * own)
    gap = scores.max(axis=1) - scores.min(axis=1)
    print(f"{tests} tests, r {r}: mean gap {gap.mean():.1f} points,",
          f"{line} or more in {100 * np.mean(gap >= line):.0f}% of people")

gaps()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
4 tests, r 0.5: mean gap 21.8 points, 15 or more in 75% of people
~~~
</details>

Three of every four simulated people have a gap of one SD or more, and nobody here has a disorder. In this run it is the flatter profiles that
are less common.
<!-- #endregion -->

**Now you.** Predict each result first: will the gaps be larger or smaller than in the worked run?

**(a)** Tests that go together more: `r=0.8`.

**(b)** More tests: `tests=10`, with `r` as in the worked run.

**(c)** With those 10 tests, how many people have a gap of 30 points or more?

**(d)** What makes a gap grow?

**(e)** Judge: "Her best and her worst score differ by 15 points, which shows a learning disorder."

```python
# Complete each blank, then uncomment the line.
# gaps(r=____)                   # (a)
# gaps(tests=____)               # (b)
# gaps(tests=10, line=____)      # (c)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
gaps(r=0.8)
gaps(tests=10)
gaps(tests=10, line=30)
~~~

~~~text
4 tests, r 0.8: mean gap 13.8 points, 15 or more in 39% of people
10 tests, r 0.5: mean gap 32.7 points, 15 or more in 99% of people
10 tests, r 0.5: mean gap 32.7 points, 30 or more in 60% of people
~~~

**(a)** Smaller: the mean gap is 13.8 points, and 39% of people have 15 or more.

**(b)** Larger: the mean gap is 32.7 points, and 99% have 15 or more.

**(c)** 60% of them. With 10 tests, a gap of two SDs or more is what most of these healthy people have.

**(d)** More tests, and tests that go together less. With more tests there are more chances of one very high or very low score.

**(e)** Not supported. Here nobody has a disorder, and in the worked run most people have such a gap. A gap has to be compared with the gaps of
healthy people in the same tests. [Section 2 of the concept page](l12_concept_neurodevelopment_intelligence.qmd#c2-total) does so with two
people who have the same total.
</details>
<!-- #endregion -->

## Step 3: Change the schools, not the genes

**Heritability** is the share of the differences between people, in one population, that goes with genetic differences. Twins give a way to
estimate it. **Identical** twins have practically the same DNA. **Fraternal** twins share, on average, half of the DNA that differs between
people. In this cell both kinds of twins grow up together. If the identical twins are more alike, the extra likeness points to genes, and the
usual estimate is twice the difference between the two correlations.

The trait is invented, so you know the true answer. The differences between people come from three sources, each with its variance: `genes` 135,
`shared` 45 (the homes and schools that both twins have) and `own` 45 (what only one of the two lives through, and errors of measurement). The
total is 225, which is an SD of 15, and the genes' share is 135 of 225, or 0.60.

The function `part`, inside `twins`, makes one source for all the pairs. Its `alike` says how much of that source the two twins have in common:
1 is all, 0.5 is half, 0 is nothing. `shift` adds the same number of points to everybody. Predict: which twins will be more alike, and will the
estimate come close to 0.60?

```python
def twins(genes=135, shared=45, own=45, shift=0, pairs=100000):
    """Scores of twins raised together; genes, shared and own are variances."""
    rng = np.random.default_rng(12)

    def part(variance, alike):
        """One source of differences; a pair has the share alike in common."""
        common = np.sqrt(alike) * rng.normal(size=(pairs, 1))
        each = np.sqrt(1 - alike) * rng.normal(size=(pairs, 2))
        return np.sqrt(variance) * (common + each)

    r = []
    for alike in [1, 0.5]:               # identical pairs, then fraternal pairs
        scores = 100 + shift + part(genes, alike) + part(shared, 1) + part(own, 0)
        r.append(np.corrcoef(scores.T)[0, 1])
    print(f"mean {scores.mean():.0f}, SD {scores.std():.1f};",
          f"identical {r[0]:.2f}, fraternal {r[1]:.2f};",
          f"heritability {2 * (r[0] - r[1]):.2f}")

twins()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
mean 100, SD 15.0; identical 0.80, fraternal 0.50; heritability 0.60
~~~
</details>

The two correlations differ by 0.30, and twice that is 0.60: the estimate finds the share that was put in. It needs only the scores of the two
kinds of pairs. It looks at no gene, and it names none.
<!-- #endregion -->

**Now you.** Two reforms change the homes and schools of this population. Predict the mean and the heritability after each one, then run.

**(a)** All homes and schools become alike, so they make no differences between people: `shared=0`.

**(b)** Homes and schools stay as different as they were, and they all become better: `shift=10`.

**(c)** In which reform did the heritability change, and in which the mean? Did any gene change?

**(d)** Judge: (1) "The trait is 60% heritable, so better schools could raise it by 40% at most." (2) "In (a) the genes became stronger."

```python
# Complete each blank, then uncomment the line.
# twins(shared=____)             # (a)
# twins(shift=____)              # (b)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
twins(shared=0)
twins(shift=10)
~~~

~~~text
mean 100, SD 13.4; identical 0.75, fraternal 0.37; heritability 0.75
mean 110, SD 15.0; identical 0.80, fraternal 0.50; heritability 0.60
~~~

**(a)** The correlations are 0.75 and 0.37, and the heritability rises to 0.75. The mean stays at 100. One source of differences is gone, so
the total variance is 180, and the same 135 of the genes is a larger share of it.

**(b)** The mean is 110, and the heritability is 0.60, as before. Everybody got the same 10 points, so no difference between two people changed.

**(c)** The heritability changed in (a), the mean in (b). No gene changed in either.

**(d)** (1) Not supported. In (b) everybody rose, and the heritability did not change: a share of the differences is not a limit on how much
a trait can rise. (2) Not supported. The genes give the same variance as before; the total is smaller.
[Section 4 of the concept page](l12_concept_neurodevelopment_intelligence.qmd#c4-not) says what else a heritability leaves open.
</details>
<!-- #endregion -->

## Your Turn

Two exercises for after the class. The first cell of each one is given.

### Exercise 1: Real children, right answers and scores

The data are real. [MRI data of 3-12 year old children and adults during viewing of a short animated
film](https://openneuro.org/datasets/ds000228/versions/1.1.1), version 1.1.1, is shared by Richardson and others on OpenNeuro, in the public
domain (license PDDL), and described in [their article](https://doi.org/10.1038/s41467-018-03399-2). The children and adults of the study
watched a short film in a scanner. You need three columns of its table:

- `Age`: the age in years, with decimals.
- `KBIT_raw`: the right answers in one test of puzzles, the Matrices of the KBIT-2.
- `KBIT_standard`: the score in that test, on the scale of mean 100 and SD 15.

The cell downloads the table and keeps the children who have a score in that test, who are from 5 to 12 years old. Then it prints the age and
the score of those with exactly 30 right answers.

```python
URL = ("https://raw.githubusercontent.com/OpenNeuroDatasets/ds000228/"
       "1.1.1/participants.tsv")
path = Path("/tmp/ds000228_participants.tsv")
if not path.exists():
    urllib.request.urlretrieve(URL, path)
rows = [line.split("\t") for line in path.read_text().splitlines()]
a, b, c = [rows[0].index(name) for name in ["Age", "KBIT_raw", "KBIT_standard"]]
kids = [(float(row[a]), int(row[b]), int(row[c])) for row in rows[1:]
        if row[c] != "n/a"]
print(len(kids), "children with an age, a number of right answers and a score")
for age, right, points in sorted(kids):
    if right == 30:
        print(f"age {age:4.1f}: {right} right, score {points}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
91 children with an age, a number of right answers and a score
age  5.8: 30 right, score 141
age  7.1: 30 right, score 120
age  7.2: 30 right, score 120
age  7.3: 30 right, score 120
age  7.7: 30 right, score 117
age  7.9: 30 right, score 116
age  8.7: 30 right, score 114
age 10.4: 30 right, score 100
~~~
</details>

Eight children gave the same number of right answers. Their scores go from 141, for the youngest, to 100, for the oldest.
<!-- #endregion -->

**(a)** Print the same lines for the children with 17 right. How far apart are the scores of the youngest and the oldest, and why?

**(b)** `np.corrcoef(np.array(kids).T)` gives a table of correlations whose rows and columns are age, right answers and score. Find the
correlation of age with the right answers, and of age with the score. Why is the second so much smaller?

**(c)** Compute the mean score, and count the children with 130 or more. By the norms, about 2 of 91 children would have 130 or more.

**(d)** Judge: (1) "Older children are more intelligent: the right answers rise with age." (2) "Children today are far above the norms: this
sample shows it."

**Hint:** in (c), `[points for age, right, points in kids]` is the list of the scores.

```python
# TODO: (a) the children with 17 right

# TODO: (b) the table of correlations: complete the blanks
# r = np.corrcoef(np.array(kids).T)
# print(f"age with right answers {r[____, ____]:.2f}")
# print(f"age with score {r[____, ____]:.2f}")

# TODO: (c) the mean score, and how many have 130 or more
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("(a)")
for age, right, points in sorted(kids):
    if right == 17:
        print(f"age {age:4.1f}: {right} right, score {points}")
print("(b)")
r = np.corrcoef(np.array(kids).T)
print(f"age with right answers {r[0, 1]:.2f}")
print(f"age with score {r[0, 2]:.2f}")
print("(c)")
all_points = [points for age, right, points in kids]
print(f"mean score {np.mean(all_points):.0f}")
print(sum(points >= 130 for points in all_points), "children with 130 or more")
~~~

~~~text
(a)
age  5.2: 17 right, score 107
age  6.0: 17 right, score 99
age  7.1: 17 right, score 87
age  7.1: 17 right, score 87
(b)
age with right answers 0.77
age with score 0.19
(c)
mean score 116
17 children with 130 or more
~~~

**(a)** They are 20 points apart: 107 at 5.2 years and 87 at 7.1. By the norms of this test, 17 right is over the mean of 5 years and
under the mean of 7.

**(b)** The correlations are 0.77 and 0.19. Older children answer more questions right, but the score has the age taken out: each child is
compared with children of the same age.

**(c)** The mean score is 116, and 17 children have 130 or more, where the norms predict about 2.

**(d)** (1) Too strong. A version that fits: "Older children answer more questions right; the score, which compares with the same age,
hardly rises." (2) Too strong. A version that fits: "The children of this sample scored above the norms." The families who agree to [a study
with a scanner](https://doi.org/10.1038/s41467-018-03399-2) are not a random sample of all families. And old norms give too many points, on
average, as [section 1 of the concept page](l12_concept_neurodevelopment_intelligence.qmd#c1-error) says.
</details>
<!-- #endregion -->

### Exercise 2: Two worlds where the abilities go together

People who score high in one ability tend to score high in others. Why? This cell simulates two answers, with invented people who have four
abilities.

- **World A,** `worlds(0.5, 0)`: half of the differences in each ability come from one source, `common`, that all four abilities share.
- **World B,** `worlds(0, 0.16)`: there is no shared source. As a person grows, each ability is helped by the other three: it gets `aid`, 0.16,
  times their sum.

`boost` trains the first ability only: it adds that many points to it, for everybody. One point is one SD of an ability in world A. The cell
prints the correlations of the first ability with the other three, and the means of the four. The last line runs world A, with no training.

```python
def worlds(common, aid, boost=0, n=100000):
    """Four abilities after growing up: how they correlate, and their means."""
    rng = np.random.default_rng(12)
    source = np.sqrt(common) * rng.normal(size=(n, 1))       # shared by all four
    own = source + np.sqrt(1 - common) * rng.normal(size=(n, 4))
    own[:, 0] += boost                                       # train the first one
    ability = own
    for year in range(30):                                   # they help each other
        others = ability.sum(axis=1, keepdims=True) - ability
        ability = own + aid * others
    r = np.corrcoef(ability.T)
    print("correlations of the first with the others", np.round(r[0, 1:], 2))
    print("means", np.round(ability.mean(axis=0), 1) + 0)

worlds(0.5, 0)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
correlations of the first with the others [0.5 0.5 0.5]
means [0. 0. 0. 0.]
~~~
</details>

In world A the abilities correlate at 0.5, the share of the differences that comes from the common source.
<!-- #endregion -->

**(a)** Run world B, and compare its correlations with those of world A.

**(b)** Train the first ability: add `boost=1` in both worlds. Predict first: what happens to the means of the other three?

**(c)** Which result could tell the two worlds apart, and which could not?

**(d)** Judge: (1) "The tests correlate, so one general intelligence is behind them." (2) "In world B a total is useless."

```python
# TODO: (a) world B

# TODO: (b) both worlds with boost=1
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("(a) world B")
worlds(0, 0.16)
print("(b) world A, then world B")
worlds(0.5, 0, boost=1)
worlds(0, 0.16, boost=1)
~~~

~~~text
(a) world B
correlations of the first with the others [0.5 0.5 0.5]
means [0. 0. 0. 0.]
(b) world A, then world B
correlations of the first with the others [0.5 0.5 0.5]
means [1. 0. 0. 0.]
correlations of the first with the others [0.5 0.5 0.5]
means [1.1 0.3 0.3 0.3]
~~~

**(a)** They are the same to two decimals: 0.5 in both worlds.

**(b)** In world A the means are 1, 0, 0 and 0: only the trained ability rises. In world B they are 1.1, 0.3, 0.3 and 0.3: the others rise too,
because the first one helps them. They help it back, so it gains a little more than the training gave.

**(c)** The training could tell them apart. The correlations could not.

**(d)** (1) Too strong. A version that fits: "A shared source would explain the correlations, and so would abilities that help each
other." (2) Too strong. A version that fits: "It hides which ability is behind it." A total still tells who scores higher on the whole.

These are two models, not results about real people. [Section 2 of the concept
page](l12_concept_neurodevelopment_intelligence.qmd#c2-together) tells the two ideas in words.
</details>
<!-- #endregion -->

## Summary

- A score compares a person with people of the same age. In Step 1 Ana's right answers rose every year while her score fell.
- A gap in a profile has to be compared with the gaps of healthy people in the same tests. More tests, and tests that go together less, make
  larger gaps.
- A heritability is a share of the differences in one population. In the model it changed when the homes and schools became alike, with no change
  in any gene, and it stayed the same when everybody rose by 10 points.
- In the real sample, the right answers rose with age and the score hardly did. The sample scored above the norms, which does not show that
  children in general do.
- A correlation between abilities can come from a shared source or from abilities that help each other.
- To practice by hand, go to the [exercise page](l12_exercises_neurodevelopment_intelligence.qmd). Lesson 14 opens the next unit, on emotion
  and behavior.
