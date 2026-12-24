---
title: "Lab: Obsessions, Compulsions, and Habits: What Keeps an Act Going"
unit: "IV"
lesson: 18
type: lab
tags: [obsession, compulsion, habit, relief, exposure and response prevention, ocd, screening, base rate, correlation, pandas]
difficulty: introductory
duration: "60 mins"
---

# Lab: Obsessions, Compulsions, and Habits: What Keeps an Act Going

**Goal:** build a man who goes back every night to look at his stove, and find what makes him stop; take away the reason of a practiced act and see
whether it goes on; compute what a score over the line says of a person; and then read the scores of real people. This lab goes with the concept page
[Obsessions, Compulsions, and Habits: What Keeps an Act Going](l18_concept_obsessions_compulsions_habits.qmd), which has the sources of what is said
there about people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup, and the worked run and question (a) of Steps 1 to 3, go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u04_emotion_behavior/l18_lab_obsessions_compulsions_habits.ipynb)

## Setup

- **One cell downloads.** The given cell of Exercise 1, in *Your Turn*, downloads three tables, 0.9 MB in all. Colab has every package.
- **What is real here.** Steps 1 to 3 are invented: they show what a model does, and a day of the model is no real day. Exercises 1 and 2 use the
  answers of real people.
- **What this lab is not.** No model here tests or treats a person. If a thought or an act of your own worries you, talk to a health professional.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and uses the rule of Lesson 14 once. There, an act gained value by a reward. Here it gains value by a relief: the act
takes away a distress of 8, and costs 3 in time and effort, so its gain is $8 - 3 = 5$. The value starts at 0 and the rate is one half:

$$\text{new value} = \text{value} + 0.5 \cdot (\text{relief} - \text{cost} - \text{value})$$

```python
import urllib.request
from pathlib import Path

import pandas as pd

value, relief, cost = 0, 8, 3
value = value + 0.5 * (relief - cost - value)
print(f"value of the act after one relief: {value:.2f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
value of the act after one relief: 2.50
~~~
</details>

The value went half of the way from 0 to the gain, 5. The act gained nothing outside: no prize came. It gained value because something unpleasant went
away.
<!-- #endregion -->

## Step 1: The stove, sixty nights

The invented man of [section 2 of the concept page](l18_concept_obsessions_compulsions_habits.qmd#c2-keeps): each night he thinks "the stove is on".
His fear is 8, on a scale from 0 to 10. Going back to look takes it all away for that night, and costs 3. Looking is an act already learned: its value
starts at 5, and he looks while the value is over 0.

The stove is never on, so each night could teach him that nothing bad happens. What he learns depends on the **credit** $k$, from 0 to 1: the share of
"nothing happened" that he puts down to the look. After each night,

$$\text{he looked:} \quad \text{new fear} = \text{fear} - 0.5 \cdot (1 - k) \cdot \text{fear}$$

$$\text{he did not:} \quad \text{new fear} = \text{fear} - 0.5 \cdot \text{fear}$$

The function `days` runs 60 nights. `credit` is $k$, and `hold` is how many nights, at the start, he holds the look back. It prints on how many of the
other nights, the free ones, he looks, and the fear at the end. The cell runs him twice: with all the credit to the look, and with none.

```python
def days(credit=1, hold=0, last=60):
    """One worry a night. credit: how much of "nothing happened" goes to the act."""
    fear, value, looks = 8, 5, 0  # an act already learned
    for day in range(1, last + 1):
        if day > hold and value > 0:                  # he looks
            looks += 1
            value = value + 0.5 * (fear - 3 - value)  # relief minus cost
            fear = fear - 0.5 * (1 - credit) * fear
        else:                                         # he does not look
            fear = fear - 0.5 * fear
    print(f"credit {credit}, held back {hold}: looks on {looks} of {last - hold}",
          f"free nights; fear at the end {fear:.1f}")

days()
days(credit=0)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
credit 1, held back 0: looks on 60 of 60 free nights; fear at the end 8.0
credit 0, held back 0: looks on 4 of 60 free nights; fear at the end 0.0
~~~
</details>

**With all the credit,** sixty nights without a fire taught him nothing: "nothing happened because I looked". The fear is still 8, so each look still
takes away 8 for a cost of 3, and its value stays at 5.

**With none,** the fear halves every night, as if he had not looked. From the third look on, the look costs more than it takes away, and after the
fourth its value is under 0. The 0.0 is rounded: in this model the fear halves again and again, but never gets to 0.

In the model, what keeps the fear is not the look by itself, but the credit that the look gets.
<!-- #endregion -->

**(a)** Predict, then run `days(hold=1)`: he holds back on the first night only. That night halves the fear. Why does he go on?

**(b)** Complete `days(hold=____)` with the least number of nights after which he stops for good. How often does he still look?

**(c)** Run `days(credit=0.9)`. What does the tenth part of the credit, the one that the look does not get, do?

**(d)** He spends the first 30 nights in a hotel with no stove, and the thought does not come. Is that `days(hold=30)`? Name also two things about real
people that the model leaves out.

```python
# (a) Predict first. Then uncomment the line and run it.
# days(hold=1)

# (b) Complete the line, then uncomment it.
# days(hold=____)

# (c) Nine tenths of the credit.
# days(credit=0.9)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
days(hold=1)
days(hold=2)
days(credit=0.9)
~~~

~~~text
credit 1, held back 1: looks on 59 of 59 free nights; fear at the end 4.0
credit 1, held back 2: looks on 3 of 58 free nights; fear at the end 0.0
credit 0.9, held back 0: looks on 22 of 60 free nights; fear at the end 0.0
~~~

**(a)** He looks on 59 of 59 nights. The fear went down to 4.0, but a relief of 4 still pays a cost of 3. The value falls from 5 toward the new gain,
1, and does not get to 0. And from the second night on the look gets all the credit again, so the fear stays at 4.0.

**(b)** With `hold=2`. After two nights the fear is 2, which is under the cost: a look now gains $2 - 3 = -1$. He still looks 3 times, while the old
value fades: 2.00, 0.50, $-0.25$. Then he stops, and the fear goes on halving.

**(c)** He stops after 22 nights. Each look now leaves a little to learn, and the fear falls by 5% at each one. That adds up: after 20 looks the fear
is under the cost, and two looks later the value is under 0.

**(d)** No. `days(hold=30)` is thirty nights at home in which the thought comes and he does not go to look. In the hotel the worry does not come, so
nothing is learned about it, and the fear waits for him at home. Two things that the model leaves out, for example: real fear does not halve in a
night, and it can come back; looking again and again can itself bring [doubt](l18_concept_obsessions_compulsions_habits.qmd#c2-doubt); other people
may help, or may look for him.
</details>

So no number of nights here is advice. Holding back an act on purpose, as a treatment, is part of
[exposure and response prevention](l18_concept_obsessions_compulsions_habits.qmd#c2-evidence), and it is done with a trained professional.
<!-- #endregion -->

## Step 2: The reason is gone

An act can also go on without fear, because it has been practiced. As in
[section 3 of the concept page](l18_concept_obsessions_compulsions_habits.qmd#c3-habit), an invented person has practiced an act that brings
something wanted. Then the outcome loses its worth. Does the act go on? In the model it does when its **pull** is over 0.5:

$$\text{pull} = (1 - h) \cdot G + h \cdot H$$

- $G$, the goal: 1 if the outcome is wanted now, 0 if it is not.
- $H$, the strength of the habit. It starts at 0 and grows at each repetition by a tenth of what is missing to 1, so each repetition
  leaves 0.9 of what was missing: after $n$ repetitions, $H = 1 - 0.9^n$. On the concept page the count is in weeks, and each week adds half of what is missing.
- $h$, the habit's share: how much the habit counts in this person, from 0 to 1. In the code it is `share`.

The function `pull` prints the pull twice, with the outcome wanted and not wanted. The cell compares 5 and 30 repetitions, with a share of 0.6.

```python
def pull(repeats, share=0.6):
    """The pull of a practiced act, with its outcome wanted and not wanted."""
    strength = 1 - 0.9**repeats
    for goal, word in [(1, "wanted"), (0, "not wanted")]:
        total = (1 - share) * goal + share * strength
        result = "goes on" if total > 0.5 else "stops"
        print(f"{repeats} repeats, share {share}, {word}: {total:.2f}, {result}")

pull(5)
pull(30)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
5 repeats, share 0.6, wanted: 0.65, goes on
5 repeats, share 0.6, not wanted: 0.25, stops
30 repeats, share 0.6, wanted: 0.97, goes on
30 repeats, share 0.6, not wanted: 0.57, goes on
~~~
</details>

While the outcome is wanted, the act goes on after 5 repetitions and after 30: watching it does not say whether it runs by goal or by habit. The
difference shows when the outcome loses its worth. After 5 repetitions the act stops with its reason. After 30 it goes on without one: there the model
has a habit.
<!-- #endregion -->

**(a)** Predict, then run `pull(30, 0.4)`. Why is there no habit, with the same practice?

**(b)** Complete `pull(____, 0.8)` with the least number of repetitions after which the act goes on though its outcome is not wanted. Try also 1 to 4
repetitions: what is odd there?

**(c)** Two people go on with an act. Neither expects any harm without it, and it brings neither of them relief. One has practiced it for long; the
other has a large habit's share. Can this test tell them apart? What would you vary?

**(d)** A third person goes on after 5 repetitions, with a share of 0.4. What else can explain it, and what would you ask?

```python
# (a) Predict first. Then uncomment the line and run it.
# pull(30, 0.4)

# (b) Complete the line, then uncomment it.
# pull(____, 0.8)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
pull(30, 0.4)
pull(9, 0.8)
pull(10, 0.8)
~~~

~~~text
30 repeats, share 0.4, wanted: 0.98, goes on
30 repeats, share 0.4, not wanted: 0.38, stops
9 repeats, share 0.8, wanted: 0.69, goes on
9 repeats, share 0.8, not wanted: 0.49, stops
10 repeats, share 0.8, wanted: 0.72, goes on
10 repeats, share 0.8, not wanted: 0.52, goes on
~~~

**(a)** The strength is the same as with a share of 0.6. But when the outcome is not wanted, the pull is $h \cdot H$, here 0.38. $H$ is never over 1,
so this pull is never over the share: with a share under one half, no amount of practice brings it over the line.

**(b)** With 10. With 1 to 4 repetitions even the wanted act stops: its pull is 0.28 to 0.48. That is a limit of the model. With a share of 0.8 the
goal has so little pull that a new act, however wanted, is not done.

**(c)** No. Both give a pull over the line, and the test shows only that. Vary the practice. Take a new act for both, and test each of
them after few repetitions and after many. In the model, with shares over one half, a larger share needs fewer repetitions, or as many.

**(d)** In the model this act stops when its outcome is not wanted. So perhaps the outcome is still wanted: the person does not believe that the reason
is gone, or the act brings relief. Then the test cannot show a habit. Ask what the person expects without the act, and what the person feels after it.
</details>

An act that goes on is not yet a habit. First one has to know that its reason is gone for the person who does it, not only for the one who watches.
<!-- #endregion -->

## Step 3: A line, and who reaches it

A questionnaire gives a score, and it has a **line**: a person whose score is at the line or over it "reaches" it. The line of the invented
questionnaire of [section 5 of the concept page](l18_concept_obsessions_compulsions_habits.qmd#c5-score) is reached by 80% of the people with a
condition, and by 10% of the people without it. The function `screen` gives it to 1,000 people:

- `base` is the share of them that has the condition;
- `hits` is the share of those with it who reach the line, and `false` the share of those without it who do: the hits and false alarms of Lesson 4.

The cell runs it where 1 in 100 has the condition, as on the concept page.

```python
def screen(base, hits=0.8, false=0.1, people=1000):
    """Who reaches the line, with and without the condition."""
    ill = base * people
    right, wrong = hits * ill, false * (people - ill)
    print(f"with it {ill:.0f}, at the line {right:.0f};",
          f"without it {people - ill:.0f}, at the line {wrong:.0f}")
    print(f"of those at the line, {100 * right / (right + wrong):.0f}% have it")

screen(0.01)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
with it 10, at the line 8; without it 990, at the line 99
of those at the line, 7% have it
~~~
</details>

Of the people with the condition, 80% reach the line, and yet only 7% of those at the line have it. These are shares of two different groups. The
people without it are so many here that a tenth of them, 99, is far more than the 8.
<!-- #endregion -->

**(a)** Predict, then run `screen(0.3)`: a clinic where 30 in 100 of those who come have the condition. The questionnaire is the same. What changed?

**(b)** Complete `screen(____)`, in whole hundredths, with the least base at which more than half of those at the line have the condition.

**(c)** Now a real questionnaire, the OCI-R, as in [its first study](l18_concept_obsessions_compulsions_habits.qmd#c5-score): 65.6% of the people with
OCD reached its line, and 63.9% of the people without anxiety disorders were under it, so $1 - 0.639 = 0.361$ of these reached it. Take 1,000 adults
like those of [the survey](l18_concept_obsessions_compulsions_habits.qmd#c1-ordinary), where 1.2% had had OCD in the last 12 months, and run
`screen(0.012, 0.656, 0.361)`. What share of those at the line have it?

```python
# (a) Predict first. Then uncomment the line and run it.
# screen(0.3)

# (b) Complete the line, then uncomment it.
# screen(____)

# (c) The OCI-R, among adults like the survey's.
# screen(0.012, 0.656, 0.361)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
screen(0.3)
screen(0.11)
screen(0.12)
screen(0.012, 0.656, 0.361)
~~~

~~~text
with it 300, at the line 240; without it 700, at the line 70
of those at the line, 77% have it
with it 110, at the line 88; without it 890, at the line 89
of those at the line, 50% have it
with it 120, at the line 96; without it 880, at the line 88
of those at the line, 52% have it
with it 12, at the line 8; without it 988, at the line 357
of those at the line, 2% have it
~~~

**(a)** 77%. Only the people asked changed: more of them have the condition, and fewer are there to give false alarms.

**(b)** With 0.12. With 0.11 the 50% is rounded: 88 against 89 is just under half. By Lesson 4's rule, reaching the line multiplies the odds by
$\frac{0.8}{0.1} = 8$. To pass even odds, the odds before must be over 1 to 8, and 11 to 89 is still under that.

**(c)** 2%. That is about double the base of 1.2%, so the score does say something. But OCD is still improbable: 8 people with it are at the line, and
357 without it.
</details>

So "over the line" does not say by itself how probable the condition is. That depends on the questionnaire, and also on who was asked.
<!-- #endregion -->

## Your Turn

These two exercises are for you alone, with real answers. Try each one before you open its solution.

### Exercise 1: One in four? 1,413 people

[A study by Gillan and others (2016)](https://doi.org/10.7554/eLife.11305) asked adults of the United States, online and for pay, to fill in several
questionnaires. They were not recruited as patients, and some of them may have a diagnosis: the tables do not say. The article is under the license
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its tables are [on OSF](https://osf.io/usdgt/), whose record states no license; here you
compute only counts and correlations from them.

One questionnaire is the OCI-R of Step 3. Each person answered 18 questions on how much something had bothered them, from 0 (not at all) to 4
(extremely). The total is `oci_total`, and the line is 21.

The next cell is given. It downloads three tables: `scores`, the totals of 1,413 people; `answers`, the same people question by question; and `first`,
the totals of the study's first group, 548 other people. It also defines:

- `reach(table)`: how many people reach the line;
- `together(table, column)`: the rank correlation of a column with the total of the OCI-R: $+1$ if the two put the people in the same order, $-1$ if
  in opposite orders, and near 0 if neither;
- `kinds` and `some(group)`, for Exercise 2.

```python
URL = "https://osf.io/download/{}/?version=1"
files = {"scores": "q9jwk", "answers": "vpyuc", "first": "fe9x3"}    # 0.9 MB
tables = []
for name, code in files.items():
    path = Path(f"/tmp/l18_{name}.csv")
    if not path.exists():
        urllib.request.urlretrieve(URL.format(code), path)
    tables.append(pd.read_csv(path))
scores, answers, first = tables

def reach(table, line=21):
    """How many people reach the line of the OCI-R."""
    many = (table.oci_total >= line).sum()
    print(f"{many} of {len(table)} reach {line}: {100 * many / len(table):.1f}%")

def together(table, column):
    """Rank correlation of a column with the total of the OCI-R."""
    print(f"{column}: {table.oci_total.rank().corr(table[column].rank()):+.2f}")

names = ["hoarding", "checking", "order", "numbers", "washing", "thoughts"]
kinds = pd.DataFrame()
for k, name in enumerate(names, 1):    # questions k, k + 6, k + 12: one kind
    kinds[name] = answers[[f"OCI_{k}", f"OCI_{k + 6}", f"OCI_{k + 12}"]].sum(axis=1)

def some(group):
    """Share of people who report at least a little of each kind."""
    for name, part in (group > 0).mean().items():
        print(f"{name}: {100 * part:.0f}%")

print(len(scores), "and", len(first), "people")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
1413 and 548 people
~~~
</details>
<!-- #endregion -->

**(a)** Run `reach(scores)`. If 1.2 in 100 of these people had OCD, as in [the survey](l18_concept_obsessions_compulsions_habits.qmd#c1-ordinary), how
many would that be? If all of those reached the line, what share of the people at the line would they be?

**(b)** Run `together(scores, "stai_total")`, for trait anxiety, and `together(scores, "sds_total")`, for depression. What goes with the score?

**(c)** Do the same for `first`, the other people. What holds?

**(d)** Judge each claim, and rewrite it if it is too strong:

1. "In both groups, higher scores tended to go with more anxiety."
2. "One in four of these people has OCD."
3. "The OCI-R measures anxiety."

**Hint:** in (a), `0.012 * len(scores)` is the number of people.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
reach(scores)
print(f"with OCD, as in the survey: {0.012 * len(scores):.0f}")
print(f"of 348 at the line, at most {100 * 0.012 * len(scores) / 348:.0f}%")
together(scores, "stai_total")
together(scores, "sds_total")
reach(first)
together(first, "stai_total")
together(first, "sds_total")
~~~

~~~text
348 of 1413 reach 21: 24.6%
with OCD, as in the survey: 17
of 348 at the line, at most 5%
stai_total: +0.46
sds_total: +0.45
144 of 548 reach 21: 26.3%
stai_total: +0.53
sds_total: +0.49
~~~

**(a)** 348 people reach the line, 24.6%. About 17 would have OCD. Even if all 17 reached the line, they would be 5% of those at the line. That holds if
these people are like the survey's; the tables cannot tell. Step 3 (c) put 8 + 357 = 365 of 1,000 at the same line, 36.5%.
A smaller share reaches it here: these are other people, and there the false alarms were taken from the questionnaire's first study.

**(b)** Both: $+0.46$ with trait anxiety and $+0.45$ with depression. In this group, people who report more of one trouble tend to report more of the
others. The correlation does not say why.

**(c)** Much the same: 26.3% reach the line, and the correlations are $+0.53$ and $+0.49$.

**(d)**

1. **Fits the evidence.** The correlation is positive in both groups, and the claim says only "tended".
2. **Not supported,** by (a). One in four reaches the line, and a score is no diagnosis. If these people are like the survey's, at most 5% of those at
   the line have OCD.
3. **Too strong.** "Its score goes with anxiety, in part" fits: $+0.46$ is far from 1, so the two scales do not put the people in the same order.
</details>
<!-- #endregion -->

### Exercise 2: Counting, and the same total

The same tables. First, a check that each row of `answers` can be read beside its total in `scores`. This cell is given:

```python
print((answers.filter(like="OCI_").sum(axis=1) == scores.oci_total).all())
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
True
~~~
</details>

In every row, the 18 answers add up to the total.
<!-- #endregion -->

The 18 questions are of six kinds, three questions each: hoarding, checking, order, numbers, washing and unwanted thoughts. The three about numbers ask
about feeling driven to count, about having to repeat numbers, and about good and bad numbers. The table `kinds` has one column for each kind: the sum
of its three answers.

**(a)** Run `some(kinds)`: the share of people who report each kind at least a little. Which three are reported most, and by what share? And numbers?

**(b)** `answers.OCI_4` is the question on feeling driven to count while doing things. With one line of code each, find the share that says more than
"not at all" among the people under the line, and among those who reach it.

**(c)** Take `kinds[scores.oci_total == 21]`, the people with a total of exactly 21. How many are they, and how many different rows are there?

**(d)** Judge each claim, and rewrite it if it is too strong:

1. "Whoever feels driven to count has OCD."
2. "In these people, the drive to count was reported more often by those who reached the line."
3. "Two people with the same score have the same trouble."

**Hint:** in (b), `(answers.OCI_4[scores.oci_total < 21] > 0).mean()` is a share between 0 and 1. In (c), `.drop_duplicates()` keeps one of each
different row.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
some(kinds)
under = (answers.OCI_4[scores.oci_total < 21] > 0).mean()
over = (answers.OCI_4[scores.oci_total >= 21] > 0).mean()
print(f"counting: under the line {100 * under:.0f}%, at it {100 * over:.0f}%")
same = kinds[scores.oci_total == 21]
print(len(same), "people with 21;", len(same.drop_duplicates()), "different rows")
~~~

~~~text
hoarding: 80%
checking: 74%
order: 79%
numbers: 49%
washing: 49%
thoughts: 70%
counting: under the line 25%, at it 76%
35 people with 21; 35 different rows
~~~

**(a)** Hoarding 80%, order 79% and checking 74%. Numbers, 49%: about half of these people report at least a little of it.

**(b)** 25% of the people under the line, and 76% of those who reach it.

**(c)** 35 people have exactly 21, and there are 35 different rows: no two of them have the same six sums.

**(d)**

1. **Too strong.** "Some people who feel driven to count have OCD" fits: counting is among
   [the symptoms of OCD](l18_concept_obsessions_compulsions_habits.qmd#c1-levels). But here one in four of the people under the line says so, and the
   line itself is no diagnosis.
2. **Fits the evidence:** 76% against 25%. In part this is so by construction, because the question counts for the total: whoever says "extremely" to it
   already has 4 of the 21 points.
3. **Not supported,** by (c). The same total of 21 came from 35 different sets of troubles.
</details>
<!-- #endregion -->

## Summary

- An act can gain value by the relief that it brings, though it gains nothing outside.
- With all the credit to the look, sixty safe nights left the fear as it was. Two nights held back were enough in the model, and one was not.
- With enough practice, and a habit's share over one half, the act went on after its reason was gone. The test shows a habit only if the reason is gone
  for the person too.
- The same questionnaire gave 7% in one group and 77% in another: how probable the condition is at the line depends on who was asked.
- In two groups of adults who answered online, about one in four reached the line of the OCI-R. The score went with anxiety and with depression too,
  and the same total hid different troubles.
- To practice by hand, go to the [exercise page](l18_exercises_obsessions_compulsions_habits.qmd). Lesson 19 is about stress, anxiety, trauma and
  dissociation.
