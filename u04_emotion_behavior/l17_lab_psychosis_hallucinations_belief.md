---
title: "Lab: Psychosis, Hallucinations, and Belief: When Expectation Outweighs the Evidence"
unit: "IV"
lesson: 17
type: lab
tags: [hallucination, delusion, psychosis, signal detection, aberrant salience, reality monitoring, bayes, numpy, pandas]
difficulty: introductory
duration: "60 mins"
---

# Lab: Psychosis, Hallucinations, and Belief: When Expectation Outweighs the Evidence

**Goal:** build a listener who expects a voice, and find two causes of the same false alarms; give importance at random to things that have none;
see when a denial moves a belief and when it does not; and then test two explanations of unusual experiences on the answers of real people. This lab
goes with the concept page
[Psychosis, Hallucinations, and Belief: When Expectation Outweighs the Evidence](l17_concept_psychosis_hallucinations_belief.qmd), which has the
sources of what is said there about people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup, and the worked run and question (a) of Steps 1 to 3, go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u04_emotion_behavior/l17_lab_psychosis_hallucinations_belief.ipynb)

## Setup

- **One download.** Exercise 1 of *Your Turn* downloads a table of 0.5 MB. Nothing else is downloaded, and Colab has every package.
- **What is real here.** Steps 1 to 3 are invented: they show what a model does. Exercises 1 and 2 use the answers of real people.
- **What this lab is not.** No model here tests a person. If an experience of your own worries you, talk to a health professional.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and computes one sensitivity as in Lesson 7: $d' = z_H - z_F$, where $H$ is the share of hits and $F$ the share of
false alarms. `norm.ppf` gives the $z$ of a share.

```python
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

print(f"hits 0.84, false alarms 0.16: d' = {norm.ppf(0.84) - norm.ppf(0.16):.1f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
hits 0.84, false alarms 0.16: d' = 2.0
~~~
</details>

The two $z$ are about $1$ and $-1$, so $d'$ is 2.0. The criterion, $c = -\frac{z_H + z_F}{2}$, is 0 here: this person leans neither to yes nor to no.
Below 0, a person says yes more easily; above 0, less easily.
<!-- #endregion -->

## Step 1: A listener in the hall

The invented hall of [section 2 of the concept page](l17_concept_psychosis_hallucinations_belief.qmd#c2-apart): you wait for your name in a noisy
place. Level 0 is the usual noise, and level 10 a clear voice. You expect the voice at 8, with an SD of 4. Your hearing measures the level with an SD
of 2. The percept is an average of the two:

$$\text{percept} = w \cdot 8 + (1 - w) \cdot \text{measured}, \qquad w = \frac{1/s_E^2}{1/s_E^2 + 1/s_M^2}$$

Here $s_E$ is the SD of the expectation, `expect_sd`, and $s_M$ that of the sense, `sense_sd`. The more reliable of the two gets the larger share.
You report a voice when the percept is 4 or more: that is `line`.

The function `listener` gives this listener 100,000 moments with a soft voice, at level 4, and as many in silence. It prints the share of hits, the
share of false alarms, $d'$ and $c$. The cell runs three listeners: the usual one; one with a firmer expectation, with an SD of 2 instead of 4; and
one with a poorer sense, with an SD of 4 instead of 2.

```python
def listener(expect_sd=4, sense_sd=2, line=4, moments=100_000):
    """Expects a voice at level 8; reports one when the percept reaches the line."""
    rng = np.random.default_rng(17)
    share = expect_sd**-2 / (expect_sd**-2 + sense_sd**-2)
    reports = []
    for level in (4, 0):    # a soft voice; silence
        measured = rng.normal(level, sense_sd, moments)
        percept = share * 8 + (1 - share) * measured
        reports.append((percept >= line).mean())
    hits, false = reports
    high, low = norm.ppf(hits), norm.ppf(false)
    print(f"hits {hits:.2f}, false alarms {false:.2f};",
          f"d' = {high - low:.1f}, c = {-(high + low) / 2:+.1f}")

listener()
listener(expect_sd=2)
listener(sense_sd=4)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
hits 0.69, false alarms 0.07; d' = 2.0, c = +0.5
hits 0.98, false alarms 0.50; d' = 2.0, c = -1.0
hits 0.84, false alarms 0.50; d' = 1.0, c = -0.5
~~~
</details>

The last two listeners report a voice in half of the silent moments, and the usual one in 7%. The false alarms alone do not tell the two apart. The
other numbers do:

- **The firm expectation** has the same $d'$ as the usual listener, 2.0. Its criterion went down, from $+0.5$ to $-1.0$. It separates voice from silence as
  well as before, but it reports a voice from a lower measured level.
- **The poor sense** has a $d'$ of 1.0. Voice and silence are now harder to separate.

In both, the share of the expectation went from 0.2 to 0.5. A share depends on both SDs, so it does not say which one changed.
<!-- #endregion -->

**(a)** Predict, then run `listener(expect_sd=2, sense_sd=1)`: a firm expectation and a good ear. Why are there so few false alarms?

**(b)** There is a third way to the same false alarms: someone who just says yes more easily. Complete `listener(line=____)`, with one decimal, to get
the four numbers of the firm expectation.

**(c)** These numbers cannot tell a voice that was heard from a yes that was only said. What else would you record?

```python
# (a) Predict first. Then uncomment the line and run it.
# listener(expect_sd=2, sense_sd=1)

# (b) Complete the line, then uncomment it.
# listener(line=____)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
listener(expect_sd=2, sense_sd=1)
listener(line=1.6)
~~~

~~~text
hits 0.84, false alarms 0.00; d' = 4.0, c = +1.0
hits 0.98, false alarms 0.50; d' = 2.0, c = -1.0
~~~

**(a)** The hits are 0.84, the false alarms 0.00, $d'$ is 4.0 and $c$ is $+1.0$. The expectation is firm, but its share is 0.2 again, that of the usual
listener, because the sense became more reliable too. So this listener also reports a voice only when the measured level is 3 or more. An ear with an
SD of 1 almost never measures 3 or more in silence. The expectation is as firm as that of the second listener; what changed is the ear.

**(b)** With `line=1.6`. The firm listener begins to report where the measured level is 0. When the usual listener measures 0, the percept is
$0.2 \cdot 8 = 1.6$. With the line there, both say yes to the same measured levels.

**(c)** For example, how sure the person is of each voice. Or the reports when right answers are paid: someone who only says yes easily could
then say it less, and a voice that is really heard may still be reported.
</details>
<!-- #endregion -->

## Step 2: Importance at random

In [section 4 of the concept page](l17_concept_psychosis_hallucinations_belief.qmd#c4-salience), red cars bring nothing, and a stray signal gives them
importance. Here is another invented world, with five cues a day for 100 days. Only the first cue brings a reward, of 1. The other four are neutral.
At each meeting, a cue may also come with a stray signal of 1; `stray` is the chance of it. The value of each cue changes as in Lesson 14:

$$\text{new value} = \text{value} + 0.5 \cdot (\text{reward} + \text{stray signal} - \text{value})$$

We say that a cue matters on a day when its value is over a half. The function `cues` prints on how many days each cue matters, and the last day on
which one of the neutral cues does. The first run has no stray signals.

```python
def cues(stray=0.4, stop=None, days=100):
    """Five cues a day, a reward for the first; stray: chance of a stray signal."""
    rng = np.random.default_rng(17)
    reward = np.array([1, 0, 0, 0, 0])
    value, over, last = np.zeros(5), np.zeros(5, dtype=int), None
    for day in range(1, days + 1):
        if day == stop:
            stray = 0
        signal = rng.random(5) < stray
        value = value + 0.5 * (reward + signal - value)
        over += value > 0.5
        if (value[1:] > 0.5).any():
            last = day
    print(f"days over a half: first cue {over[0]}, the others {over[1:].tolist()}")
    print(f"last such day for one of the others: {last}")

cues(stray=0)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
days over a half: first cue 99, the others [0, 0, 0, 0]
last such day for one of the others: None
~~~
</details>

Only the cue with a reward ever matters. On day 1 its value is exactly a half, so it matters from day 2 on. The neutral cues bring nothing, and they
stay at 0.
<!-- #endregion -->

**(a)** Predict, then run `cues()`, with a chance of 0.4. Here 0.4 is how often the stray signal comes; in the red cars it was how large it is. Do
the same neutral cues always matter?

**(b)** The stray signals end at day 51: run `cues(stop=51)`. On which day does a neutral cue last matter?

**(c)** Complete `cues(stray=____)`, with one decimal and over 0, so that no neutral cue matters on more than 20 of the 100 days.

**(d)** Name two things about a delusion that this model leaves out.

```python
# (a) Predict first. Then uncomment the line and run it.
# cues()

# (b) The stray signals end at day 51.
# cues(stop=51)

# (c) Complete the line, then uncomment it.
# cues(stray=____)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
cues()
cues(stop=51)
cues(stray=0.1)
~~~

~~~text
days over a half: first cue 99, the others [40, 42, 35, 47]
last such day for one of the others: 99
days over a half: first cue 99, the others [23, 19, 18, 20]
last such day for one of the others: 50
days over a half: first cue 99, the others [8, 16, 10, 8]
last such day for one of the others: 99
~~~

**(a)** The neutral cues matter on 40, 42, 35 and 47 days. No: each one matters on some days and not on others, and chance chooses which. None of them
ever brought a reward.

**(b)** On day 50, the last day with stray signals. Here the value of a neutral cue never passes 1, and it loses half of its size on each day without a
signal. So on day 51 none is over a half.

**(c)** With `stray=0.1`: the largest count is 16 days. With 0.2, one of the cues already matters on 25 days.

**(d)** For example: the explanation that the person finds for what seems important, and why that one and not another; the fear; the other people, who
may agree, doubt or argue. The model gives importance to a cue. It has no belief about it.
</details>
<!-- #endregion -->

## Step 3: Who says it

The invented man of [section 4 of the concept page](l17_concept_psychosis_hallucinations_belief.qmd#c4-keeps) believes, at 0.80, that he is followed. A
friend looks and says "nobody follows you". What she finds is right 9 times in 10, whether he is followed or not. How far should her words move him? It
depends on what he believes of her.

His **trust** $t$ is the probability, for him, that she says what she found. Otherwise she is part of the plot, and says "nobody" whatever is true. The
odds of his belief are multiplied by a ratio: how often he would hear "nobody" if he were followed, over how often if he were not.

$$\text{odds after} = \text{odds before} \cdot \frac{1 - 0.9t}{1 - 0.1t}$$

[Section 4 of the concept page](l17_concept_psychosis_hallucinations_belief.qmd#c4-keeps) shows where this ratio comes from: he may hear "nobody" because
she found nobody, or because she is part of the plot.

The function `belief` computes it. With `friends`, several friends look, each on their own, and all say "nobody". The cell runs two cases: full trust,
and none.

```python
def belief(trust, friends=1, start=0.8):
    """Each friend says: nobody. trust: the chance that she says what she found."""
    odds = start / (1 - start)
    for friend in range(friends):
        if_followed = trust * 0.1 + (1 - trust)    # not trusted: always "nobody"
        if_not = trust * 0.9 + (1 - trust)
        odds = odds * if_followed / if_not
    print(f"trust {trust}, friends {friends}: {odds / (1 + odds):.2f}")

belief(1)
belief(0)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
trust 1, friends 1: 0.31
trust 0, friends 1: 0.80
~~~
</details>

With full trust, one denial takes the belief from 0.80 to 0.31. With no trust it stays at 0.80, and there is no error of calculation in that: someone
who is part of the plot says "nobody" in both cases, so the word tells him nothing. What keeps this belief is what he believes of her.
<!-- #endregion -->

**(a)** Predict, then run `belief(0.5)`. Is it halfway between the two?

**(b)** Five friends look: run `belief(1, 5)`, `belief(0.5, 5)` and `belief(0, 5)`. What do more friends change, and for whom?

**(c)** Complete `belief(____, 2)`, two friends, with the least trust, with one decimal, that brings him under one half.

**(d)** What would you do first, bring more proof or gain his trust? What does the model leave out?

```python
# (a) Predict first. Then uncomment the line and run it.
# belief(0.5)

# (b) Five friends.
# belief(1, 5)
# belief(0.5, 5)
# belief(0, 5)

# (c) Complete the line, then uncomment it.
# belief(____, 2)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
belief(0.5)
belief(1, 5)
belief(0.5, 5)
belief(0, 5)
belief(0.6, 2)
~~~

~~~text
trust 0.5, friends 1: 0.70
trust 1, friends 5: 0.00
trust 0.5, friends 5: 0.21
trust 0, friends 5: 0.80
trust 0.6, friends 2: 0.49
~~~

**(a)** No. It is 0.70, much nearer to the 0.80 of no trust than to the 0.31 of full trust. If he is followed, he would hear "nobody" mostly from friends
who are part of the plot, and with a trust of 0.5 that is not rare.

**(b)** With full trust, five denials leave 0.00. With a trust of 0.5 they leave 0.21: each one moves him a little, and they add up. With no trust they
leave 0.80, the same as before.

**(c)** With 0.6, which gives 0.49. A trust of 0.5 gives 0.57.

**(d)** In the model, trust comes first: with none, no number of denials counts. The model leaves out, for example, that his trust may fall when she says
no, and what the belief means to him.
</details>
<!-- #endregion -->

## Your Turn

Try each one before you open its solution. Exercise 2 uses what the first cell of Exercise 1 makes.

### Exercise 1: Voices in noise: 583 people

[A study at several sites](https://doi.org/10.1177/0956797620985832), by Moseley and others (2021), asked whether unusual experiences go with some ways of
hearing and remembering. The article is under the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its table is
[on OSF](https://osf.io/eqy76/), whose record states no license; here you compute only counts, means and correlations from it. The study chose people of the
general population, not a group of patients.

Each person answered yes or no to 32 questions about unusual experiences ("do you ever ...?"). The number of yes is `CAPS_total`. In the noise task, each
heard 72 bursts of noise, half of them with a voice, and said whether there was one.

The next cell is given. It downloads the table and applies the study's rules, as far as the table allows. One of them leaves out whoever has a
hearing diagnosis. Of the 1,513 people, 1,390 stay; the article counts 1,394. Of the 1,390, 594 did the noise task; the others took part online, without it. The task's own rules leave out 11 more, 10 of them because their $d'$ was 0 or less. The cell also defines three functions:

- `voices(low, high)` gives the means of the noise task for the people with that many experiences, from `low` to `high`;
- `words(low, high)` does the same for the memory task of Exercise 2;
- `together(column)` gives the rank correlation of a measure with the number of experiences: $+1$ if the two put the people in the same order, $-1$ if
  in opposite orders, and near 0 if neither.

```python
URL = "https://osf.io/download/wrufj/?version=1"
path = Path("/tmp/hallucinatory_experiences.csv")
if not path.exists():
    urllib.request.urlretrieve(URL, path)    # 0.5 MB
data = pd.read_csv(path)

# The study's rules, as far as the table allows: attention, hearing, time
kept = data[(data.failed_checks < 2) & (data.hearing_diagnosis != "Yes")
            & (data.CAPS_mean_rt >= 1.5) & (data.CAPS_missing < 11)]
noise = kept[(kept.sdt_d > 0) & (kept.sdt_hits > 10)
             & (kept.sdt_hits - kept.sdt_fa != 100)]
memory = kept[(kept.smt_overall_acc != 100) & (kept.smt_overall_acc > 33.33)
              & (kept.smt_oldnew_acc > 50)]

def voices(low, high):
    """Voices in noise, for people with low to high experiences."""
    group = noise[noise.CAPS_total.between(low, high)]
    mean = group[["sdt_hits", "sdt_fa", "sdt_d", "sdt_c"]].mean()
    print(f"{len(group)} people: hits {mean.sdt_hits:.0f}%,",
          f"false alarms {mean.sdt_fa:.0f}%,",
          f"d' = {mean.sdt_d:.2f}, c = {mean.sdt_c:+.2f}")

def words(low, high):
    """Heard and imagined words, for people with low to high experiences."""
    group = memory[memory.CAPS_total.between(low, high)]
    print(f"{len(group)} people, words out of 24:",
          f"imagined called heard {group.smt_imagine_hear.mean():.1f},",
          f"heard called imagined {group.smt_hear_imagine.mean():.1f}")

def together(column):
    """Rank correlation of a measure with the number of experiences."""
    rows = noise if column.startswith("sdt") else memory
    print(f"{column}: {rows.CAPS_total.rank().corr(rows[column].rank()):+.2f}")

print(len(data), "people,", len(kept), "kept; noise task:", kept.sdt_d.count(),
      "did it,", len(noise), "used; word task:", len(memory), "used")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
1513 people, 1390 kept; noise task: 594 did it, 583 used; word task: 1378 used
~~~
</details>

Two tables are ready: `noise`, with 583 people, and `memory`, with 1,378. In `noise`, `sdt_hits` and `sdt_fa` are percentages, and `sdt_d` and `sdt_c` are
each person's $d'$ and $c$. The function averages them over the people; from the mean hits and the mean false alarms you would get other numbers.
<!-- #endregion -->

**(a)** Compare the people with none or one of the experiences, `voices(0, 1)`, with those with eight or more, `voices(8, 32)`. Which fits the
difference, a firm expectation or a poor sense? **Hint:** go back to the three listeners of Step 1.

**(b)** Run `together("sdt_fa")`, and the same with `sdt_d` and `sdt_c`. How strong is each link with the number of experiences?

**(c)** What share of the people with eight or more had fewer false alarms than the mean of the first group? And what share of the first group itself?
What do the two shares say of a test for one person? **Hint:** `noise[noise.CAPS_total >= 8].sdt_fa` has the false alarms of the second group. For the first
group, change the condition.

**(d)** Judge:

1. "Unusual experiences go with saying yes more easily to a voice in noise."
2. "They come from strong expectations."
3. "This task finds who hallucinates."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
voices(0, 1)
voices(8, 32)
for column in ["sdt_fa", "sdt_d", "sdt_c"]:
    together(column)
usual = noise[noise.CAPS_total <= 1].sdt_fa
many = noise[noise.CAPS_total >= 8].sdt_fa
mean = usual.mean()
print(f"eight or more, under the first mean: {100 * (many < mean).mean():.0f}%")
print(f"none or one, under the first mean: {100 * (usual < mean).mean():.0f}%")
~~~

~~~text
177 people: hits 71%, false alarms 21%, d' = 1.64, c = +0.24
137 people: hits 77%, false alarms 26%, d' = 1.57, c = +0.02
sdt_fa: +0.14
sdt_d: -0.05
sdt_c: -0.17
eight or more, under the first mean: 56%
none or one, under the first mean: 64%
~~~

**(a)** The people with eight or more have more false alarms, 26% against 21%, and also more hits, 77% against 71%. The criterion is lower, $+0.02$ against
$+0.24$, and the sensitivity is nearly the same, 1.57 against 1.64. That is the pattern of the firm expectation, or of an easier yes: by question (b) of
Step 1, these numbers do not tell the two apart. With a poor sense, it is $d'$ that would be lower. These are the people kept: those with a $d'$ of 0
or less were left out.

**(b)** All three are weak: $+0.14$ for the false alarms, $-0.05$ for $d'$ and $-0.17$ for $c$. The study does not rule out a small loss of sensitivity.

**(c)** Of the people with eight or more, 56% had fewer false alarms than the mean of the people with none or one. Of the first group itself, 64% did, so
the comparison is 56% with 64%, and not with 50%. The two groups overlap widely, so the false alarms of one person tell very little about that person.

**(d)** The three verdicts:

1. Fits the evidence, on average and weakly: it says that the two go together, and they do.
2. Too strong. A version that fits: "They go with a lower criterion, as a strong expectation would give." These numbers do not show what people
   expected, and an easier yes gives the same ones.
3. Not supported, by (c): the false alarms do not tell even these two groups apart, person by person.
</details>
<!-- #endregion -->

### Exercise 2: Heard, or only imagined? 1,378 people

The same study had a memory task. Each person heard 24 words and imagined hearing 24 others. Later, for each word, they said whether it was
heard, imagined or new. In `memory`, the column `smt_imagine_hear` counts the imagined words that a person called heard, and `smt_hear_imagine` the heard words
called imagined.

[Section 3 of the concept page](l17_concept_psychosis_hallucinations_belief.qmd#c3-mine) has an explanation of voices: one's own act, taken for another's.
Here you test it on this task.

**(a)** If unusual experiences came from taking one's own for another's, which error should rise with them: imagined words called heard, heard words called
imagined, or both?

**(b)** Run `words(0, 1)` and `words(8, 32)`. Then run `together` with `smt_imagine_hear` and with `smt_hear_imagine`. Does the predicted error rise?

**(c)** [A meta-analysis](https://doi.org/10.1017/S0033291712002760) of studies published up to 2012 found this error more often in patients who hallucinate, and
in other people prone to it, than in comparison groups. Give two reasons why the results may differ.

**(d)** Judge:

1. "In these people, this error did not go with unusual experiences."
2. "So telling mine from not mine has nothing to do with hearing voices."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
words(0, 1)
words(8, 32)
together("smt_imagine_hear")
together("smt_hear_imagine")
~~~

~~~text
410 people, words out of 24: imagined called heard 3.9, heard called imagined 6.5
308 people, words out of 24: imagined called heard 4.1, heard called imagined 6.0
smt_imagine_hear: +0.02
smt_hear_imagine: -0.05
~~~

**(a)** The first alone. An imagined word is one's own; to call it heard is to give it to someone else. The other error goes the opposite way.

**(b)** No. The imagined words called heard are 3.9 of 24 in the people with none or one of the experiences, and 4.1 in those with eight or more. The
correlation is $+0.02$. For the heard words called imagined, the means are 6.5 and 6.0, and the correlation is $-0.05$.

**(c)** For example:

- **The people.** There, people chosen because they hallucinate or are prone to it. Here, people of the general population, most of them with few such
  experiences.
- **The task.** Here one's own words were only imagined. In another study, people may say them aloud.
- **The studies.** Many studies are small, and a small study may be printed more easily when it finds an effect.

**(d)** The two verdicts:

1. Fits the evidence, for this task: it speaks only of these people and this error.
2. Not supported. This is one task, without a group of patients, and other tasks and other people gave another result.
</details>
<!-- #endregion -->

## Summary

- A firm expectation and a poor sense gave the same false alarms. The sensitivity told them apart: only the poor sense lowered it.
- An easier yes gave the same four numbers as the firm expectation. To tell those two apart, one has to record something else.
- Stray signals made neutral cues matter, and chance chose when. The model gives importance, but no explanation.
- The more the man trusted his friend, the more her denial moved his belief. With no trust, five denials did not move it at all.
- In real people, more unusual experiences went with a lower criterion, weakly and on average. Imagined words called heard did not rise with them.
- To practice by hand, go to the [exercise page](l17_exercises_psychosis_hallucinations_belief.qmd). Lesson 18 is about obsessions, compulsions and
  habits.
