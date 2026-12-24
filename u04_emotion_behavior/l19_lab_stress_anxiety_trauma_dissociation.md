---
title: "Lab: Stress, Anxiety, Trauma, and Dissociation: Answers That Outlast Their Cause"
unit: "IV"
lesson: 19
type: lab
tags: [stress, anxiety, fear, trauma, tolerance, withdrawal, alarm, heart rate, base rate, physionet, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Stress, Anxiety, Trauma, and Dissociation: Answers That Outlast Their Cause

**Goal:** follow a fear from place to place while nothing bad happens; give a body the same dose every day, and then take it away; set an alarm for a
harm that is no longer there; and then read the hearts of 20 real people before, during and after something unpleasant. This lab goes with the concept
page [Stress, Anxiety, Trauma, and Dissociation: Answers That Outlast Their Cause](l19_concept_stress_anxiety_trauma_dissociation.qmd), which has the
sources of what is said there about people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked run and question (a) of Steps 1 and 2 go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u04_emotion_behavior/l19_lab_stress_anxiety_trauma_dissociation.ipynb)

## Setup

- **One cell downloads.** The given cell of Exercise 1, in *Your Turn*, downloads one archive of 3.9 MB. Colab has every package.
- **What is real here.** Steps 1 to 3 are invented: the fears, the doses and the noises are numbers of a model. Exercises 1 and 2 use real recordings.
- **What this lab is not.** No model here tests or treats a person. If a worry, a memory or a drug troubles you, talk to a health professional.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and the line of an invented alarm for noises at night. A ring costs 1, some lost sleep, whether there is a danger or not.
A missed danger costs 40, and a ring prevents all of that harm. Then it pays, on average, to ring when the danger is more probable than

$$\text{line} = \frac{\text{cost of a ring}}{\text{cost of the harm}}$$

```python
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ring, harm = 1, 40
print(f"ring if the danger is more probable than {ring / harm}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
ring if the danger is more probable than 0.025
~~~
</details>

The line is $\frac{1}{40} = 0.025$. A noise that is a danger only 3 times in 100 is already worth a ring. Step 3 tries this line on 1,000 noises.
<!-- #endregion -->

## Step 1: Safe visits

The woman of [the concept page](l19_concept_stress_anxiety_trauma_dissociation.qmd#c2-place) is invented. She was robbed on a street four months ago,
and now fears three places: the clinic's yard, the street and the bus. The fear in a place goes from 0 to 10, and each of hers starts at 8. A **safe
visit** is one in which nothing bad happens. In the model:

- in the place that she visits, the fear loses half of what it has there: this is the **drop**;
- in every other place, it loses a share of that drop, the **carry**, here 0.2. No fear falls under 0.

The function `visits` takes a `route`, the places in the order of the visits, and prints the fear left in each. The cell makes three visits in two ways:
all to the clinic's yard, and then one to each place.

```python
def visits(route, carry=0.2):
    """Safe visits, one by one: the fear left in each place."""
    fear = {"clinic": 8, "street": 8, "bus": 8}
    for here in route.split():
        drop = fear[here] / 2
        for place in fear:
            loss = drop if place == here else carry * drop
            fear[place] = max(0, fear[place] - loss)
    print(", ".join(f"{place} {left:.1f}" for place, left in fear.items()))

visits("clinic clinic clinic")
visits("clinic street bus")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
clinic 1.0, street 6.6, bus 6.6
clinic 2.6, street 3.0, bus 3.2
~~~
</details>

Three visits to the clinic's yard took its fear from 8 to 4, 2 and 1. The street and the bus are still at 6.6: she feels safe here, and not there. One
visit to each place left every fear under 4. In the model a visit takes away more where there is more fear left, and the third visit to the yard had
only a 2 to halve.
<!-- #endregion -->

**(a)** Predict, then run `visits("clinic clinic clinic clinic clinic clinic")`. What do three more visits to the clinic's yard do for the street?

**(b)** Complete `visits("____")` with six visits that leave every place under 2.

**(c)** Run `visits("clinic clinic clinic", carry=0)`, and then the same with `carry=1`. Which kind of person, or of fear, does each one stand for?

**(d)** Name two things that the model leaves out.

```python
# (a) Predict first. Then uncomment the line and run it.
# visits("clinic clinic clinic clinic clinic clinic")

# (b) Complete the line with six visits, then uncomment it.
# visits("____")

# (c) Nothing is carried, and then everything.
# visits("clinic clinic clinic", carry=0)
# visits("clinic clinic clinic", carry=1)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
visits("clinic clinic clinic clinic clinic clinic")
visits("clinic street bus clinic street bus")
visits("clinic clinic clinic", carry=0)
visits("clinic clinic clinic", carry=1)
~~~

~~~text
clinic 0.1, street 6.4, bus 6.4
clinic 0.8, street 1.1, bus 1.4
clinic 1.0, street 8.0, bus 8.0
clinic 1.0, street 1.0, bus 1.0
~~~

**(a)** Almost nothing. The street goes from 6.6 to 6.4. The yard has little fear left to lose, so there is little to carry.

**(b)** For example, two visits to each place, in turn. Other routes work too, but none that leaves a place out: with six visits, a place that she
never visits stays over 2.

**(c)** With a carry of 0, nothing learned at the clinic's yard helps elsewhere: each place has its own fear, and has to be learned by itself. With a
carry of 1, safe in one place is safe in all, as if the three were one place to her.

**(d)** For example: a visit can go badly; the fear can return with time; and some places are really dangerous, so that the fear there is right.
</details>

A fear that is gone in one place can wait in another. Whoever sees her calm in the clinic's yard does not see the street.
<!-- #endregion -->

## Step 2: The usual dose, after a break

In [the concept page's model](l19_concept_stress_anxiety_trauma_dissociation.qmd#c3-push) the body builds a **push** against a drug that is taken again
and again. The drug and its units are invented. The usual dose is 8, and the push starts at 0:

- on each day, $\text{effect} = \text{dose} - \text{push}$, and without the drug, $\text{effect} = 0 - \text{push}$;
- after each day, the push moves toward that day's dose, which is 0 on a day without. The rate is one half:

$$\text{new push} = \text{push} + \text{rate} \cdot (\text{dose} - \text{push})$$

The function `effects` takes a `plan` with one sign for each day: `u` for the usual dose, and `-` for a day without. It prints the effect on each day. The
cell gives the usual dose on four days, and then takes it away for three.

```python
def effects(plan, dose=8, rate=0.5):
    """The effect on each day: u, the usual dose; -, a day without."""
    push, felt = 0, []
    for day in plan:
        taken = dose if day == "u" else 0
        felt.append(f"{taken - push:+.1f}")
        push = push + rate * (taken - push)
    print(" ".join(felt))

effects("uuuu---")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
+8.0 +4.0 +2.0 +1.0 -7.5 -3.8 -1.9
~~~
</details>

The dose is the same on the first four days, and its effect halves each day: this is **tolerance**. On the first day without, the drug is gone and the
push is still there, so what is felt is the push alone, $0 - 7.5 = -7.5$: this is **withdrawal**. It fades because, with no drug, the push has nothing
left to answer.
<!-- #endregion -->

**(a)** Predict, then run `effects("uuuuuuuu")`. Why would someone take more?

**(b)** Complete `effects("uuuuuuuu" + "-" * ____)` with the least number of days without after which the last effect is less than 0.3 from zero.

**(c)** Run `effects("uuuuuuuu" + "-" * 10 + "u")`: eight days with the usual dose, a break of ten, and the usual dose again. Compare the last day with
the eighth. Why is this a danger?

**(d)** Run `effects("uuuu---", rate=0.1)`. What is different in a body that adapts slowly? And is this a model of addiction?

```python
# (a) Predict first. Then uncomment the line and run it.
# effects("uuuuuuuu")

# (b) Complete the line, then uncomment it.
# effects("uuuuuuuu" + "-" * ____)

# (c) The usual dose, after a break.
# effects("uuuuuuuu" + "-" * 10 + "u")

# (d) A body that adapts slowly.
# effects("uuuu---", rate=0.1)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
effects("uuuuuuuu")
effects("uuuuuuuu" + "-" * 6)
effects("uuuuuuuu" + "-" * 10 + "u")
effects("uuuu---", rate=0.1)
~~~

The third line is long, and is broken in two here:

~~~text
+8.0 +4.0 +2.0 +1.0 +0.5 +0.2 +0.1 +0.1
+8.0 +4.0 +2.0 +1.0 +0.5 +0.2 +0.1 +0.1 -8.0 -4.0 -2.0 -1.0 -0.5 -0.2
+8.0 +4.0 +2.0 +1.0 +0.5 +0.2 +0.1 +0.1
    -8.0 -4.0 -2.0 -1.0 -0.5 -0.2 -0.1 -0.1 -0.0 -0.0 +8.0
+8.0 +7.2 +6.5 +5.8 -2.8 -2.5 -2.2
~~~

**(a)** On the eighth day the effect is +0.1: the push has almost caught up with the dose. A larger dose would bring back the first effect, but only for a
time, because the push would then move toward the larger dose.

**(b)** 6 days. After 5, the last effect is still $-0.5$.

**(c)** The last day has +8.0, and the eighth day had +0.1, with the same dose. During the break the push faded, so the body no longer pushes back. A dose
that was hardly felt before the break now acts in full. This is a danger for real people too: a person who quits a
drug, and then takes as much of it as before, can easily overdose. The concept page has [the source](l19_concept_stress_anxiety_trauma_dissociation.qmd#c3-push).

**(d)** There is less tolerance: on the fourth day the effect is still +5.8, and not +1.0. The withdrawal is weaker, $-2.8$ and not $-7.5$, but it
fades more slowly: each day takes away a tenth of it, and not a half. It is not a model of addiction, only of dependence. Nothing in it seeks the drug, or goes on
using it despite the harm.
</details>

In (c) the dose did not change. The body did. Nobody should stop or change a medicine without the doctor who prescribes it.
<!-- #endregion -->

## Step 3: Where to set an alarm

Now the line of the setup meets 1,000 invented noises, of five kinds:

| Noises of this kind | Chance that each is a danger |
|---:|---:|
| 10 | 0.5 |
| 50 | 0.1 |
| 240 | 0.02 |
| 400 | 0.008 |
| 300 | 0.001 |

The function `alarm` rings at each noise whose chance of danger is over the `line`. It prints how many rings there are, how many of them are for
nothing, how many dangers are missed, and the cost of it all. The rings for nothing and the missed dangers are averages, so 13.3 missed dangers are possible.
The cell tries a high line, 0.3, and then the line of the formula, 0.025.

```python
kinds = [(10, 0.5), (50, 0.1), (240, 0.02), (400, 0.008), (300, 0.001)]
chances = np.repeat([p for n, p in kinds], [n for n, p in kinds])

def alarm(line, ring=1, harm=40):
    """Ring at each noise whose chance of danger is over the line."""
    rings, silent = chances[chances > line], chances[chances <= line]
    print(f"line {line}: {len(rings)} rings, {sum(1 - rings):.0f} for nothing;",
          f"{sum(silent):.1f} dangers missed;",
          f"cost {ring * len(rings) + harm * sum(silent):.0f}")

alarm(0.3)
alarm(0.025)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
line 0.3: 10 rings, 5 for nothing; 13.3 dangers missed; cost 542
line 0.025: 60 rings, 50 for nothing; 8.3 dangers missed; cost 392
~~~
</details>

The high line rings little, and half of its rings are for a danger. The formula's line is wrong far more often, 50 rings for nothing in 60, and it costs
less: 392 against 542. For this alarm to ring for nothing is no defect. It is what a cheap ring against a costly harm looks like.
<!-- #endregion -->

**(a)** Predict, then run `alarm(0.01)`. It misses less. Is it better?

**(b)** `alarm(____, harm=200)` is for someone who has seen a danger do five times more harm: 200, and not 40. Complete it with the formula's line. How
many of its rings are for nothing?

**(c)** Now the harm is 40 again, and the line stays at that of (b). Run it. What does the past cost?

```python
# (a) Predict first. Then uncomment the line and run it.
# alarm(0.01)

# (b) Complete the line, then uncomment it.
# alarm(____, harm=200)

# (c) The line of (b), and a harm of 40 again.
# alarm(____)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
alarm(0.01)
alarm(0.005, harm=200)
alarm(0.005)
~~~

~~~text
line 0.01: 300 rings, 285 for nothing; 3.5 dangers missed; cost 440
line 0.005: 700 rings, 682 for nothing; 0.3 dangers missed; cost 760
line 0.005: 700 rings, 682 for nothing; 0.3 dangers missed; cost 712
~~~

**(a)** No. It misses 3.5 dangers and not 8.3, but it costs 440, against 392 at the formula's line. The 240 rings that it adds cost 240. They prevent
$240 \cdot 0.02 = 4.8$ dangers, a harm of $4.8 \cdot 40 = 192$.

**(b)** The line is $\frac{1}{200} = 0.005$, and 682 of the 700 rings are for nothing. For a harm of 200, this is the right line: with these noises, no other
costs less.

**(c)** It costs 712 in place of 392. Nothing in the alarm is broken. It is an alarm that was right, in a world that has changed.
</details>

From outside, one sees only an alarm that rings at almost everything. That does not tell whether it is badly made, or was set where the harm was greater.
<!-- #endregion -->

## Your Turn

These two exercises are independent. Exercise 2 uses the given cell of Exercise 1, and nothing that you write there.

### Exercise 1: Before anything happens: 20 hearts

The recordings are the
[Non-EEG Dataset for Assessment of Neurological Status](https://doi.org/10.13026/C26Q2Z), version 1.0.0, by Birjandtalab and others (2016), on PhysioNet, under the
[Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The people are 20 healthy volunteers, and a sensor recorded
their heart rate, one value a second. You compute only medians and counts over the 20.

All of them went through the same stages, in this order. Each **rise** is the median heart rate of a stage minus the median of the last rest
before it, in beats a minute, so each person is compared with their own rest.

| Name | What happens |
|:-----|:-------------------------|
| `"walk"` | standing, walking and a slow run: here all of it is "the walk" |
| `"quiet"` | the last 40 seconds of the rest that follows the walk, compared with the whole of that same rest: a control |
| `"told"` | 40 seconds in which the instructions of the sums are read |
| `"sums"` | counting backward by sevens, aloud, and then naming colors, with a buzzer at each error |
| `"wait"` | after another rest: the minute after hearing that a clip of a horror film will come |
| `"film"` | the clip, about five minutes; in 2 people the recording's next mark comes only after nine minutes, and `"film"` holds it all |

The next cell is given. It downloads the archive and computes the rises. You do not need to follow how it reads the files. It defines three
functions: `show(name)` for this exercise, and `watch(line)` and `after(seconds)` for Exercise 2.

```python
URL = "https://physionet.org/content/noneeg/get-zip/1.0.0/"    # 3.9 MB
path = Path("/tmp/l19_stress.zip")
if not path.exists():
    urllib.request.urlretrieve(URL, path)
folder = zipfile.ZipFile(path)

def read(name):
    """One file of the archive, whatever folder it is in."""
    full = [f for f in folder.namelist() if f.endswith("/" + name)]
    return folder.read(full[0])

def starts(person):
    """The second at which each stage starts, from the file of marks."""
    raw = read(f"Subject{person}_AccTempEDA.atr")
    words = np.frombuffer(raw, "<u2").tolist()
    time, i, found = 0, 0, []
    while words[i] > 0:
        kind, size = words[i] // 1024, words[i] % 1024
        if kind == 59:      # a long wait, written in the next two words
            time += 65536 * words[i + 1] + words[i + 2]
            i += 2
        elif kind == 63:    # the name of a stage
            found.append(time // 8)
            i += (size + 1) // 2
        else:
            time += size
        i += 1
    return found

def heart(person):
    """The heart rate, one value a second."""
    head = read(f"Subject{person}_SpO2HR.hea").decode()
    gain, base = re.search(r"([\d.]+)\((-?\d+)\)/bpm", head).groups()
    raw = np.frombuffer(read(f"Subject{person}_SpO2HR.dat"), "<i2")[1::2]
    return np.round((raw - float(base)) / float(gain))

names = ["walk", "after", "told", "sums", "wait", "film", "quiet"]
rise = {name: [] for name in names}
for person in range(1, 21):
    rate, s = heart(person), starts(person)
    rest = [np.median(rate[s[k]:s[k + 1]]) for k in (0, 2, 5)]
    rise["walk"].append(np.median(rate[s[1]:s[2]]) - rest[0])
    rise["after"].append(rate[s[2]:s[2] + 120] - rest[0])    # second by second
    rise["told"].append(np.median(rate[s[3]:s[4]]) - rest[1])
    rise["sums"].append(np.median(rate[s[4]:s[5]]) - rest[1])
    rise["quiet"].append(np.median(rate[s[3] - 40:s[3]]) - rest[1])
    rise["wait"].append(np.median(rate[s[6]:s[6] + 60]) - rest[2])
    rise["film"].append(np.median(rate[s[6] + 60:s[7]]) - rest[2])

def show(name):
    """The rises of one stage, over the 20 people."""
    r = np.array(rise[name])
    print(f"{name}: median {np.median(r):+.1f}, {r.min():+.1f} to {r.max():+.1f};",
          f"up in {sum(r > 0)}, by 10 or more in {sum(r >= 10)}")

def watch(line):
    """In how many of the 20 people the watch rings, stage by stage."""
    for name in ["walk", "told", "sums", "wait", "film"]:
        print(f"{name} {sum(np.array(rise[name]) >= line)}", end="  ")
    print()

def after(seconds):
    """The median rise in the 30 seconds that start so long after the walk."""
    part = np.array(rise["after"])[:, seconds:seconds + 30]
    print(f"{seconds} s after the walk: {np.median(np.median(part, axis=1)):+.1f}")

show("walk")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
walk: median +22.8, +8.0 to +35.0; up in 20, by 10 or more in 19
~~~
</details>

Read it so: in the median person the heart rate on the walk was 22.8 beats a minute over the rest. The smallest rise was +8.0, and the largest +35.0. It
rose in all 20, and by 10 or more in 19.
<!-- #endregion -->

**(a)** Run `show(name)` for each of the six names. Which stage raises the heart rate most? In how many people by 10 or more?

**(b)** Compare "told" and "wait" with "film". What do the first two have in common? What does "quiet" add?

**(c)** Everybody had the stages in the same order. What can this study not tell for that reason?

**(d)** Judge each claim, and rewrite it if it is too strong. (1) "In most of these people the heart rate rose before the sums." (2) "Waiting is always
worse than the thing itself."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
show("walk")
show("told")
show("sums")
show("wait")
show("film")
show("quiet")
~~~

~~~text
walk: median +22.8, +8.0 to +35.0; up in 20, by 10 or more in 19
told: median +10.8, -3.0 to +31.0; up in 19, by 10 or more in 11
sums: median +7.0, -1.0 to +43.0; up in 16, by 10 or more in 7
wait: median +8.0, -5.0 to +30.0; up in 14, by 10 or more in 9
film: median +0.0, -6.0 to +7.0; up in 9, by 10 or more in 0
quiet: median -0.5, -5.0 to +5.0; up in 5, by 10 or more in 0
~~~

**(a)** The walk, with a median rise of +22.8, and by 10 or more in 19 of the 20. It is not first in everything: the largest single rise, +43.0, came in
the sums.

**(b)** Both come before the thing. Nobody has counted yet, and no film has started, and the median rise is +10.8 and +8.0; during the film it is +0.0.
An answer to something that may come is anxiety's kind of answer. "Quiet" also lasts 40 seconds, like "told", and its median is $-0.5$: 40 seconds alone do
not do it.

**(c)** Whether the order counts. The film came last, and by then people may be used to the room and to the sensor. To find out, some of the people would
need the film first.

**(d)**

1. **Fits the evidence.** It rose in 19 of the 20 while the instructions were read. The claim is about these people, and about their hearts.
2. **Too strong.** "In these 20 people the wait raised the heart rate more, in the median, than the clip" fits. "Always" does not: one person rose by
   43 in the sums, and nobody rose by more than 31 while told of them. And "worse" is a feeling, and a heart rate is not a feeling.
</details>
<!-- #endregion -->

### Exercise 2: The watch that knows how you feel

The data are the same. An invented watch rings when the heart rate is `line` or more over the person's rest, and then says "you are anxious". It should
find "told", "sums" and "wait". The function `watch(line)` counts the people, of 20, for whom it rings in each stage, taking the stage's median rise.

**(a)** Run `watch(10)`. Does a ring tell worry from walking? Compute the ratio of Lesson 4: the share for whom it rings in "told", over the share for whom it rings
in "walk".

**(b)** Complete `watch(____)` with the least whole line at which it never rings for walking. What does it still find?

**(c)** What would you add to the watch? What would still fool it?

**(d)** Run `after(0)`, `after(30)`, `after(60)` and `after(90)`. Each gives the median rise in the 30 seconds that start so long after the end of the
walk, against the rest before the walk. (The cell keeps 120 seconds.) When is the heart back near its rest?

**(e)** Judge each claim, and rewrite it if it is too strong. (1) "The watch detects anxiety." (2) "Without a ring, the person is calm."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
watch(10)
print(f"ratio {(11 / 20) / (19 / 20):.2f}")
watch(36)
after(0)
after(30)
after(60)
after(90)
~~~

~~~text
walk 19  told 11  sums 7  wait 9  film 0
ratio 0.58
walk 0  told 0  sums 1  wait 0  film 0
0 s after the walk: +14.0
30 s after the walk: +3.0
60 s after the walk: +0.5
90 s after the walk: -1.0
~~~

**(a)** No. It rings for 19 people on the walk and for 11 while told of the sums. The ratio is 0.58, under 1: between these two, a ring speaks for walking.

**(b)** 36, because the largest rise on the walk was +35.0. The watch no longer rings for walking, and it has almost nothing left to find: one person in the
sums, and nobody in "told" or in "wait".

**(c)** A sensor of movement, so that it does not ring while the person walks. Joy, coffee or a fever would still fool it: they can raise the heart rate of a
person who sits still.

**(d)** The four medians are +14.0, +3.0, +0.5, $-1.0$. The heart is back near its rest within about a minute. For a moment after the walk, then, even a watch with
a sensor of movement would be fooled.

**(e)**

1. **Too strong.** "In people who were not walking, it rang more often before a test than during a film" fits: at a line of 10, for 11 against 0. The watch
   detects a rise of the heart rate, and at that line walking gives more rings than any other stage.
2. **Not supported.** At a line of 10 it is silent for 9 of the 20 people told of the sums, and nobody asked how they felt.
</details>

To go from the heart to the feeling is a reverse inference, as in Lesson 4. One has to ask what else gives the same ring.
<!-- #endregion -->

## Summary

- In the model, safe visits to one place left the fear in the other places almost as it was. One or more visits to each place brought all of them down.
- With the usual dose every day, the effect faded while the push grew. When the drug was gone the push was still there, and after a break the usual dose
  acted in full again.
- A good alarm can ring mostly for nothing, if a ring is cheap and the harm is great. A line that was right for a greater harm costs too much when the
  harm is small again.
- In 20 people the heart rate rose while they were told of the sums, and in the wait for a film, before anything had happened.
- It rose more on a walk. A rise does not tell its cause, and no rise does not tell that a person is calm.
- To practice by hand, go to the [exercise page](l19_exercises_stress_anxiety_trauma_dissociation.qmd). Lesson 21 opens the next unit, on neurological
  diseases, with epilepsy.
