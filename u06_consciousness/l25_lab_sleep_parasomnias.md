---
title: "Lab: Sleep and Parasomnias: Stages of a Night, and a Brain Half Awake"
unit: "VI"
lesson: 25
type: lab
tags: [sleep, deep-sleep, rem-sleep, parasomnia, likelihood-ratio, hypnogram, physionet]
difficulty: introductory
duration: "60 mins"
---

# Lab: Sleep and Parasomnias: Stages of a Night, and a Brain Half Awake

**Goal:** follow the pressure to sleep through a day and a night; find which parts of a brain are awake in a state; weigh a night in the laboratory in
which nothing happens; and then test the first model on 153 real nights. This lab goes with the concept page
[Sleep and Parasomnias: Stages of a Night, and a Brain Half Awake](l25_concept_sleep_parasomnias.qmd), which has the sources of what is said there
about people and sleep.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked runs and question (a) of Steps 1, 2 and 3 go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u06_consciousness/l25_lab_sleep_parasomnias.ipynb)

## Setup

- **What is real here.** Steps 1 and 2 are invented models: we chose their numbers. Step 3 uses counts that studies published, and an invented
  suspicion. The nights of Exercise 1 are real recordings.
- **One cell downloads.** The given cell of Exercise 1, in *Your Turn*, downloads 153 small files, 678 kB together. Colab has everything that this lab
  imports.
- **What this lab is not.** Nothing here diagnoses anyone or advises anyone about their sleep.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of
[Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-people). **Fits the evidence:** the claim says no more than the evidence
shows. **Too strong:** the evidence supports a weaker version of the claim itself, with the same subject and direction, and a smaller size, a narrower
condition or a "can". **Not supported:** the evidence goes against it, or there is none, and no such version is left. If a claim is too strong,
rewrite it so that it fits.

The next cell has the imports, and the first three hours of a day in the model of
[the concept page](l25_concept_sleep_parasomnias.qmd#c2-pressure). The pressure to sleep, `p`, is a percent of its top. It is 5 in the morning, and
each hour awake closes a tenth of the gap that is left to 100.

```python
import re
import urllib.request
from pathlib import Path

UP, DOWN = 0.1, 0.3   # each hour: the share of the gap the waking closes,
                      # the share of the pressure the sleep takes away
p = 5.0
for hour in range(3):
    p = p + UP * (100 - p)
print(f"the pressure after 3 hours awake: {p:.1f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
the pressure after 3 hours awake: 30.7
~~~
</details>

Three hours awake take the pressure from 5 to 30.7 percent of its top. The first hour closes a tenth of a gap of 95; each later hour finds a smaller gap.
<!-- #endregion -->

## Step 1: The pressure of a day

The model has two rules. Each hour awake closes the share $a = 0.1$ of the gap to 100: $P_{\text{next}} = P + a(100 - P)$. Each hour asleep takes away the
share $b = 0.3$ of the pressure that is there: $P_{\text{next}} = (1 - b)P$. The deep sleep that an hour of sleep buys, in minutes, is the pressure that
the hour takes away, $bP$. In the code, `awake` and `asleep` give the pressure after some hours, and `deep` gives the minutes of deep sleep, one number for
each hour of sleep.

The run follows one day: 16 hours awake from a morning pressure of 5, and then 8 hours of sleep. Before you look, decide which hour of the night has the
most deep sleep.

```python
def awake(p, hours=1):
    """The pressure after that many hours awake, in percent of its top."""
    for _ in range(hours):
        p = p + UP * (100 - p)
    return p

def asleep(p, hours=1):
    """The pressure after that many hours of sleep."""
    for _ in range(hours):
        p = p - DOWN * p
    return p

def deep(p, hours=8):
    """The deep sleep each hour of sleep buys, in minutes: what it takes away."""
    minutes = []
    for _ in range(hours):
        minutes.append(DOWN * p)
        p = asleep(p)
    return minutes

day = awake(5.0, 16)
print(f"awake 16 hours: {day:.1f}; asleep 8 hours: {asleep(day, 8):.1f}")
print("deep minutes, hour by hour:", " ".join(f"{m:.1f}" for m in deep(day)))
print(f"the night's deep sleep: {sum(deep(day)):.1f} minutes")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
awake 16 hours: 82.4; asleep 8 hours: 4.7
deep minutes, hour by hour: 24.7 17.3 12.1 8.5 5.9 4.2 2.9 2.0
the night's deep sleep: 77.6 minutes
~~~
</details>

The day builds the pressure up to 82.4, and the night takes it down to 4.7, close to where the morning began. The first hour of sleep buys 24.7 minutes of
deep sleep and the last one 2.0. Nothing in the model says "deep sleep comes early": it follows from taking away a share of a pressure that is highest at
bedtime. The night's 77.6 minutes are the pressure that it works off. (Subtract the two printed pressures and you get 77.7, because each was rounded.)
<!-- #endregion -->

**(a)** Look at the pressure after 4, 12 and 16 hours awake, from 5 in the morning. How many points do the first four hours add, and how many the last four?
Predict, then run.

```python
# (a) Predict first. Then uncomment and run.
# for hours in (4, 12, 16):
#     print(f"{hours} hours awake: {awake(5.0, hours):.1f}")
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
for hours in (4, 12, 16):
    print(f"{hours} hours awake: {awake(5.0, hours):.1f}")
~~~

~~~text
4 hours awake: 37.7
12 hours awake: 73.2
16 hours awake: 82.4
~~~

The first four hours add 32.7 points, from 5 to 37.7. The last four add 9.2, from 73.2 to 82.4. The share is the same in every hour, and the gap that it is
taken from has shrunk.
</details>
<!-- #endregion -->

**(b)** Complete the line with the fewest whole hours awake at which the first hour of sleep buys 26 minutes of deep sleep or more.

**(c)** Judge: "Stay awake twice as long and you build twice the pressure." Use 8 hours and 16.

```python
# (b) Complete the blank, then uncomment.
# print(f"{deep(awake(5.0, ____))[0]:.1f}")

# (c) Uncomment and run.
# print(f"8 hours: {awake(5.0, 8):.1f}, 16 hours: {awake(5.0, 16):.1f}")
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
for hours in (18, 19):
    first = deep(awake(5.0, hours))[0]
    print(f"{hours} hours awake: first hour {first:.1f} minutes")
short, long = awake(5.0, 8), awake(5.0, 16)
print(f"8 hours: {short:.1f}, 16 hours: {long:.1f}, {long / short:.2f} times")
~~~

~~~text
18 hours awake: first hour 25.7 minutes
19 hours awake: first hour 26.2 minutes
8 hours: 59.1, 16 hours: 82.4, 1.39 times
~~~

**(b)** 19 hours. The lesson's day of 16 hours gave 24.7 minutes, so three more hours awake buy less than two minutes more in the first hour of sleep.

**(c)** **Too strong.** "Stay awake longer and you build more pressure" fits the model. After 16 hours the pressure is 82.4, against 59.1 after 8: 1.39 times
as much, not twice. Each hour closes a share of the gap that is left, so each hour adds less than the one before it.
</details>
<!-- #endregion -->

## Step 2: Which part is awake

In this second invented model, [the parts model](l25_concept_sleep_parasomnias.qmd#c4-parts), a state is four numbers from 0 to 100, one for each part:

- `move`, how strongly movement is driven;
- `brake`, how strongly movement is held back, as in the atonia of REM sleep;
- `story`, how much of an experience there is at that moment, whether or not it is recalled in the morning;
- `check`, how well the person takes in the room.

One line, at 50, decides three verdicts. The person **acts** if `move` reaches the line and `brake` does not, **tells** (has an experience to tell) if
`story` reaches it, and **knows** the room if `check` does. The function `shows` gives the three verdicts in that order. The function `mean` puts `move`,
`story` and `check` on one scale of "how awake". The run prints six states. Watch the rows whose means are equal or close.

```python
LINE = 50
STATES = {
    "awake":            {"move": 90, "brake": 0, "story": 90, "check": 90},
    "deep sleep":       {"move": 10, "brake": 0, "story": 20, "check": 10},
    "REM sleep":        {"move": 85, "brake": 100, "story": 80, "check": 30},
    "arousal disorder": {"move": 80, "brake": 0, "story": 60, "check": 20},
    "dream enactment":  {"move": 85, "brake": 20, "story": 80, "check": 30},
    "sleep paralysis":  {"move": 70, "brake": 100, "story": 90, "check": 90},
}

def shows(state):
    """Acts; has an experience to tell; knows the room."""
    return (state["move"] >= LINE and state["brake"] < LINE,
            state["story"] >= LINE, state["check"] >= LINE)

def mean(state):
    """How awake the three parts are, on average. The brake is not one of them."""
    return (state["move"] + state["story"] + state["check"]) / 3

for name, state in STATES.items():
    acts, tells, knows = shows(state)
    print(f"{name:17s} mean {mean(state):5.1f}  acts {acts!s:5s} "
          f"tells {tells!s:5s} knows {knows}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
awake             mean  90.0  acts True  tells True  knows True
deep sleep        mean  13.3  acts False tells False knows False
REM sleep         mean  65.0  acts False tells True  knows False
arousal disorder  mean  53.3  acts True  tells True  knows False
dream enactment   mean  65.0  acts True  tells True  knows False
sleep paralysis   mean  83.3  acts False tells True  knows True
~~~
</details>

REM sleep and dream enactment have the same mean, 65.0, and in one of them the person acts. In sleep paralysis the mean is 83.3, the highest apart from `awake`,
and the person cannot act. One number for "how awake" does not name a state: which parts are over the line does.
<!-- #endregion -->

**(a)** An invented case: a boy sits up in bed and pulls at the blanket. He answers no one, and, woken at once, he has nothing to tell. Write him as a state
of your own and run `shows`. Which three verdicts must your numbers give?

```python
# (a) Decide the three verdicts first. Then fill the four blanks and uncomment.
# boy = {"move": ____, "brake": ____, "story": ____, "check": ____}
# print(shows(boy))
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
boy = {"move": 80, "brake": 0, "story": 20, "check": 10}
print(shows(boy))
~~~

~~~text
(True, False, False)
~~~

Acts yes, tells no, knows no. Your numbers can differ from these, which are those of `"deep sleep"` with the `move` of `"arousal disorder"`. What they need is
`move` at 50 or over and the other three under 50.
</details>
<!-- #endregion -->

**(b)** Change one number of `"REM sleep"` so that the person acts. Which one, and to what? The `|` makes a copy of the state with that number replaced.

**(c)** Judge, with the means: "A sleepwalker (the `arousal disorder` row) walked and talked, so he was more awake than a man lying still in REM sleep."

```python
# (b) Complete the two blanks, then uncomment.
# changed = STATES["REM sleep"] | {"____": ____}
# print(shows(changed))

# (c) Uncomment and run.
# print(f"{mean(STATES['arousal disorder']):.1f}, {mean(STATES['REM sleep']):.1f}")
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
for brake in (50, 49, 20):
    changed = STATES["REM sleep"] | {"brake": brake}
    print(f"brake {brake}: {shows(changed)}")
print(f"{mean(STATES['arousal disorder']):.1f}, {mean(STATES['REM sleep']):.1f}")
~~~

~~~text
brake 50: (False, True, False)
brake 49: (True, True, False)
brake 20: (True, True, False)
53.3, 65.0
~~~

**(b)** The brake, to any number under 50. The drive to move is already over the line in REM sleep, and `story` and `check` have no part in acting. With the
brake at 20 the state is the row `dream enactment`, number for number.

**(c)** **Not supported.** The means go against it: 53.3 for him, and 65 for the man in REM sleep. He acted because his `move` was over the line and no brake
held him, and the brake is in neither mean.
</details>
<!-- #endregion -->

## Step 3: A night that records nothing

A man is suspected of sleepwalking, and he spends a night in the sleep laboratory. The suspicion, 60%, is invented; the counts are published, and
[the concept page](l25_concept_sleep_parasomnias.qmd#c5-night) has their sources. Of 124 people who sleepwalk, 48% had an episode on an ordinary night in the
laboratory, and 63% after a night kept awake. Of 10 control sleepers woken by sounds, none had one. With no false alarm among 10, we do not take the
share of false alarms as zero. We use the rule of [Lesson 16](../u04_emotion_behavior/l16_concept_social_cognition_empathy_creativity.qmd#c2-own), $\frac{0 + 1}{10 + 2}$.

The function `after` turns a probability into odds, multiplies them by the ratio of the result, and turns them back into a probability. The ratio of an
episode is $\frac{s}{f}$, with $s$ the share of the people who sleepwalk who have one and $f$ the share of the others. The ratio of a quiet night is
$\frac{1 - s}{1 - f}$. Before you look, decide which result will move the suspicion further from 60%.

```python
def after(p, ratio):
    """The probability after a result with that ratio, through the odds."""
    odds = p / (1 - p) * ratio
    return odds / (1 + odds)

suspected = 0.6                       # invented: the suspicion after the history
false_alarm = (0 + 1) / (10 + 2)   # no episode in 10 controls (Lesson 16)
seen = 0.63 / false_alarm             # an episode, after a night kept awake
quiet = (1 - 0.63) / (1 - false_alarm)
quiet_base = (1 - 0.48) / (1 - false_alarm)

print(f"an episode: ratio {seen:.2f}, {after(suspected, seen):.1%}")
print(f"a quiet night: ratio {quiet:.2f}, {after(suspected, quiet):.1%}")
print(f"quiet, no deprivation: ratio {quiet_base:.2f}, "
      f"{after(suspected, quiet_base):.1%}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
an episode: ratio 7.56, 91.9%
a quiet night: ratio 0.40, 37.7%
quiet, no deprivation: ratio 0.57, 46.0%
~~~
</details>

An episode moves the suspicion further, from 60% to 91.9%. A quiet night after a night kept awake takes it down to 37.7%, which is far from zero. With no night kept
awake before it, a quiet night says less still and leaves 46.0%, because fewer of the people who sleepwalk have an episode then, 48% against 63%. Take these
as rough sizes: the share of false alarms rests on 10 people, and another series would give other shares.
<!-- #endregion -->

**(a)** For another person the suspicion is 0.4. What does a quiet night after a night kept awake leave, and what does an episode? Predict, then run.

```python
# (a) Predict first. Then uncomment and run.
# print(f"quiet {after(0.4, quiet):.1%}, an episode {after(0.4, seen):.1%}")
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
print(f"quiet {after(0.4, quiet):.1%}, an episode {after(0.4, seen):.1%}")
~~~

~~~text
quiet 21.2%, an episode 83.4%
~~~

The ratios are the same as before, and the answers are not: what a night leaves depends on the suspicion it started from.
</details>
<!-- #endregion -->

**(b)** Complete the line with the largest suspicion, to two decimals, that a quiet night after a night kept awake leaves at 10% or less.

**(c)** Judge, with (a): "Nothing happened in the laboratory, so he does not sleepwalk."

```python
# (b) Complete the blank, then uncomment.
# print(f"{after(____, quiet):.1%}")
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
for p in (0.21, 0.22):
    print(f"suspicion {p}: {after(p, quiet):.1%}")
~~~

~~~text
suspicion 0.21: 9.7%
suspicion 0.22: 10.2%
~~~

**(b)** 0.21. A quiet night brings the probability down to 10% or less only when the suspicion was weak before it.

**(c)** **Too strong.** "It is less likely now that he sleepwalks" fits. A quiet night leaves 21.2% of a suspicion of 0.4. Many people who sleepwalk have a
quiet night in the laboratory too.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: The nights, third by third and age by age

The model of Step 1 puts most of the deep sleep early. Do real nights? The data are the hypnograms of the sleep cassette study in the
[Sleep-EDF Database Expanded 1.0.0](https://doi.org/10.13026/C2X676) (Kemp and others, on PhysioNet), under the
[Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).

- **The sleepers:** healthy people from 25 to 101 years old, recorded at home, who took no sleep medicine. The 153 files are nights, not people: one sleeper
  can give two.
- **A hypnogram** is the scored night: one stage for every half minute. The files hold the stages and no signal, and the header of each gives the age. The stages are
  those of a manual of 1968, which divides deep sleep in two, 3 and 4; the cell reads both as deep sleep.

The given cell downloads the files the first time that it runs. Then `night(name)` gives an age and a list, the kind of each half minute (`"light"`, `"deep"`,
`"REM"` or `"awake"`; `"other"` if it was not scored as one of these). The list starts at the first sleep and covers 8 hours, as long as the model's night.
`thirds(epochs, kind)` gives the minutes of one kind in each third of those 8 hours. The list `nights` has all the nights, each as `(age, epochs)`.

```python
BASE = ("https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/"
        "sleep-cassette/")
INDEX = ("https://physionet-open.s3.amazonaws.com/"
         "?prefix=sleep-edfx/1.0.0/sleep-cassette/&max-keys=1000")
KIND = {"1": "light", "2": "light", "3": "deep", "4": "deep",
        "R": "REM", "W": "awake"}
HOURS = 8
folder = Path("/tmp/sleep_edfx")
folder.mkdir(exist_ok=True)

fetch = lambda url: urllib.request.urlopen(url, timeout=60).read()
names = [k.split("/")[-1] for k in re.findall(r"<Key>([^<]*)</Key>",
         fetch(INDEX).decode()) if k.endswith("Hypnogram.edf")]
for name in names:
    if not (folder / name).exists():
        (folder / name).write_bytes(fetch(BASE + name))

def night(name):
    """The age, and the kind of each half minute from the first sleep on."""
    raw = (folder / name).read_bytes()
    age = int(re.search(rb"_(\d+)yr", raw[:300]).group(1))
    epochs = []
    for _, length, stage in re.findall(
            rb"\+(\d+)\x15(\d+)\x14Sleep stage ([^\x14]*)\x14", raw):
        epochs += [KIND.get(stage.decode(), "other")] * (int(length) // 30)
    first = next(i for i, k in enumerate(epochs) if k in ("light", "deep", "REM"))
    return age, epochs[first:first + HOURS * 120]

def thirds(epochs, kind):
    """The minutes of that kind in each third of the night."""
    cut = len(epochs) / 3
    return [sum(0.5 for i, k in enumerate(epochs)
                if k == kind and part * cut <= i < (part + 1) * cut)
            for part in range(3)]

nights = [night(name) for name in names]
age, epochs = nights[0]
print(f"{len(nights)} nights, the first of a person of {age}")
print("deep minutes by third:", thirds(epochs, "deep"))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
153 nights, the first of a person of 33
deep minutes by third: [86.5, 23.5, 0]
~~~
</details>

In this one night, 86.5 minutes of deep sleep come in the first third, 23.5 in the second and none in the last. It is a steep night, as in the model. One
night cannot say what nights are like, so now use them all.
<!-- #endregion -->

**(a)** Total `thirds` over the 153 nights for REM sleep. What percent of the REM minutes is in each third?

**(b)** Do the same for deep sleep in the nights of sleepers of 34 years and under. In the model, 64.5% of the deep sleep is in the first third (its third hour
is split at 2 h 40 min, its minutes spread evenly). Against all the nights, which have 55.6% there, the model is 8.9 points too steep
([the concept page](l25_concept_sleep_parasomnias.qmd#c2-nights)). How far is it from the nights of the young?

**(c)** Count the nights with more deep sleep in the first third than in the last, those with less, and those with as much. Then count the same for REM sleep.

**(d)** Find the median minutes of deep sleep in the nights of sleepers of 34 and under, and in those of sleepers of 65 and over (`np.median`, after
`import numpy as np`). How many nights have no deep sleep at all? What is the median age in those nights, and the youngest?

**(e)** Judge each claim:

1. "In every night more deep sleep comes early than late."
2. "The model is wrong, since the nights give 55.6%."
3. "A night with no deep sleep shows a sleep disorder."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
import numpy as np

def shares(kind, group):
    """The percent of the group's minutes of that kind in each third."""
    parts = [thirds(epochs, kind) for age, epochs in group]
    totals = [sum(part[i] for part in parts) for i in range(3)]
    return " ".join(f"{100 * t / sum(totals):.1f}%" for t in totals)

def ends(kind):
    """Nights with more of it in the first third than in the last, less, as much."""
    parts = [thirds(epochs, kind) for age, epochs in nights]
    return (len([a for a, b, c in parts if a > c]),
            len([a for a, b, c in parts if a < c]),
            len([a for a, b, c in parts if a == c]))

def minutes(group):
    """The deep minutes of each night of the group."""
    return [sum(thirds(epochs, "deep")) for age, epochs in group]

young = [n for n in nights if n[0] <= 34]
old = [n for n in nights if n[0] >= 65]
none = [age for age, epochs in nights if sum(thirds(epochs, "deep")) == 0]

print("(a) REM sleep by third:", shares("REM", nights))
print(f"(b) deep sleep by third, {len(young)} young nights:", shares("deep", young))
print("(c) more early, more late, as much: deep", ends("deep"), "REM", ends("REM"))
print(f"(d) median deep minutes: young {np.median(minutes(young)):.1f},",
      f"old {np.median(minutes(old)):.1f}")
print(f"    no deep sleep: {len(none)} nights, median age {np.median(none):.0f},",
      f"youngest {min(none)}")
parts = [thirds(epochs, "deep") for age, epochs in young]
print("(e) young nights with more early:", len([a for a, b, c in parts if a > c]))
~~~

~~~text
(a) REM sleep by third: 19.4% 39.4% 41.2%
(b) deep sleep by third, 39 young nights: 61.3% 27.2% 11.5%
(c) more early, more late, as much: deep (102, 28, 23) REM (36, 112, 5)
(d) median deep minutes: young 64.5, old 14.0
    no deep sleep: 19 nights, median age 88, youngest 51
(e) young nights with more early: 36
~~~

**(a)** 19.4%, 39.4% and 41.2%. REM sleep goes the other way: the first third has the least of it.

**(b)** 61.3% in the 39 nights of the young, so the model is 3.2 points too steep for them. It is closer to the young than to all the nights.

**(c)** Deep sleep: more early in 102 nights, more late in 28, and as much in 23, of which 19 have none at all. REM sleep: more early in 36 nights, more late in
112, and as much in 5.

**(d)** 64.5 minutes in the nights of the young, against 14 in those of the old. In 19 nights there is no deep sleep; their median age is 88, and the youngest
sleeper among them is 51.

**(e)**

1. **Too strong.** "In most nights" fits: 102 of the 153, and 36 of the 39 nights of the young.
2. **Too strong.** "The model is too steep" fits. The direction holds, and so does the order of the thirds: in the nights, as in the model, the first third has
   the most deep sleep and the last the least.
3. **Not supported.** The 19 nights are of people recorded as healthy, all of them 51 or older, and older people may have no deep sleep
   ([the concept page](l25_concept_sleep_parasomnias.qmd#c1-stages)).
</details>
<!-- #endregion -->

## Summary

- In the pressure model, an hour awake closes a share of the gap and an hour asleep takes away a share of the pressure. So the pressure rises more and more
  slowly, and the first hour of sleep has the most deep sleep.
- In the parts model, a state is a pattern over four parts. REM sleep and dream enactment have the same mean, and one switch, the brake, separates them.
- A quiet night in the laboratory lowers a suspicion and does not end it: from 60% it left 37.7%, and 46.0% with no night kept awake before it.
- In 153 real nights, deep sleep sits mostly early and REM sleep mostly later. The model is too steep, less so for the young. In 19 nights of healthy sleepers
  there was no deep sleep.
- Next, Lesson 26: coma and the disorders of consciousness.
