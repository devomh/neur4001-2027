---
title: "Lab: Amnesia and Confabulation: Which Memories Are Lost, and Which Are Wrong"
unit: "III"
lesson: 10
type: lab
tags: [amnesia, retrograde, anterograde, temporal gradient, consolidation, confabulation, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Amnesia and Confabulation: Which Memories Are Lost, and Which Are Wrong

**Goal:** measure which memories an amnesia takes and from which time, stop the fast store of a small model of memory and see which
events it loses, and make another model say yes, "seen in this run", to pictures of an earlier run. This lab goes with the concept page
[Amnesia and Confabulation: Which Memories Are Lost, and Which Are Wrong](l10_concept_amnesia_confabulation.qmd), which has the sources
of what is said there about real people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Step 2 go with the class; Steps 1 and 3 and the two exercises of *Your Turn* are for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u03_memory_language/l10_lab_amnesia_confabulation.ipynb)

## Setup

- **Nothing downloads.** The lab uses NumPy, which Colab has.
- **The people in this lab are invented,** except in Exercise 1 of *Your Turn*, whose counts are published.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell imports NumPy and prints one **loss**: the score of healthy people of the same age minus the score of the person, in
points. Here healthy people answer 70% of the questions right, and the person 45%.

```python
import numpy as np

print("a loss of", 70 - 45, "points")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
a loss of 25 points
~~~
</details>

The person is 25 points below healthy people. A score of 45% alone would not say that: healthy people do not reach 100% either.
<!-- #endregion -->

## Step 1: Before or after?

Nora is an invented person. She was injured 12 years ago, and today she answers questions on public events of six periods, from 5 to 40
years ago. Healthy people of her age take the same test. `compare` prints one line for each period: on which side of the damage it lies,
and her loss. Before you run it, predict: which periods lie after the damage?

```python
def compare(years_ago, healthy, person, damage):
    """The loss in each period, and on which side of the damage it lies."""
    for ago, h, p in zip(years_ago, healthy, person):
        side = "after" if ago < damage else "before"
        print(f"{ago:2} years ago, {side:6} the damage: {h} - {p} = {h - p:2}")

ago = [5, 10, 15, 20, 30, 40]
compare(ago, [82, 78, 74, 70, 66, 62], [12, 14, 38, 60, 64, 62], damage=12)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
 5 years ago, after  the damage: 82 - 12 = 70
10 years ago, after  the damage: 78 - 14 = 64
15 years ago, before the damage: 74 - 38 = 36
20 years ago, before the damage: 70 - 60 = 10
30 years ago, before the damage: 66 - 64 =  2
40 years ago, before the damage: 62 - 62 =  0
~~~
</details>

In this lab a loss is **clear** if it is at least 20 points. Nora has a clear loss on both sides of the damage:

- **After it,** in both periods: anterograde amnesia. She lost events that happened when she was already injured.
- **Before it,** 15 years ago: retrograde amnesia. That period lies 3 years before the injury: this is the **extent** of
  her retrograde amnesia, counted from the injury and not from today. In the next period, 20 years ago, the loss is no longer clear.

Before the damage, the loss is larger for the recent periods than for the old ones: a temporal gradient. Look at her own scores as
well. They rise from 38 to 60 and 64, while those of healthy people fall. [Section 1 of the concept
page](l10_concept_amnesia_confabulation.qmd#c1-line) reads the same test.
<!-- #endregion -->

**Your part.** Two more invented people, Vera and Ivo, took a test with other periods. Vera was injured 8 years ago, and Ivo 1 year ago.
Complete the two lines, remove the `#` and run.

**(a)** Which amnesia has Vera, and with what extent before the injury?

**(b)** Which amnesia do Ivo's scores show? In which periods is his loss clear? What do they say of anterograde amnesia?

**(c)** Ivo's loss shrinks. Were his older memories kept better?

**(d)** Judge: "Vera's scores are higher for older events, so she has a temporal gradient."

```python
ago = [2, 6, 10, 14, 18, 22]
healthy = [88, 84, 76, 66, 54, 46]
vera = [20, 22, 75, 64, 53, 46]
ivo = [41, 42, 40, 42, 41, 40]

# Complete the blanks, then remove the #:
# compare(ago, healthy, vera, damage=____)
# compare(ago, healthy, ivo, damage=____)
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
print("Vera")
compare(ago, healthy, vera, damage=8)
print("Ivo")
compare(ago, healthy, ivo, damage=1)
~~~

~~~text
Vera
 2 years ago, after  the damage: 88 - 20 = 68
 6 years ago, after  the damage: 84 - 22 = 62
10 years ago, before the damage: 76 - 75 =  1
14 years ago, before the damage: 66 - 64 =  2
18 years ago, before the damage: 54 - 53 =  1
22 years ago, before the damage: 46 - 46 =  0
Ivo
 2 years ago, before the damage: 88 - 41 = 47
 6 years ago, before the damage: 84 - 42 = 42
10 years ago, before the damage: 76 - 40 = 36
14 years ago, before the damage: 66 - 42 = 24
18 years ago, before the damage: 54 - 41 = 13
22 years ago, before the damage: 46 - 40 =  6
~~~

**(a)** Vera's losses are 68, 62, 1, 2, 1 and 0. They are clear only after the injury: anterograde amnesia. Before it no loss is
clear, so there is no retrograde extent to report.

**(b)** Ivo's losses are 47, 42, 36, 24, 13 and 6. All six periods lie before his injury, so what they show is retrograde amnesia. The
loss is clear 2, 6, 10 and 14 years ago. They say nothing of anterograde amnesia, because no period lies after the injury.

**(c)** These scores do not show it. His own stay between 40 and 42 in every period. The loss shrinks because healthy people's scores
fall, from 88 to 46.

**(d)** Not supported. The jump in her scores is at the injury, between 6 and 10 years ago. A temporal gradient is about the periods
before the damage, and there her loss is 2 points at most.
</details>
<!-- #endregion -->

## Step 2: Stop the fast store

This is the model of two stores from Lesson 9, with invented numbers. One event happens at each step, from step -5 to step 4. A *step*
with a small letter is a step of the model. In the **fast store** an event starts at 80 and keeps half at each step. The **slow store**
gains, at each step, a quarter of what the fast one held. An event is **recalled** if at least 25 is left, in the two stores together.

Now the damage. At step 0 the fast store stops for good: its contents are lost, and later events are never stored in it. The slow store
still gains its share of that step first: in the code, the last line of the inner loop does that copying, at the end of the step before.
The event of step 0 comes too late to be stored.

Two functions do the work. `life` gives what is left of each event at step `test`, and `kept` gives the steps whose events are
recalled. These are the changes you can ask for:

- `stops`: the step of the damage; with `stops=None` there is none.
- `back`: the step at which the fast store works again; with `back=None` it never does.
- `erased=False`: the store is **blocked**, not emptied. While it is blocked it takes in no new event and cannot be read, but its
  contents are still there and are still copied to the slow store.
- `gains`: the part of the fast store that the slow one gains at each step.
- `test`: the step at which memory is tested.

Before you run it, predict: which events are recalled at step 4?

```python
def life(test=4, stops=0, back=None, erased=True, gains=0.25, first=-5):
    """What is left at step `test` of the event of each step."""
    left = {}
    for born in range(first, test + 1):
        fast, slow = 80, 0
        for step in range(born, test + 1):
            down = (stops is not None and step >= stops
                    and (back is None or step < back))
            if down and (erased or step == born):  # contents lost, or never stored
                fast = 0
            left[born] = slow if down else fast + slow  # a stopped store: not read
            fast, slow = fast / 2, slow + fast * gains
    return left

def kept(**change):
    """The steps whose events are still recalled: 25 or more is left."""
    return [born for born, left in life(**change).items() if left >= 25]

for born, left in life().items():
    print(f"event of step {born:2}: {left:5.2f} left")
print("recalled:", kept())
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
event of step -5: 38.75 left
event of step -4: 37.50 left
event of step -3: 35.00 left
event of step -2: 30.00 left
event of step -1: 20.00 left
event of step  0:  0.00 left
event of step  1:  0.00 left
event of step  2:  0.00 left
event of step  3:  0.00 left
event of step  4:  0.00 left
recalled: [-5, -4, -3, -2]
~~~
</details>

To see what the damage took, run the same model without it.
<!-- #endregion -->

```python
print("recalled without the damage:", kept(stops=None))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
recalled without the damage: [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]
~~~
</details>

One damage gives both amnesias. The events of steps 0 to 4 were never stored: that is the anterograde loss. The event of step -1 was
stored, but only 20 had been copied when the fast store was lost: that is the retrograde loss. The events of steps -5 to -2
had been copied enough, so this loss takes the most recent of the old events and spares the others. [Section 2 of the concept
page](l10_concept_amnesia_confabulation.qmd#c2-life) follows the same events.
<!-- #endregion -->

**Your part.** For each question, predict first. Then complete the line, remove the `#` and run.

**(a)** The slow store gains less: `gains=0.18`. What is recalled with the damage, and with `stops=None`? How many steps does the
retrograde loss reach back?

**(b)** The fast store is blocked at step 0 only: `back=1, erased=False`. Test at step 0 (`test=0`) and at step 4. What came back, and
what never does?

**(c)** The same episode, but the contents are lost: `back=1` alone. Which event tells (b) from (c) at step 4?

**(d)** Now `gains=0.1`, with the damage of the start and without it. How much of the loss of old events is due to the damage?

**(e)** Judge: "After the episode everything comes back."

```python
# Complete the blanks, then remove the #:
# print("(a) damaged:", kept(gains=____))
# print("(a) undamaged:", kept(gains=____, stops=____))
# print("(b) at step 0:", kept(back=____, erased=____, test=____))
# print("(b) at step 4:", kept(back=____, erased=____))
# print("(c) at step 4:", kept(back=____))
# print("(d) damaged:", kept(gains=____))
# print("(d) undamaged:", kept(gains=____, stops=____))
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c), (d) and (e)</summary>

~~~python
print("(a) damaged:", kept(gains=0.18))
print("(a) undamaged:", kept(gains=0.18, stops=None))
print("(b) at step 0:", kept(back=1, erased=False, test=0))
print("(b) at step 4:", kept(back=1, erased=False))
print("(c) at step 4:", kept(back=1))
print("(d) damaged:", kept(gains=0.1))
print("(d) undamaged:", kept(gains=0.1, stops=None))
~~~

~~~text
(a) damaged: [-5, -4, -3]
(a) undamaged: [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4]
(b) at step 0: [-5, -4, -3, -2]
(b) at step 4: [-5, -4, -3, -2, -1, 1, 2, 3, 4]
(c) at step 4: [-5, -4, -3, -2, 1, 2, 3, 4]
(d) damaged: []
(d) undamaged: [2, 3, 4]
~~~

**(a)** With the damage, the events of steps -5, -4 and -3; without it, all ten. The retrograde loss reaches two steps back, to the
events of steps -2 and -1. With a quarter gained at each step it reached one. Here slower copying leaves more old events at risk.

**(b)** The event of step -1 came back. It was in the fast store all the time, and could not be read. The event of step 0 never comes
back, because it was never stored. The events of steps 1 to 4 are not a return: they are new, stored after the episode.

**(c)** The event of step -1. If the contents were kept, it is recalled at step 4; if they were lost, it is not. Events that happen after
the episode cannot tell the two apart, and neither can the event of step 0.

**(d)** None of it. With the damage no event is recalled. But the undamaged model has forgotten the events up to step 1 as well, so
all the old events, those of steps -5 to -1, are gone without any damage. What the damage cost here is new events: those of steps 2, 3
and 4.

**(e)** Too strong. A version that fits: "Events from before the episode that would still be recalled without it come back, if the
contents were kept." The event of the episode does not come back, nor does step -1 in (c), nor the old events in (d).
</details>
<!-- #endregion -->

## Step 3: Two runs, three failures

A person sees pictures one by one, and some come twice. The question is always the same: "Have you seen this picture in this run?" Later
there is a second run, with the same pictures. Now every picture is familiar, and the right answer to its first showing is still no.
[Section 4 of the concept page](l10_concept_amnesia_confabulation.qmd#c4-runs) tells what people did in such a task.

The model below is invented. Each picture has a **strength**, and the answer is yes if the strength reaches the **criterion**:

- `now` is what a showing in this run adds: 2 in the healthy setting. Only a repeat has it.
- `earlier` is what the earlier run still adds in run 2: 0.4 in the healthy setting. In run 1 it is 0.
- `criterion` is 1.
- Some chance, drawn with a standard deviation of 0.5, is added to each strength.

A yes to a first showing is a **false yes**. `two_runs` gives, for each run, the percentage of yeses to 200 first showings and to 200
repeats. The chance is the same at every call, so if a number changes, the setting changed it.

```python
def two_runs(now=2.0, earlier=0.4, criterion=1.0, pictures=200, seed=1):
    """Percentage of yeses to first showings and to repeats: run 1, then run 2."""
    rng = np.random.default_rng(seed)
    table = []
    for before in [0, earlier]:                  # what an earlier run adds
        first = before + rng.normal(0, 0.5, pictures)
        repeat = before + now + rng.normal(0, 0.5, pictures)
        table.append([round(100 * np.mean(first >= criterion)),
                      round(100 * np.mean(repeat >= criterion))])
    return table

print("run 1, run 2 (first showings, repeats):", two_runs())
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
run 1, run 2 (first showings, repeats): [[2, 98], [11, 100]]
~~~
</details>

In run 1 there are 2% false yeses, and 98% of the repeats get their yes. In run 2 the false yeses are 11%. The **rise** is the false
yeses of run 2 minus those of run 1: 9 points here. So the healthy setting has a rise too, because the earlier run brings first showings
a little closer to the criterion.
<!-- #endregion -->

**Your part.** Break the model in three ways, one at a time: a weak trace (`now=0.5`), a low criterion (`criterion=0`), and an earlier
run that counts almost as now (`earlier=1.6`).

**(a)** For each one, predict which of the four numbers change. Then complete the lines, remove the `#` and run.

**(b)** What is the rise in each?

**(c)** In which of them is the first run as good as in the healthy setting?

**(d)** Judge: "The person with the weakest memory has the most false yeses."

```python
# Complete the blanks, then remove the #:
# print("healthy setting:", two_runs())
# print("weak trace:     ", two_runs(now=____))
# print("low criterion:  ", two_runs(criterion=____))
# print("earlier counts: ", two_runs(earlier=____))
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
def show(name, table):
    """The four numbers, and the rise: false yeses of run 2 minus those of run 1."""
    print(name, table, "rise", table[1][0] - table[0][0])

show("healthy setting:", two_runs())
show("weak trace:     ", two_runs(now=0.5))
show("low criterion:  ", two_runs(criterion=0))
show("earlier counts: ", two_runs(earlier=1.6))
~~~

~~~text
healthy setting: [[2, 98], [11, 100]] rise 9
weak trace:      [[2, 10], [11, 37]] rise 9
low criterion:   [[50, 100], [79, 100]] rise 29
earlier counts:  [[2, 98], [88, 100]] rise 86
~~~

**(a)** The weak trace changes the repeats, in both runs: most are missed. The first showings stay as they were, since nothing of this
run has been added to them yet. The low criterion gives more false yeses in both runs, already 50% in run 1. On the
concept page a criterion of 0 gives yes to everything, since its strengths have no chance; here chance puts about half of the strengths
of 0 under it. The earlier run that counts almost as now leaves run 1 as it was, and in run 2 brings 88% false yeses.

**(b)** 9, 29 and 86 points, in that order. The weak trace has the same rise as the healthy setting.

**(c)** Only with `earlier=1.6`. In run 1 there is no earlier run to take for this one.

**(d)** Not supported. In this model the weak trace misses repeats, and it has as few false yeses as the healthy setting. Forgetting
and taking an old memory for a new one are different failures.
</details>
<!-- #endregion -->

## Your Turn

Two exercises, for after the class. Each one starts with a cell that is given.

### Exercise 1: How often does a real loss spare old memories?

Step 1 had three invented people. This exercise uses published results of people with retrograde amnesia: 58 of them, which the authors
of a reanalysis sorted into patterns A to L. The counts come from the open supplement ([osf.io/526pz](https://osf.io/526pz/)) of
[Human retrograde amnesia and memory consolidation](https://doi.org/10.3758/s13423-024-02567-4), by Ketonis and others (2025), an
article under the license CC BY 4.0.

For each pattern the cell has two counts: the number of people, added over its results, and the number of results. You need these
patterns:

- **A, B and C:** the person's scores for old memories rise toward the healthy ones.
- **F:** the gap between the two stays about the same.
- **G:** the person's scores are flat, and healthy people's fall.
- **J:** both fall, the healthy ones faster.

```python
# pattern: (people, results), from the supplement of Ketonis and others (2025)
found = {"A": (37, 15), "B": (37, 8), "C": (2, 1), "D": (20, 1), "E": (1, 1),
         "F": (53, 12), "G": (24, 5), "H": (2, 1), "I": (16, 3), "J": (15, 3),
         "K": (20, 5), "L": (9, 3)}

def share(letters, by=0):
    """Percentage of the people (by=0) or the results (by=1) in these patterns."""
    total = sum(n[by] for n in found.values())
    return round(100 * sum(found[x][by] for x in letters) / total)

print("pattern F, by people:", share("F"), "%; by results:", share("F", by=1), "%")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
pattern F, by people: 22 %; by results: 21 %
~~~
</details>

In about a fifth of these data the loss neither shrinks nor grows much with the age of the memory.
<!-- #endregion -->

**(a)** What is the share of A, B and C together, by people and by results?

**(b)** What is the share of G and J together? There the loss shrinks, and the person's own scores do not rise.

**(c)** One study of 29 people gave five of the results: 29 people in B, 14 in F, 14 in G, 9 in I and 15 in K. What does the total of
people count, then? What is the share of A, B and C by people without that study?

**(d)** Judge, with the verdicts of Setup: (1) "Retrograde amnesia spares old memories." (2) "In these data a loss shrinks more often
because healthy people forget (G, J) than with a person's scores that rise (A, B, C)."

**Hint for (c):** take the study's people out of the total and out of pattern B.

```python
# TODO: the shares of (a) and (b), then (c), with and without the study
```

<!-- #region -->
<details><summary>Full solution</summary>

~~~python
for letters in ["ABC", "GJ"]:
    results = sum(found[x][1] for x in letters)
    people, by_results = share(letters), share(letters, by=1)
    print(f"{letters}: {people}% by people, {by_results}% by results ({results})")

total = sum(n[0] for n in found.values())
rising = sum(found[x][0] for x in "ABC")
study = 29 + 14 + 14 + 9 + 15
print("the study of 29 people counts as", study, "of", total)
print(f"ABC without it: {100 * (rising - 29) / (total - study):.0f}% by people")
~~~

~~~text
ABC: 32% by people, 41% by results (24)
GJ: 17% by people, 14% by results (8)
the study of 29 people counts as 81 of 236
ABC without it: 30% by people
~~~

**(a)** 32% by people and 41% by results.

**(b)** 17% by people and 14% by results.

**(c)** It counts each person once for each result: a person who appears in several results counts several times. The study of 29 people
alone gives 81 of the 236. Without it the share of A, B and C is 30%.

**(d)** (1) Too strong. A version that fits: "In 32% of these data by people, and 41% by results, scores for old memories rise toward the
healthy ones." (2) Not supported. The evidence goes against it: G and J have 8 results against 24, and fewer people too. Ivo's pattern
exists in published data, but here it is not the more frequent one.
</details>
<!-- #endregion -->

### Exercise 2: Is the rise a signature?

In Step 3 the largest rise came from an earlier run that counts almost as now. Does a rise in a person's false yeses show that failure,
then? Run Step 3 first: this exercise uses `two_runs`.

`miss` compares the model's four numbers with a person's, and gives the largest difference, in points. The smaller it is, the better the
model fits. It uses 5000 pictures instead of the 200 of Step 3, so chance moves the model's numbers little. The cell tries it on an
invented healthy person.

```python
def miss(person, **change):
    """The largest difference between the model's four numbers and the person's."""
    pairs = zip(np.ravel(two_runs(pictures=5000, **change)), np.ravel(person))
    return int(max(abs(model - own) for model, own in pairs))

healthy = [[1, 98], [8, 99]]
print("healthy person, model as it is:", miss(healthy))
print("the same person, earlier=1.6:", miss(healthy, earlier=1.6))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
healthy person, model as it is: 3
the same person, earlier=1.6: 80
~~~
</details>

The healthy setting comes within 3 points of all four numbers. With `earlier=1.6` at least one number is 80 points away.
<!-- #endregion -->

Two more invented people took the two runs. Their numbers are in the cell below, in the same order: first showings and repeats of run 1,
then of run 2.

**(a)** What is each one's rise?

**(b)** For each person, change only `criterion`, with the values 1, 0.9, 0.8 and so on to -0.5. What is the smallest `miss`, and where?

**(c)** Change only `earlier`, with the values 0.4, 0.5, 0.6 and so on to 2. What is the smallest `miss` now, and where?

**(d)** Which failure fits each person? For Quim, compare the false yeses of run 1 at the two best settings, with `two_runs` and
`pictures=5000`. What kind of new test would help?

**(e)** Judge: (1) "A rise in false yeses shows that earlier counts as now." (2) "The model fits Petra, so her brain fails to hold back
old memories."

**Hint for (b):** `min` of a list of pairs `(miss, value)` gives the pair with the smallest `miss`.

```python
petra = [[3, 97], [83, 100]]
quim = [[5, 98], [27, 100]]

# TODO: the rises, then the smallest miss for each person and each change
```

<!-- #region -->
<details><summary>Full solution</summary>

~~~python
criteria = [round(1 - 0.1 * i, 1) for i in range(16)]
earliers = [round(0.4 + 0.1 * i, 1) for i in range(17)]
for name, person in [("Petra", petra), ("Quim", quim)]:
    print(f"{name}: rise {person[1][0] - person[0][0]}")
    best, value = min([(miss(person, criterion=c), c) for c in criteria])
    print(f"  only criterion: smallest miss {best}, at {value}")
    best, value = min([(miss(person, earlier=e), e) for e in earliers])
    print(f"  only earlier:   smallest miss {best}, at {value}")
print("criterion=0.7:", two_runs(criterion=0.7, pictures=5000))
print("earlier=0.7:  ", two_runs(earlier=0.7, pictures=5000))
~~~

~~~text
Petra: rise 80
  only criterion: smallest miss 26, at 0.3
  only earlier:   smallest miss 1, at 1.5
Quim: rise 22
  only criterion: smallest miss 3, at 0.7
  only earlier:   smallest miss 3, at 0.7
criterion=0.7: [[8, 99], [26, 100]]
earlier=0.7:   [[2, 98], [26, 100]]
~~~

**(a)** Petra's rise is 80 points, and Quim's 22.

**(b)** For Petra the smallest `miss` is 26, with the criterion at 0.3. For Quim it is 3, with the criterion at 0.7.

**(c)** For Petra it is 1, with `earlier` at 1.5. For Quim it is 3, with `earlier` at 0.7.

**(d)** Petra: only the change in `earlier` fits. A criterion low enough for her false yeses in run 2 would also give many in run 1, and
she has 3%. Quim: both changes fit about equally, so his four numbers do not decide. In run 1 the model gives 8% false yeses with the
lower criterion and 2% with the other change, and his 5% lies between them. A test with many more first showings would help, because
chance would move his percentage less.

**(e)** (1) Too strong. A version that fits: "A rise as large as Petra's, with a first run that is right, fits it." A rise like Quim's
can come from the criterion. (2) Too strong. A version that fits: "This failure, in this model, gives numbers like hers." A match is not
a mechanism (Lesson 4), and there is a rival account of confabulation ([section 4 of the concept
page](l10_concept_amnesia_confabulation.qmd#c4-accounts)).
</details>
<!-- #endregion -->

## Summary

- A loss is measured against healthy people of the same age, and the date of the damage says on which side it lies: anterograde after
  it, retrograde before it.
- A loss can shrink because the person's older memories were kept better, or because healthy people forget. Look at the person's own
  scores: do they rise?
- In the model of two stores, one damage gives both amnesias. If the store was only blocked, its contents can be read
  again later, but an event of the episode was never stored.
- In the task of two runs, three failures give three patterns. A small rise fits more than one of them.
- To practice by hand, go to the [exercise page](l10_exercises_amnesia_confabulation.qmd). Lesson 11 goes on to language.
