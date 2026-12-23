---
title: "Lab: Memory Systems and Implicit Learning: What Is Remembered Without Recollecting It"
unit: "III"
lesson: 9
type: lab
tags: [memory systems, priming, implicit learning, dissociation, Hopfield network, consolidation, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Memory Systems and Implicit Learning: What Is Remembered Without Recollecting It

**Goal:** compute two scores for a memory that nobody has to report, build a small network that recalls a whole evening from a part of
it, damage that network, and follow one memory from a fast store to a slow one. This lab goes with the concept page
[Memory Systems and Implicit Learning: What Is Remembered Without Recollecting It](l09_concept_memory_systems_implicit_learning.qmd),
which has the sources of what is said here about real people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Step 2 go with the class; Steps 1 and 3 to 5 and the two exercises of *Your Turn* are for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u03_memory_language/l09_lab_memory_systems_implicit_learning.ipynb)

## Setup

- **Nothing downloads.** The lab uses NumPy and scikit-learn, which Colab has.
- **The people whose numbers you compute are invented,** and so are the studies of Exercise 2.
- **Two photographs come with scikit-learn:** [`china.jpg`](https://www.flickr.com/photos/danielbuechele/6061409035/) and
  [`flower.jpg`](https://www.flickr.com/photos/vultilion/6056698931/), both under the license Creative Commons
  Attribution 2.0. In Exercise 1 of *Your Turn* their pieces are the memories.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell imports the two tools and checks how this lab compares two patterns: unit by unit, counting the units that agree.

```python
import numpy as np
from sklearn.datasets import load_sample_image

agree = np.array([1, -1, 1]) == np.array([1, 1, 1])
print("units that agree:", agree.sum(), "of 3")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
units that agree: 2 of 3
~~~
</details>

The two patterns differ in the second unit only. Later, a memory counts as recalled if enough of its units agree with the stored ones.
<!-- #endregion -->

## Step 1: Two scores for a memory that nobody reports

Two invented groups of five people read a list of 20 words. One group is healthy; the other has amnesia, a severe loss of memory for
events and facts (Lesson 10). Later they see the beginnings of 40 words, the 20 they read and 20 they did not read, and complete each
one with the first word that comes to mind. Nobody asks about the list.

Some beginnings get completed with the listed word even by someone who never read it. So `points` takes the words not read as the
comparison: the percentage completed of the words read, minus the percentage completed of the words not read.

The second score is about speed. A light appears in one of several places, again and again, and the person presses the key for that
place. In blocks 2 to 5 and in block 7 the lights follow one order that repeats; blocks 1 and 6 have another order. `learned` separates
two gains, as [section 2 of the concept page](l09_concept_memory_systems_implicit_learning.qmd#c2-sequence) does:

- from block 1 to block 6 (neither has the repeated order): what practice gives with any order;
- block 6 against the mean of blocks 5 and 7: what the person gains only with the repeated order.

```python
def points(read, new):
    """Priming: percentage completed of 20 words read, minus that of 20 not read."""
    return round(float(100 * (np.mean(read) - np.mean(new)) / 20), 1)

def learned(times):
    """Seven blocks: faster with any order; faster with the repeated one (ms)."""
    any_order = times[0] - times[5]
    repeated = times[5] - (times[4] + times[6]) / 2
    return any_order, repeated

print("first word, healthy:", points([12, 10, 11, 13, 9], [2, 3, 1, 2, 2]))
print("first word, amnesia:", points([10, 12, 10, 9, 12], [3, 2, 2, 1, 1]))
print("times, healthy:", learned([540, 525, 505, 490, 480, 520, 476]))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
first word, healthy: 45.0
first word, amnesia: 44.0
times, healthy: (20, 42.0)
~~~
</details>

The priming scores are 45 and 44 points: with the instruction "the first word that comes to mind", the two groups hardly differ. The
healthy people also show both gains in speed: 20 ms with any order, and 42 ms more with the repeated one.
<!-- #endregion -->

Now you change the instruction, and then the group.

**(a)** The same beginnings return, now as a cue to recall: "use it to bring back a word of the list". The healthy people complete
`[16, 15, 17, 14, 16]` words read and `[1, 0, 1, 0, 1]` not read; the people with amnesia, `[7, 5, 8, 6, 6]` and `[1, 2, 1, 1, 0]`.
What are the two scores?

**(b)** The times of the people with amnesia, in ms, are `[690, 660, 640, 625, 610, 662, 604]`. A third group, for whom no order
repeats, has `[600, 580, 565, 555, 548, 545, 541]`. What are the two gains of each group?

**(c)** In which of these two groups is an order learned, and which part of its gain in speed is not that?

**(d)** Judge, with the verdicts of Setup: "The people with amnesia have learned the order, so they can tell you what it was."

```python
# Complete the blanks, then uncomment the lines.
# print("cue to recall, healthy:", points([16, 15, 17, 14, 16], ____))
# print("cue to recall, amnesia:", points(____, [1, 2, 1, 1, 0]))
# print("times, amnesia:", learned(____))
# print("times, no order repeats:", learned(____))
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
print("cue to recall, healthy:", points([16, 15, 17, 14, 16], [1, 0, 1, 0, 1]))
print("cue to recall, amnesia:", points([7, 5, 8, 6, 6], [1, 2, 1, 1, 0]))
print("times, amnesia:", learned([690, 660, 640, 625, 610, 662, 604]))
print("times, no order repeats:", learned([600, 580, 565, 555, 548, 545, 541]))
~~~

~~~text
cue to recall, healthy: 75.0
cue to recall, amnesia: 27.0
times, amnesia: (28, 55.0)
times, no order repeats: (55, 0.5)
~~~

**(a)** 75 points for the healthy people and 27 for the people with amnesia. The list and the beginnings are the same as before. With this
instruction the groups differ, and with the first one they hardly did.

**(b)** With amnesia: 28 ms with any order, and 55 ms with the repeated one. Where no order repeats: 55 ms and 0.5 ms.

**(c)** In the group with amnesia. Its answers get clearly slower when the order changes, and by far more than in the third group, for
whom block 6 is a block like the others. The first number is general practice, not the order: the third group has it too.

**(d)** Not supported. The times show an order learned in performance, and nothing here asks the people to tell it. In a published study,
people with amnesia who learned such an order were not aware that it repeated
([section 2 of the concept page](l09_concept_memory_systems_implicit_learning.qmd#c2-sequence)).
</details>
<!-- #endregion -->

## Step 2: Store two evenings, recall one

The network of [section 4 of the concept page](l09_concept_memory_systems_implicit_learning.qmd#c4-store) has six units: friend, music,
coffee, sea, dog, rain. A unit is $+1$ if its thing is present and $-1$ if it is absent. A **memory** is one pattern of the six. Here
there are two, both invented: an evening at a cafe, with friend, music and coffee, and one at the beach, with friend, music, sea and
dog.

- **`store` makes the weights.** For each pair of units, a memory adds $+1$ if it gives them the same value and $-1$ if it gives them
  different ones. `p.T @ p` does that sum over the memories for all pairs at once.
- **`recall` starts from a cue** and visits the units in order. Each one adds the values of the others, each multiplied by its weight:
  that sum is its **support**. The unit takes the sign of its support, and at 0 it stays as it is. When a whole round changes nothing,
  the network has settled.

The first cue is the cafe with one unit wrong: the friend is absent.

```python
def store(patterns):
    """Weights: for each pair of units, their products over the memories, added."""
    p = np.array(patterns)
    w = p.T @ p
    np.fill_diagonal(w, 0)                     # no unit is linked to itself
    return w

def recall(w, cue):
    """Visit the units in order until a whole round changes none."""
    s = np.array(cue)
    while True:
        before = s.copy()
        for i in range(len(s)):
            support = w[i] @ s
            if support != 0:                   # at 0 the unit stays as it is
                s[i] = np.sign(support)
        if (s == before).all():
            return s

# friend, music, coffee, sea, dog, rain: 1 present, -1 absent
cafe = [1, 1, 1, -1, -1, -1]
beach = [1, 1, -1, 1, 1, -1]
w = store([cafe, beach])
print(w)
print("cafe without the friend:", recall(w, [-1, 1, 1, -1, -1, -1]))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
[[ 0  2  0  0  0 -2]
 [ 2  0  0  0  0 -2]
 [ 0  0  0 -2 -2  0]
 [ 0  0 -2  0  2  0]
 [ 0  0 -2  2  0  0]
 [-2 -2  0  0  0  0]]
cafe without the friend: [ 1  1  1 -1 -1 -1]
~~~
</details>

Read the first row, the friend's weights. With music it is 2: both evenings give the two the same value. With rain it is $-2$:
both give them different values. With coffee it is 0: the cafe adds 1, the beach takes 1 away.

In the cue the friend is wrong, but music is present and rain is absent, and both of these push the friend up: the support is $2 \cdot
1 + (-2)(-1) = 4$. The friend becomes $+1$, and the cafe is back. The network has no list of evenings to look in. It has only the
weights.
<!-- #endregion -->

**(a)** The cue is the beach without the music, `[1, -1, -1, 1, 1, -1]`. By hand first: what is music's support, and what does the
network settle on? Then check with the code.

**(b)** Now the cafe with friend and music both wrong: `[-1, -1, 1, -1, -1, -1]`. What comes back? Was it stored?

**(c)** A cue can also be incomplete, with 0 for a unit that is unknown. Try only coffee, `[0, 0, 1, 0, 0, 0]`, and then friend and coffee,
`[1, 0, 1, 0, 0, 0]`. Which of the two brings back the cafe? What stays unknown with the other, and why?

**(d)** Judge, with the verdicts of Setup: "Whatever the network gives back, it once stored."

```python
# Complete the blanks, then uncomment the lines.
# cue = [1, -1, -1, 1, 1, -1]
# print("(a) music's support:", w[1] @ ____, " settles on:", recall(w, ____))
# back = recall(w, ____)
# print("(b)", back)
# print("(c) only coffee:      ", recall(w, ____))
# print("(c) friend and coffee:", recall(w, ____))
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
cue = [1, -1, -1, 1, 1, -1]
print("(a) music's support:", w[1] @ cue, " settles on:", recall(w, cue))
back = recall(w, [-1, -1, 1, -1, -1, -1])
print("(b)", back, " opposite of the beach:", (back == -np.array(beach)).all())
print("(c) only coffee:      ", recall(w, [0, 0, 1, 0, 0, 0]))
print("(c) friend and coffee:", recall(w, [1, 0, 1, 0, 0, 0]))
~~~

~~~text
(a) music's support: 4  settles on: [ 1  1 -1  1  1 -1]
(b) [-1 -1  1 -1 -1  1]  opposite of the beach: True
(c) only coffee:       [ 0  0  1 -1 -1  0]
(c) friend and coffee: [ 1  1  1 -1 -1 -1]
~~~

**(a)** Friend is present and rain is absent, so music's support is $2 \cdot 1 + (-2)(-1) = 4$. Music becomes $+1$, and the beach is back.

**(b)** Coffee and rain present, the rest absent: the opposite of the beach in every unit. Nobody stored it. If all six units of a
memory change sign, the product of any two stays the same, so the weights fit the opposite as well as the memory. This cue is one unit
away from that opposite, and two away from the cafe.

**(c)** Friend and coffee bring back the cafe. With only coffee, the network settles sea and dog as absent, and friend, music and rain
stay unknown: coffee, sea and dog have no link to them, since those weights are 0.

**(d)** Too strong. A version that fits: "With a cue near a memory, it gave that memory back." In (b) it gave back a pattern that
nobody stored.
</details>
<!-- #endregion -->

## Step 3: Wrong cues and too many memories

Six units and two memories are a toy that you can check by hand. Now the network has 100 units, and its memories are random patterns.
One run of `tries` stores some of them, makes a cue from the first one, in which each unit is wrong with a chance of 10%, and lets the
network settle. The run counts as recalled if at least 95% of the units are right. `tries` does 200 runs and returns the share that is
recalled.

`keep` says which links are left whole. In this step `cut` is 0, so all of them are. A link is one thing for two units: `np.triu` keeps
one draw for each pair, and `keep + keep.T` copies it to the other half of the weights.

```python
def tries(memories, wrong=0.1, cut=0, units=100, runs=200, seed=1):
    """Share of runs in which a cue brings back at least 95% of its memory."""
    rng = np.random.default_rng(seed)
    good = 0
    for _ in range(runs):
        p = rng.choice([-1, 1], size=(memories, units))
        keep = np.triu(rng.random((units, units)) >= cut, 1)   # links left whole
        w = store(p) * (keep + keep.T)
        cue = np.where(rng.random(units) < wrong, -p[0], p[0])
        good += (recall(w, cue) == p[0]).mean() >= 0.95
    return round(float(good / runs), 2)

for memories in [5, 10, 20]:
    print(f"{memories:2} memories: recalled in {tries(memories):.2f} of the runs")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
 5 memories: recalled in 1.00 of the runs
10 memories: recalled in 0.98 of the runs
20 memories: recalled in 0.43 of the runs
~~~
</details>

Nothing is damaged here, and yet with 20 memories recall fails in most runs. A unit's support has a part that comes from the memory in
the cue and a part that comes from all the others. The more memories there are, the larger the second part tends to be, and it can turn
the sign.
<!-- #endregion -->

**(a)** Keep 5 memories and make the cue worse: `wrong` at 0.2, 0.3 and 0.4. In what share of the runs is the memory recalled?

**(b)** Which is the largest of 8, 12, 16 and 25 memories that is recalled in at least 9 of 10 runs?

**(c)** Take 200 units, with 20 and with 40 memories, and compare with 100 units and 10 and 20 memories. What counts, the number of memories
or their number for each unit?

**(d)** Judge, with the verdicts of Setup: "A network of 100 units holds 100 memories."

```python
# Complete the blanks, then uncomment the lines.
# for wrong in [0.2, 0.3, 0.4]:
#     print(f"(a) wrong {wrong}: {tries(5, wrong=____):.2f}")
# for memories in [8, 12, 16, 25]:
#     print(f"(b) {memories:2} memories: {tries(____):.2f}")
# for units, memories in [(100, 10), (200, 20), (100, 20), (200, 40)]:
#     good = tries(____, units=____)
#     print(f"(c) {units} units, {memories} memories: {good:.2f}")
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
for wrong in [0.2, 0.3, 0.4]:
    print(f"(a) wrong {wrong}: {tries(5, wrong=wrong):.2f}")
for memories in [8, 12, 16, 25]:
    print(f"(b) {memories:2} memories: {tries(memories):.2f}")
for units, memories in [(100, 10), (200, 20), (100, 20), (200, 40)]:
    good = tries(memories, units=units)
    print(f"(c) {units} units, {memories} memories: {good:.2f}")
~~~

~~~text
(a) wrong 0.2: 0.98
(a) wrong 0.3: 0.85
(a) wrong 0.4: 0.44
(b)  8 memories: 0.99
(b) 12 memories: 0.94
(b) 16 memories: 0.74
(b) 25 memories: 0.20
(c) 100 units, 10 memories: 0.98
(c) 200 units, 20 memories: 0.98
(c) 100 units, 20 memories: 0.43
(c) 200 units, 40 memories: 0.29
~~~

**(a)** 0.98, 0.85 and 0.44. With about two units in ten wrong the memory still comes back in nearly every run; with about four in ten,
in fewer than half of them.

**(b)** 12, recalled in 0.94 of the runs. With 16 it is 0.74, and with 25 it is 0.20.

**(c)** Mostly the number for each unit. With one memory for every ten units, both networks recall in 0.98 of the runs, though one
holds twice as many memories. With one for every five units both fail in most runs, and the larger network does worse: 0.29 against
0.43.

**(d)** Too strong. A version that fits: "It holds about 12, with cues like these." At 25 memories it already fails in most runs.
</details>
<!-- #endregion -->

## Step 4: Cut the links

Now damage the network. `cut` is the chance that a link is lost, so `cut=0.4` loses about 4 links in 10. The memories are stored first,
and the cuts come after. Predict before you run: with 5 memories, how many links can go before recall gets worse?

```python
for cut in [0, 0.4, 0.8, 0.9]:
    print(f"5 memories, {cut:.0%} of the links cut: {tries(5, cut=cut):.2f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
5 memories, 0% of the links cut: 1.00
5 memories, 40% of the links cut: 1.00
5 memories, 80% of the links cut: 0.91
5 memories, 90% of the links cut: 0.20
~~~
</details>

With 40% of the links cut, the network recalls as it did when whole. With 80% cut it still does so in 0.91 of the runs, and at 90% it
fails in most. Each memory is spread over all the links, so the ones that are left still hold a part of it, and a unit needs only the
right sign.
<!-- #endregion -->

**(a)** Predict, then run: with 10 memories in place of 5, what do cuts of 0.4 and 0.8 do?

**(b)** Go back to the six units of Step 2, with a cue that you can follow by hand, the cafe with coffee wrong:

`[1, 1, -1, -1, -1, -1]`

Cut the link between coffee and sea: `w[2, 3] = w[3, 2] = 0`. What is coffee's support now? Is the cafe recalled?

**(c)** Cut the link between coffee and dog too: `w[2, 4] = w[4, 2] = 0`. What does the same cue give? And the cue with coffee right,
the whole cafe?

**(d)** Name two kinds of memory of [section 1 of the concept page](l09_concept_memory_systems_implicit_learning.qmd#c1-kinds) that this
damage cannot model.

**(e)** Judge, with the verdicts of Setup: "Cutting a link erases one memory."

```python
# Complete the blanks, then uncomment the lines.
# for cut in [0.4, 0.8]:
#     print(f"(a) 10 memories, {cut:.0%} cut: {tries(____, cut=____):.2f}")
# w = store([cafe, beach])
# cue = [1, 1, -1, -1, -1, -1]
# w[2, 3] = w[3, 2] = ____
# print("(b) coffee's support:", w[2] @ cue, " settles on:", recall(w, cue))
# w[2, 4] = w[4, 2] = ____
# print("(c) coffee's support:", w[2] @ cue, " settles on:", recall(w, cue))
# print("(c) coffee right in the cue:", recall(w, ____))
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c), (d) and (e)</summary>

~~~python
for cut in [0.4, 0.8]:
    print(f"(a) 10 memories, {cut:.0%} cut: {tries(10, cut=cut):.2f}")
w = store([cafe, beach])
cue = [1, 1, -1, -1, -1, -1]
w[2, 3] = w[3, 2] = 0
print("(b) coffee's support:", w[2] @ cue, " settles on:", recall(w, cue))
w[2, 4] = w[4, 2] = 0
print("(c) coffee's support:", w[2] @ cue, " settles on:", recall(w, cue))
print("(c) coffee right in the cue:", recall(w, cafe))
~~~

~~~text
(a) 10 memories, 40% cut: 0.92
(a) 10 memories, 80% cut: 0.13
(b) coffee's support: 2  settles on: [ 1  1  1 -1 -1 -1]
(c) coffee's support: 0  settles on: [ 1  1 -1 -1 -1 -1]
(c) coffee right in the cue: [ 1  1  1 -1 -1 -1]
~~~

**(a)** 0.92 and 0.13. The same cuts cost more than with 5 memories, where recall was 1.00 and 0.91.

**(b)** The support is 2, from the link to the dog alone. Its sign is still right, so coffee becomes $+1$ and the cafe is recalled.

**(c)** Coffee stays wrong. It has no link left, so its support is 0 and it keeps whatever the cue gave it: wrong in the first cue,
right in the second.

**(d)** For example, a skill, such as riding a bicycle, and holding a number for a moment. This network does one thing: it completes a
stored pattern from a part of it.

**(e)** Not supported. Each link holds a part of every memory, and no memory has a link of its own. With 5 memories, about 4 of 10 links go
at no cost here.
</details>
<!-- #endregion -->

## Step 5: Two stores

The last model is of time, not of links. One memory, invented, is held in two stores, as in the standard account of [section 3 of the
concept page](l09_concept_memory_systems_implicit_learning.qmd#c3-consolidate). The **fast store** starts at 80 and keeps half at each
step. The **slow store** starts at 0 and gains, at each step, a quarter of what the fast one held. The memory is recalled if the sum of
the two is at least 25. In `follow`, `lost_at` is the step at which the fast store is lost; here nothing is lost.

```python
def follow(steps, lost_at=None, fast=80, fades=0.5, gains=0.25):
    """One memory in two stores: fast, slow and sum at each step."""
    slow, rows = 0, []
    for step in range(steps + 1):
        if step == lost_at:
            fast = 0
        rows.append((fast, slow, fast + slow))
        fast, slow = fast * fades, slow + fast * gains
    return rows

for step, (fast, slow, total) in enumerate(follow(4)):
    print(f"step {step}: fast {fast:4.1f}  slow {slow:4.1f}  sum {total:4.1f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
step 0: fast 80.0  slow  0.0  sum 80.0
step 1: fast 40.0  slow 20.0  sum 60.0
step 2: fast 20.0  slow 30.0  sum 50.0
step 3: fast 10.0  slow 35.0  sum 45.0
step 4: fast  5.0  slow 37.5  sum 42.5
~~~
</details>

At the start the whole memory is in the fast store. At step 4 most of what is left of it is in the slow one. The sum falls, but it is
still well above 25. The slow store grows only while the fast one has something to give.
<!-- #endregion -->

Now another memory, stronger at the start: `fast=160`. The limit is the same, 25.

**(a)** The slow store gains only a tenth: `gains=0.1`. Lose the fast store at step 1, at step 2 and at step 3. What is left after 8 steps in
each case, and is the memory recalled?

**(b)** With `gains=0.25` and the fast store lost at step 2, what is left? And with nothing lost, are the two memories, the one of (a)
and this one, both recalled at step 2? Judge, with the verdicts of Setup: "Old memories are safe."

**(c)** With `gains=0.04` and nothing lost, from which step on is the memory not recalled? Does a forgotten old memory show damage?

**(d)** A person loses this year's events and keeps those of childhood. Which part of the model is damaged? What would the opposite
pattern need?

```python
# Complete the blanks, then uncomment the lines.
# for lost in [1, 2, 3]:
#     left = follow(8, lost_at=____, fast=160, gains=____)[-1][2]
#     print(f"(a) lost at step {lost}: {left:.0f} left, recalled: {left >= 25}")
# left = follow(8, lost_at=____, fast=160)[-1][2]
# print(f"(b) gains 0.25, lost at step 2: {left:.0f} left, recalled: {left >= 25}")
# for gains in [0.1, 0.25]:
#     total = follow(2, fast=160, gains=gains)[-1][____]
#     print(f"(b) gains {gains}, nothing lost: sum {total:.0f} at step 2")
# for step, (fast, slow, total) in enumerate(follow(5, fast=160, gains=____)):
#     print(f"(c) step {step}: sum {total:5.1f}, recalled: {total >= 25}")
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
for lost in [1, 2, 3]:
    left = follow(8, lost_at=lost, fast=160, gains=0.1)[-1][2]
    print(f"(a) lost at step {lost}: {left:.0f} left, recalled: {left >= 25}")
left = follow(8, lost_at=2, fast=160)[-1][2]
print(f"(b) gains 0.25, lost at step 2: {left:.0f} left, recalled: {left >= 25}")
for gains in [0.1, 0.25]:
    total = follow(2, fast=160, gains=gains)[-1][2]
    print(f"(b) gains {gains}, nothing lost: sum {total:.0f} at step 2")
for step, (fast, slow, total) in enumerate(follow(5, fast=160, gains=0.04)):
    print(f"(c) step {step}: sum {total:5.1f}, recalled: {total >= 25}")
~~~

~~~text
(a) lost at step 1: 16 left, recalled: False
(a) lost at step 2: 24 left, recalled: False
(a) lost at step 3: 28 left, recalled: True
(b) gains 0.25, lost at step 2: 60 left, recalled: True
(b) gains 0.1, nothing lost: sum 64 at step 2
(b) gains 0.25, nothing lost: sum 100 at step 2
(c) step 0: sum 160.0, recalled: True
(c) step 1: sum  86.4, recalled: True
(c) step 2: sum  49.6, recalled: True
(c) step 3: sum  31.2, recalled: True
(c) step 4: sum  22.0, recalled: False
(c) step 5: sum  17.4, recalled: False
~~~

**(a)** 16, 24 and 28 are left: the memory is lost, lost, and recalled. What is left is what the slow store had gained before the loss.

**(b)** 60 is left, and the memory is recalled. With nothing lost, both memories are recalled at step 2, with sums of 64 and 100. If
the fast store is lost at that step, the one of (a) is lost and this one is not: same age, other fate. The claim is too strong. A
version that fits: "Memories copied enough survive the loss."

**(c)** From step 4 on, where the sum is 22. A forgotten old memory does not by itself show damage, since nothing was lost in this run. Too
little was copied while the fast store faded.

**(d)** The fast store: this year's events were still in it, and those of childhood had been copied. The opposite pattern, old memories
lost and recent ones kept, would need damage to the slow store.
</details>
<!-- #endregion -->

## Your Turn

Two exercises, for after the class. Each one starts with a cell that is given.

### Exercise 1: Real pictures as memories

In Step 3 every memory was random. What if the memories are real pictures? Run Setup and Step 2 first: this exercise uses `store` and
`recall`.

The cell below makes two kinds of memory for a network of 400 units. `pieces` takes every fourth point of the two photographs in each
direction, cuts squares of 20 by 20 points, and makes each point $+1$ if it is lighter than the middle value of its square and $-1$ if
not. `noise` makes as many random patterns as you ask for. Three functions measure them:

- `share`: each memory gets one cue, with about a tenth of its units wrong; the share of the memories that come back;
- `alike`: how alike two memories are, on average (the size of their correlation, 0 to 1);
- `settled`: start from each whole memory, with no error; on how many different patterns the network settles, and how many of those
  were stored.

```python
SIZE = 20

def pieces(count, seed=0):
    """`count` squares of the photographs: 1 lighter, -1 darker than the middle."""
    found = []
    for name in ["china.jpg", "flower.jpg"]:
        photo = load_sample_image(name).mean(axis=2)[::4, ::4]
        for r in range(0, photo.shape[0] - SIZE + 1, SIZE):
            for c in range(0, photo.shape[1] - SIZE + 1, SIZE):
                piece = photo[r:r + SIZE, c:c + SIZE]
                found.append(np.where(piece > np.median(piece), 1, -1).ravel())
    order = np.random.default_rng(seed).permutation(len(found))
    return np.array(found)[order[:count]]

def noise(count, seed=0):
    """As many random patterns, of the same size."""
    return np.random.default_rng(seed).choice([-1, 1], size=(count, SIZE**2))

def share(patterns, wrong=0.1, seed=1):
    """Share of the memories whose cue brings back at least 95% of them."""
    rng, w = np.random.default_rng(seed), store(patterns)
    cues = np.where(rng.random(patterns.shape) < wrong, -patterns, patterns)
    good = [(recall(w, cue) == p).mean() >= 0.95 for cue, p in zip(cues, patterns)]
    return round(float(np.mean(good)), 2)

def alike(patterns):
    """Mean size of the correlation between two memories."""
    pairs = np.triu_indices(len(patterns), 1)
    return round(float(np.abs(np.corrcoef(patterns)[pairs]).mean()), 2)

def settled(patterns):
    """On how many patterns the whole memories settle; how many were stored."""
    w = store(patterns)
    ends = {tuple(recall(w, p)) for p in patterns}
    return len(ends), len(ends & {tuple(p) for p in patterns})

for kind, make in [("pieces", pieces), ("random", noise)]:
    print(f"3 {kind}:", share(make(3)), alike(make(3)), settled(make(3)))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
3 pieces: 1.0 0.22 (3, 3)
3 random: 1.0 0.02 (3, 3)
~~~
</details>

With three memories of either kind, all three come back. The pieces are more alike than the random patterns.
<!-- #endregion -->

**(a)** For 2, 5, 10 and 20 memories, print a table with `share` and `alike`, for the pieces and for the random patterns.

**(b)** How many of the pieces come back at each number, and how many of the random patterns?

**(c)** What does `settled` give for 20 pieces and for 20 random patterns? What differs between the two kinds of memory, and why does
it matter for the links? Is likeness alone enough to spoil recall?

**(d)** Judge, with the verdicts of Setup: (1) "A network of 400 units holds 20 memories." (2) "So the brain cannot store pictures."

```python
# TODO: the table of (a), then settled for 20 of each kind
```

<!-- #region -->
<details><summary>Full solution</summary>

~~~python
print("memories   pieces: share  alike   random: share  alike")
for count in [2, 5, 10, 20]:
    p, r = pieces(count), noise(count)
    print(f"{count:8}{share(p):16.2f}{alike(p):7.2f}"
          f"{share(r):16.2f}{alike(r):7.2f}")
print("20 pieces settle on, stored:", settled(pieces(20)))
print("20 random settle on, stored:", settled(noise(20)))
~~~

~~~text
memories   pieces: share  alike   random: share  alike
       2            1.00   0.28            1.00   0.01
       5            1.00   0.14            1.00   0.03
      10            0.10   0.24            1.00   0.04
      20            0.00   0.27            1.00   0.04
20 pieces settle on, stored: (5, 0)
20 random settle on, stored: (20, 20)
~~~

**(b)** Pieces: all of them with 2 and with 5, one of 10, and none of 20. The random patterns all come back, at every number tried.

**(c)** The 20 pieces settle on 5 patterns, and none of the 5 was stored: the network leaves every piece, even when the cue has no
error. The 20 random patterns settle on 20, all of them stored. The pieces are more alike. Where two memories are alike, their products
tend to have the same sign, so they add up in the same links, and what the pieces share outweighs what tells them apart. Likeness alone
is not enough: the 2 pieces are the most alike of the table, 0.28, and both come back. Likeness and number act together.

**(d)** (1) Too strong. A version that fits: "It holds 20 random ones." The 20 pieces do not come back. (2) Not supported. This is one
rule for storing, applied to the raw light of two photographs: no evidence about what a brain can store.
</details>
<!-- #endregion -->

### Exercise 2: Could it be one store?

In Step 1 the two groups differed with the cue to recall, and hardly with the first word that came to mind. That looks like two kinds
of memory. But a single dissociation can also come from one shared resource of which one test needs more ([section 2 of the concept
page of Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-resource)). The next cell builds that rival.

`one_store` runs 2,000 invented studies. Each person has **one** strength of memory: 1 for healthy people, 0.3 for people with amnesia.
It drives both tests: the recognition score is 3 times the strength, the priming score is 0.7 times the strength, and each person's
score also gets chance, with an SD of 1. A study finds a difference if the healthy mean is higher by more than twice the SD that chance
gives to such a difference ([Lesson 4](../u01_foundations/l04_concept_neural_coding_evidence.qmd#c4-repeat)). The cell prints the share
of the studies that find it, for recognition and then for priming.

```python
def one_store(people, patients=0.3, studies=2000, seed=1):
    """Share of studies that find a difference: recognition, priming."""
    rng = np.random.default_rng(seed)
    found = []
    for weight in [3, 0.7]:                       # recognition, then priming
        noise = rng.normal(0, 1, (2, studies, people)).mean(axis=2)
        healthy, amnesia = weight * 1 + noise[0], weight * patients + noise[1]
        chance = np.sqrt(2 / people)              # SD of a difference of two means
        found.append(round(float((healthy - amnesia > 2 * chance).mean()), 2))
    return found

print("20 people a group:", one_store(20))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
20 people a group: [1.0, 0.34]
~~~
</details>

With 20 people a group, the studies find the difference in recognition. About a third of them find the one in priming, though it is
there in all of them.
<!-- #endregion -->

**(a)** Run `one_store(8)`, `one_store(50)` and `one_store(200)`.

**(b)** Take the studies with 8 people a group that find recognition impaired. What share of them would report "priming preserved"? Is
priming preserved in this model?

**(c)** By reasoning, with no run: if the strength in amnesia were 0, what priming would the model give? Does that fit the published
person with recognition at chance and fully intact priming ([section 1 of the concept
page](l09_concept_memory_systems_implicit_learning.qmd#c1-dissociate))?

**(d)** Judge, with the verdicts of Setup: (1) "Priming showed no difference, so it needs another store." (2) "One store explains
everything about amnesia."

**Hint for (b):** chance is drawn apart for the two tests, so a study that finds the difference in recognition is neither more nor less
likely to find the one in priming.

```python
# TODO: one_store for 8, 50 and 200 people a group
```

<!-- #region -->
<details><summary>Full solution</summary>

~~~python
for people in [8, 50, 200]:
    print(f"{people} people a group:", one_store(people))
~~~

~~~text
8 people a group: [0.99, 0.15]
50 people a group: [1.0, 0.67]
200 people a group: [1.0, 1.0]
~~~

**(b)** About 85%: with 8 people a group, only 0.15 of the studies find the difference in priming. No, priming is not preserved in this
model. It is lower in amnesia, 0.3 of the healthy one on average, and small studies mostly miss that.

**(c)** It would give no priming, since 0.7 times a strength of 0 is 0, on average. In this model, recognition at chance needs that
strength of 0. So the model does not fit that person, whose priming was fully intact.

**(d)** (1) Not supported. A small study that finds no difference cannot tell a preserved ability from a smaller loss, and here one
store gives the same result. (2) Too strong. A version that fits: "One store can explain some single dissociations." It does not
explain the person of (c), nor a double dissociation, in which each of two people or groups is impaired in the test that the other one
passes.
</details>
<!-- #endregion -->

## Summary

- Memory can be measured in performance: priming against words that were not read, and a repeated order against another order. Both
  scores need their comparison.
- A network of units can recall a whole pattern from a part of it, with nothing but the weights of its links. It can also settle on a
  pattern that nobody stored.
- In these networks recall gets worse with worse cues and with more memories for each unit, and sooner if the memories are alike.
- Each memory is spread over the links. Some can be cut at little or no cost, and the cost is higher when the network holds more.
- In the model of two stores, a memory survives the loss of the fast one if enough of it was copied before, whatever its age.
- One dissociation, in a small study, does not show two stores. Look for the simpler explanation first.
- To practice by hand, go to the [exercise page](l09_exercises_memory_systems_implicit_learning.qmd). Lesson 10 goes on to the
  amnesias: what is lost when memory for events and facts fails, and what is kept.