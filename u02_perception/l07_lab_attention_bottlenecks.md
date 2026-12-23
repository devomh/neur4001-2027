---
title: "Lab: Attention and Its Bottlenecks: What Gets Through, and What It Costs"
unit: "II"
lesson: 7
type: lab
tags: [attention, dual tasks, visual search, change blindness, working memory, signal detection, ADHD, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Attention and Its Bottlenecks: What Gets Through, and What It Costs

**Goal:** build five small models, each with one limit, and find the mark that each limit leaves in times and in answers. This lab
goes with the concept page
[Attention and Its Bottlenecks: What Gets Through, and What It Costs](l07_concept_attention_bottlenecks.qmd),
which has the sources of what is said here about real people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Steps 1 and 2 go with the class; Steps 3 to 5 and the two exercises of *Your Turn* are for later. Where a question says "before you run", write your answer down first.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u02_perception/l07_lab_attention_bottlenecks.ipynb)

## Setup

The lab builds five small models: two tasks at once, a search, a change in a photograph, a few squares held in mind, and a long
watch. Their people, times and counts are **invented**, and nothing here tests you.

- **There is nothing to install or download.** The lab uses NumPy, SciPy and scikit-learn, which Colab has.
- **One photograph comes with scikit-learn:** [`china.jpg`](https://www.flickr.com/photos/danielbuechele/6061409035/), under the
  license Creative Commons Attribution 2.0. Step 3 uses it.

The next cell loads it and takes the mean of red, green and blue, so that each point has one number, its light.

```python
import numpy as np
from scipy.stats import norm
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)        # light, 0 to 255
print("rows and columns:", photo.shape)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
rows and columns: (427, 640)
~~~
</details>

The photograph is now a table of light, with 427 rows and 640 columns.
<!-- #endregion -->

## Step 1: One decision at a time

Two signals come, one shortly after the other, and each calls for its own response. Each task has three stages: look, decide, act.
In ms, the first task takes 100, 150 and 100, and the second 100, 200 and 100. In the bottleneck model only one decision runs at a
time, while looking and acting overlap freely ([section 1 of the concept page](l07_concept_attention_bottlenecks.qmd#c1-two)).

The **gap** is the time from the first signal to the second. `second` gives the response time of the second task, from its own
signal to its response. The second decision starts when two things are done: the second look and the first decision. So the code
takes the later of the two times.

```python
def second(gap, look1=100, decide1=150, look2=100, decide2=200, act2=100):
    """Time from the second signal to its response, in ms."""
    first_done = look1 + decide1                           # after the first signal
    start = max(gap + look2, first_done)                   # one decision at a time
    return start + decide2 + act2 - gap

for gap in [0, 50, 100, 150, 300]:
    print(f"gap {gap:3}: second response {second(gap)}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
gap   0: second response 550
gap  50: second response 500
gap 100: second response 450
gap 150: second response 400
gap 300: second response 400
~~~
</details>

Alone, the second task takes $100 + 200 + 100 = 400$ ms. At a gap of 0 it takes 550: its look is over at 100, the first decision at
250, and the 150 ms between them are a wait. Each ms added to the gap takes one ms off the wait, until at 150 none is left.
<!-- #endregion -->

**(a) Before you run:** when does the second response come at a gap of 75?

**(b)** Something makes the second task 80 ms slower. First put the 80 ms in its look, 180 instead of 100; then in its decision, 280
instead of 200. Compute both at gaps 0 and 300. Where does each delay show?

**(c)** Practice makes the first decision take 100 ms instead of 150. When does the second response come at gap 0? From which gap on
is there no wait?

```python
# Complete the blanks, then uncomment the lines.
# print("gap 75:", second(____))
#
# for gap in [0, 300]:
#     print(f"gap {gap:3}: longer look {second(gap, look2=____)},",
#           f"longer decision {second(gap, decide2=____)}")
#
# for gap in [0, 50, 100, 150]:
#     print(f"practiced, gap {gap:3}: {second(gap, decide1=____)}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
print("gap 75:", second(75))

for gap in [0, 300]:
    print(f"gap {gap:3}: longer look {second(gap, look2=180)},",
          f"longer decision {second(gap, decide2=280)}")

for gap in [0, 50, 100, 150]:
    print(f"practiced, gap {gap:3}: {second(gap, decide1=100)}")
~~~

~~~text
gap 75: 475
gap   0: longer look 550, longer decision 630
gap 300: longer look 480, longer decision 480
practiced, gap   0: 500
practiced, gap  50: 450
practiced, gap 100: 400
practiced, gap 150: 400
~~~

**(a)** 475 ms. The second look is over at 175 and the first decision at 250, so the wait is 75 ms, and $400 + 75 = 475$.

**(b)** Without a delay the times were 550 at gap 0 and 400 at gap 300. The longer look gives 550 and 480: it shows only at the long
gap. At gap 0 the 80 ms fit inside the wait of 150, so they are hidden. The longer decision gives 630 and 480: its 80 ms come after
the wait, and show at both gaps. In this model two gaps can therefore tell whether a delay comes before the decision, if there is a
wait at the short gap and none at the long one: a delay before the decision costs less at the short gap than at the long one, and
one in the decision costs the same at both.

**(c)** 500 ms at gap 0: the second task gains the 50 ms, although only the first was practiced. The first decision is now over at
200, and the second look at the gap plus 100, so from a gap of 100 on there is no wait.
</details>
<!-- #endregion -->

## Step 2: Search

A person looks for a target among other items. In this toy search, seeing the display and pressing the key take 400 ms, and each
item examined takes 50 ms more. Items are examined one after another, until the target is found
([section 2 of the concept page](l07_concept_attention_bottlenecks.qmd#c2-search)).

`search` simulates 4000 searches and gives their mean time. When the target is present, its position in the queue is random; when it
is absent, the whole queue is examined. `guided` is the share of the items that a guide, such as the target's color, leaves in the
queue; at 1.0 there is no guide.

```python
def search(items, present=True, guided=1.0, seed=1):
    """Mean time in ms of 4000 searches: 400, and 50 for each item examined."""
    rng = np.random.default_rng(seed)
    queue = round(items * guided)                          # what the guide leaves
    examined = rng.integers(1, queue + 1, 4000) if present else np.full(4000, queue)
    return round(float(400 + 50 * examined.mean()))

for items in [8, 16, 32]:
    print(f"{items:2} items, target present: {search(items)}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
 8 items, target present: 627
16 items, target present: 829
32 items, target present: 1233
~~~
</details>

From 8 to 32 items the time grows by 606 ms, about 25 ms for each item. This is the **slope**. It is about half of the 50 ms that one
item takes, because a target that is present is found, on average, about halfway through the queue.
<!-- #endregion -->

**(a) Before you run:** the target is absent and there are 32 items. What is the time? What is the slope from 8 to 32 items?

**(b)** A guide leaves half of the items, `guided=0.5`, and the target is present. Find the times for 8 and 32 items, and the slope.

**(c)** Now use `guided=1 / items`. What kind of search is this?

**(d)** Judge this claim: "The times grow with the number of items, so this person examined them one by one." Use the verdicts of
Lesson 3. **Fits the evidence:** it claims no more than the evidence shows. **Too strong:** a weaker version of the same claim fits
it. **Not supported:** the evidence goes against it, or is no evidence for it, and no such version is left. If it is too strong,
rewrite it.

```python
# Complete the blanks, then uncomment the lines.
# few, many = search(8, present=____), search(32, present=____)
# print("absent:", few, many, " slope:", round((many - few) / ____, 1))
#
# few, many = search(8, guided=____), search(32, guided=____)
# print("guided:", few, many, " slope:", round((many - few) / ____, 1))
#
# print("one left:", [search(items, guided=____) for items in [8, 16, 32]])
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
few, many = search(8, present=False), search(32, present=False)
print("absent:", few, many, " slope:", round((many - few) / 24, 1))

few, many = search(8, guided=0.5), search(32, guided=0.5)
print("guided:", few, many, " slope:", round((many - few) / 24, 1))

print("one left:", [search(items, guided=1 / items) for items in [8, 16, 32]])
~~~

~~~text
absent: 800 2000  slope: 50.0
guided: 526 829  slope: 12.6
one left: [450, 450, 450]
~~~

**(a)** 2000 ms: all 32 items are examined, and $400 + 50 \times 32 = 2000$. The slope is 50 ms for each item, the time of one item,
since each added item is examined.

**(b)** 526 and 829 ms, with a slope of 12.6 ms for each item, about half of the slope without a guide. The items that the guide
leaves out cost nothing.

**(c)** One item is examined, whatever the number: 450 ms each time, a slope of 0. The target stands out.

**(d)** Too strong. A version that fits: "The times are those that examining one by one would give." A person who examines several
items at a time could give times that grow in the same way.
</details>
<!-- #endregion -->

## Step 3: A change in a photograph

Two views of one photograph follow each other, and one place differs. Where is it? When the second view replaces the first directly,
the light changes only there. When a gray blank comes between them, a change is hard to find
([section 3 of the concept page](l07_concept_attention_bottlenecks.qmd#c3-change)). This step looks at the light alone.

The next cell marks 54 places in the photograph, in 6 rows of 9, each 48 by 48 points and numbered from 0. `turned` gives the
photograph with one place upside down. `signal` compares two views and gives, for each place, the mean change of its light. We turn
place 11 and go straight from one view to the other.

```python
SIZE = 48
SPOTS = [(r, c) for r in range(40, 341, 60) for c in range(40, 541, 60)]

def signal(before, after):
    """Mean change of the light in each of the 54 places."""
    change = np.abs(after - before)
    return np.array([change[r:r + SIZE, c:c + SIZE].mean() for r, c in SPOTS])

def turned(spot):
    """The photograph with one place upside down."""
    r, c = SPOTS[spot]
    view = photo.copy()
    view[r:r + SIZE, c:c + SIZE] = photo[r:r + SIZE, c:c + SIZE][::-1]
    return view

blank = np.full(photo.shape, photo.mean())
direct = signal(photo, turned(11))
print("places:", len(SPOTS), " places that change:", (direct > 0).sum())
print("largest signal at place", direct.argmax(), "with", direct.max().round(1))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
places: 54  places that change: 1
largest signal at place 11 with 53.6
~~~
</details>

Without a blank, place 11 is the only one of the 54 whose light changes. Whoever goes to the largest signal goes straight to it.
<!-- #endregion -->

**(a) Before you run:** a gray blank, `blank`, now comes between the two views. When the blank gives way to the changed photograph,
is the signal of place 11 still the largest? How many places have a larger one?

**(b)** Turn each of the 54 places, one at a time. How often is the turned place the largest signal without the blank, and how often
after it?

**(c)** A viewer holds 4 places at each look, compares them after the blank, and never repeats a place. The changed place may be any
of the 54. What is the mean number of looks until it is among those held?

**(d)** Judge: "The change is missed because the blank blinds the eye for a moment."

```python
# Complete the blanks, then uncomment the lines.
# after = signal(____, turned(11))
# print("place 11:", after[11].round(1), " places with more:",
#       (after > after[____]).sum())
#
# without = sum(signal(photo, turned(s)).argmax() == s for s in range(54))
# behind = sum(signal(____, turned(s)).argmax() == s for s in range(54))
# print("largest without the blank:", without, " after it:", behind)
#
# print("looks: %.1f" % np.ceil(np.arange(1, 55) / ____).mean())
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
after = signal(blank, turned(11))
print("place 11:", after[11].round(1), " places with more:",
      (after > after[11]).sum())

without = sum(signal(photo, turned(s)).argmax() == s for s in range(54))
behind = sum(signal(blank, turned(s)).argmax() == s for s in range(54))
print("largest without the blank:", without, " after it:", behind)

print("looks: %.1f" % np.ceil(np.arange(1, 55) / 4).mean())
~~~

~~~text
place 11: 82.6  places with more: 20
largest without the blank: 54  after it: 1
looks: 7.3
~~~

**(a)** No: 20 places have a larger one. From the blank to the photograph the light changes in every place, turned or not, and the
signal of place 11 is one among 54.

**(b)** 54 of 54 without the blank and 1 of 54 after it. A place turned upside down has the same points in another order, so its mean
difference from the uniform gray stays the same. After the blank the same place is therefore always the largest, whichever one was
turned, and it is the turned one a single time.

**(c)** 7.3 looks. The first four places need one look, the next four a second one, and so on: the code takes the mean over the 54.

**(d)** Not supported. No eye is in this model, and the change is already lost in the light: the blank makes a signal in every place.
</details>
<!-- #endregion -->

## Step 4: How many are held?

Eight colored squares are shown and go away. Then one is asked about: has its color changed? A person who holds 4 of them knows the
answer for those four. For the others she guesses, and says "changed" in a fixed share of the times
([section 3 of the concept page](l07_concept_attention_bottlenecks.qmd#c3-held)).

`answers` simulates 100,000 trials with a change and as many without one. It gives two shares: the **hits**, "changed" when the
square had changed, and the **false alarms**, "changed" when it had not. Hits come from squares held and from guesses, false alarms
from guesses only. The number held is then estimated by

$$K = \text{items} \times (\text{hits} - \text{false alarms}).$$

```python
def answers(items, held=4, guess=0.3, trials=100000, seed=2):
    """Shares of "changed": when the item had changed (hits), when not."""
    rng = np.random.default_rng(seed)
    known = rng.random((2, trials)) < held / items         # is the item held?
    guessed = rng.random((2, trials)) < guess
    hits = (known[0] | guessed[0]).mean()
    false = (~known[1] & guessed[1]).mean()
    return float(hits), float(false)

hits, false = answers(8)
print("hits %.2f  false alarms %.2f  K = %.1f" % (hits, false, 8 * (hits - false)))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
hits 0.65  false alarms 0.15  K = 4.0
~~~
</details>

She holds half of the squares and guesses "changed" in 0.3 of the other half, which is 0.15 of the trials. Those guesses are in the
hits and in the false alarms, so the difference takes them out: 0.50 of 8 squares, 4.
<!-- #endregion -->

**(a) Before you run:** she now guesses "changed" more often, `guess=0.7`. Do the hits rise? Does $K$?

**(b)** Compute $K$ for 2, 4, 8 and 16 items, with the default guess of 0.3. When does the test not measure the 4?

**(c)** With the guess of (a), judge: "She answers 'changed' correctly in 85% of the changes, so she holds 85% of the squares."

```python
# Complete the blanks, then uncomment the lines.
# hits, false = answers(8, guess=____)
# print("hits %.2f  false alarms %.2f  K = %.1f"
#       % (hits, false, 8 * (hits - false)))
#
# for items in [2, 4, 8, 16]:
#     hits, false = answers(____)
#     print(f"{items:2} items: K = {____ * (hits - false):.1f}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
hits, false = answers(8, guess=0.7)
print("hits %.2f  false alarms %.2f  K = %.1f"
      % (hits, false, 8 * (hits - false)))

for items in [2, 4, 8, 16]:
    hits, false = answers(items)
    print(f"{items:2} items: K = {items * (hits - false):.1f}")
~~~

~~~text
hits 0.85  false alarms 0.35  K = 4.0
 2 items: K = 2.0
 4 items: K = 4.0
 8 items: K = 4.0
16 items: K = 4.0
~~~

**(a)** The hits rise, from 0.65 to 0.85, and the false alarms rise as much, from 0.15 to 0.35. $K$ stays at 4.0: she holds no more
than before.

**(b)** 2.0, 4.0, 4.0 and 4.0. With 2 items the test does not measure the 4: $K$ cannot be more than the number of items shown. From 4
items on it gives about 4.

**(c)** Not supported. The hits include her guesses. She holds 4 of the 8 squares, half.
</details>
<!-- #endregion -->

## Step 5: Sensitivity, criterion, lapses

A watcher looks at a screen for a long time and says "signal" when the evidence reaches a criterion. The model has two bell curves of
the same SD, one for the moments without a signal and one for those with it; real scores need not look like that
([section 4 of the concept page](l07_concept_attention_bottlenecks.qmd#c4-watch)). The **sensitivity** $d'$ is the distance between
the two curves, in SDs. The **criterion** $c$ is measured from the midpoint between them: 0 is the middle, and a higher $c$ is
stricter. With $z_H$ and $z_F$ for the $z$ of the hits and of the false alarms,

$$d' = z_H - z_F, \qquad c = -\frac{z_H + z_F}{2}.$$

`shares` goes from $d'$ and $c$ to the two shares, and `measures` goes back. In SciPy, `norm.cdf` gives the share of a bell curve below
a $z$, and `norm.ppf` the $z$ that has a given share below it.

```python
def shares(d, c):
    """Hits and false alarms of a watcher with sensitivity d and criterion c."""
    return float(norm.cdf(d / 2 - c)), float(norm.cdf(-d / 2 - c))

def measures(hits, false):
    """Sensitivity and criterion, back from the two shares."""
    high, low = float(norm.ppf(hits)), float(norm.ppf(false))
    return round(high - low, 2), round(-(high + low) / 2, 2)

print("hits and false alarms: %.3f %.3f" % shares(3, 0))
print("sensitivity and criterion: %.2f %.2f" % measures(*shares(3, 0.5)))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
hits and false alarms: 0.933 0.067
sensitivity and criterion: 3.00 0.50
~~~
</details>

With $d' = 3$ and the criterion in the middle, 93% of the signals are reported, and 7% of the moments without one get a false alarm.
The second line starts from $d' = 3$ and $c = 0.5$, goes to the shares and comes back to the same two numbers.
<!-- #endregion -->

**(a) Before you run:** a watcher keeps $d' = 3$ while the criterion rises: 0, 0.5 and 1. Do the hits fall? Do the false alarms?

**(b)** Another watcher starts with 0.75 hits and 0.12 false alarms, and later has 0.55 and 0.12. Use `measures` for both. What
changed?

**(c)** A third one keeps $d' = 3$ and $c = 0$ whenever he looks. But in 1 of 5 cases he is not looking, and then he says nothing. So
both shares are multiplied by 0.8. What do $d'$ and $c$ seem to do?

**(d)** Judge, for the watcher of (c): "$d'$ fell, so the signals look less clear to him."

```python
# Complete the blanks, then uncomment the lines.
# for c in [0, 0.5, 1]:
#     hits, false = shares(____, c)
#     print(f"criterion {c}: hits {hits:.3f}  false alarms {false:.3f}")
#
# print("first:", measures(0.75, 0.12), " later:", measures(____, ____))
#
# kept = [____ * s for s in shares(3, 0)]
# print("with lapses:", measures(*kept))
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
for c in [0, 0.5, 1]:
    hits, false = shares(3, c)
    print(f"criterion {c}: hits {hits:.3f}  false alarms {false:.3f}")

print("first:", measures(0.75, 0.12), " later:", measures(0.55, 0.12))

kept = [0.8 * s for s in shares(3, 0)]
print("with lapses:", measures(*kept))
~~~

~~~text
criterion 0: hits 0.933  false alarms 0.067
criterion 0.5: hits 0.841  false alarms 0.023
criterion 1: hits 0.691  false alarms 0.006
first: (1.85, 0.25)  later: (1.3, 0.52)
with lapses: (2.28, 0.47)
~~~

**(a)** Both fall: the hits from 0.933 to 0.841 and 0.691, the false alarms from 0.067 to 0.023 and 0.006. When only the criterion
rises, he misses more and also gives fewer false alarms.

**(b)** $d'$ falls from 1.85 to 1.30, and $c$ rises from 0.25 to 0.52. He is less sensitive, and stricter by about half of that. The
false alarms did not move, so a stricter criterion alone does not explain the fall in hits.

**(c)** $d'$ seems to fall from 3 to 2.28, and $c$ to rise from 0 to 0.47. Neither changed while he looked.

**(d)** Too strong. A version that fits: "Over the whole watch he separates signals less well." Lapses can do that, with signals as
clear as before whenever he looks.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: One at a time, or shared?

Run Step 1 first: you need `second`. The next cell is given. `shared` is the rival model, in which both decisions can run at once and
share one capacity ([section 1 of the concept page](l07_concept_attention_bottlenecks.qmd#c1-share)). `part` is the first task's
part of the capacity while both run; a decision that runs alone has all of it. The tasks and their times are those of Step 1. The
function gives both responses, each timed from its own signal.

```python
def shared(gap, part=0.5):
    """Both responses, in ms, when two decisions share one capacity."""
    left, end, t = [150, 200], [0, 0], 100                 # work left; time in ms
    while max(left) > 0:
        first, other = left[0] > 0, left[1] > 0 and t >= gap + 100
        speed = [part, 1 - part] if first and other else [first, other]
        t += 1
        for task in range(2):
            if left[task] > 0:
                left[task] -= speed[task]
                end[task] = t
    return end[0] + 100, end[1] + 100 - gap

print("gap 300, first and second response:", shared(300))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
gap 300, first and second response: (350, 400)
~~~
</details>

At a gap of 300 the first decision is over before the second begins. Nothing is shared, and each task takes its time alone.
<!-- #endregion -->

**(a)** For gaps 0, 50, 100, 150 and 300, find both responses with `part=0.5`, and with one decision at a time. In that model the first
response is always 350. Make the table.

**(b)** Which response tells the two models apart, and at which gaps?

**(c)** Try `part=1`. Which model is that? And what does `part=0.75` give at gap 0?

**(d)** Judge, with the verdicts of Step 2: "The second response comes later the shorter the gap, so decisions are made strictly one at
a time."

**Hint:** print one row for each gap, with both models side by side, each as (first, second).

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("gap  shared      one at a time")
for gap in [0, 50, 100, 150, 300]:
    print(f"{gap:3} ", shared(gap), (350, second(gap)))

print("part 1:")
for gap in [0, 50, 100, 150, 300]:
    print(f"{gap:3} ", shared(gap, part=1))
print("part 0.75, gap 0:", shared(0, part=0.75))
~~~

~~~text
gap  shared      one at a time
  0  (500, 550) (350, 550)
 50  (450, 500) (350, 500)
100  (400, 450) (350, 450)
150  (350, 400) (350, 400)
300  (350, 400) (350, 400)
part 1:
  0  (350, 550)
 50  (350, 500)
100  (350, 450)
150  (350, 400)
300  (350, 400)
part 0.75, gap 0: (400, 550)
~~~

**(a)** Each pair is (first, second). With shared capacity the first response takes 500, 450, 400, 350 and 350 ms. The second takes the
same as with one decision at a time, at all five gaps.

**(b)** The first response, at gaps under 150. From 150 on the first decision is over when the second begins, and the models agree.

**(c)** With `part=1` the first task takes the whole capacity until its decision is over: this is one decision at a time. With
`part=0.75`, at gap 0, the responses are 400 and 550 ms: the first comes later than 350, but less so than with equal parts.

**(d)** Too strong. A version that fits: "The second response behaves as it would if decisions were made one at a time." Sharing
predicts the same second response, so this finding alone cannot tell which model is right.
</details>
<!-- #endregion -->

### Exercise 2: How far apart is far enough?

Run Setup first: you need `norm`. The scores here say how much a child's reaction times vary, in SDs from the mean of children
without ADHD. In the published studies the mean of children with ADHD is 0.76 SD higher
([section 4 of the concept page](l07_concept_attention_bottlenecks.qmd#c4-groups) has the source; "children" stands for children and
adolescents). Suppose that 5 children in 100 have ADHD, a round value. As in Step 5, the model has two bell curves of the same SD, and
real scores need not.

The next cell is given. For a line on the score, `beyond` gives three numbers: the share of children without ADHD beyond the line, the
share of those with it, and the probability that a child beyond the line has ADHD. `apart` is the difference between the two means, in
SDs, and `prior` the share of children with ADHD.

```python
def beyond(line, apart=0.76, prior=0.05):
    """Shares beyond the line, without and with it; the condition's probability."""
    without, with_it = float(1 - norm.cdf(line)), float(1 - norm.cdf(line - apart))
    odds = with_it / without * prior / (1 - prior)
    return without, with_it, odds / (1 + odds)

print("line at 0: %.3f %.3f %.3f" % beyond(0))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
line at 0: 0.500 0.776 0.076
~~~
</details>

A line at the mean of the children without ADHD has half of them beyond it, and 78% of those with ADHD. A child beyond it has ADHD with
a probability of about 8%, not much over the 5% from before.
<!-- #endregion -->

**(a)** With the defaults, put the line at 1, 2 and 3. What does a stricter line gain, and what does it lose?

**(b)** Keep the line at 2 and the same prior, and make `apart` 1, 2, 3 and 4. From which of these on is a child beyond the line more
likely to have ADHD than not?

**(c)** An invented clinic: half of its children have ADHD, and the others have other conditions. Between these two groups the
published difference is only 0.25 SD, and it is for children only. The line is 1 SD above the mean of the children with other
conditions. What is the probability of ADHD before the test, and what is it for a child beyond the line?

**(d)** Judge, and rewrite if it is too strong: "The difference between the groups is established, so the test can be used to
diagnose."

**Hint:** in (c) both `apart` and `prior` change.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for line in [1, 2, 3]:
    print(f"line at {line}:", "%.3f %.3f %.2f" % beyond(line))

for apart in [1, 2, 3, 4]:
    print(f"apart {apart}: %.2f" % beyond(2, apart=apart)[2])

print("clinic: %.3f %.3f %.2f" % beyond(1, apart=0.25, prior=0.5))
~~~

~~~text
line at 1: 0.159 0.405 0.12
line at 2: 0.023 0.107 0.20
line at 3: 0.001 0.013 0.33
apart 1: 0.27
apart 2: 0.54
apart 3: 0.66
apart 4: 0.69
clinic: 0.159 0.227 0.59
~~~

**(a)** It gains probability: 12%, then 20%, then 33%. It loses the children it should find: beyond the line at 1 are 0.405 of those
with ADHD, at 2 only 0.107, and at 3 only 0.013. At 3 nearly all of them are missed.

**(b)** From 2 on: the probabilities are 27%, 54%, 66% and 69%. The published difference, 0.76, is less than half of that.

**(c)** Before the test it is one half, 50%. Beyond the line it is 0.59.

**(d)** Not supported. The difference is one of groups, and a diagnosis is about one child. With the published difference and 5 in 100,
most children beyond each line of (a) have no ADHD, and most of those who have it are on the usual side. In the clinic the probability
only moves from 50% to 59%.
</details>
<!-- #endregion -->

## Summary

- With one decision at a time, the second response waits at short gaps. A delay before the decision can hide in the wait; a delay
  in the decision does not.
- A target that stands out has a slope near 0. A slope above 0 is what examining one by one would give, but it does not prove it.
- After a blank the light changes in every place, and the largest signal no longer shows where the change is.
- Hits alone include guesses. Taking the false alarms away gives an estimate of how many items are held, if enough are shown.
- A fall in hits can come from the sensitivity, from the criterion or from moments of not looking.
- A model that explains the second response may have a rival that explains it equally well. The first response told these two apart.
- An established difference between groups can say little about one person.
- To practice by hand, go to the [exercise page](l07_exercises_attention_bottlenecks.qmd). Lesson 8 goes on to how the
  senses work together, and to pain.
