---
title: "Lab: Neural Coding, Inference, and Evidence: How Much a Signal or a Study Shows"
unit: "I"
lesson: 4
type: lab
tags: [neural coding, Bayes' rule, artificial unit, confounding, statistical power, EEG, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Neural Coding, Inference, and Evidence: How Much a Signal or a Study Shows

**Goal:** read spikes, turn them into a probability, and let a small unit learn to do the same; then see how a third cause
can make a difference between two groups, and try a reader of brain signals on a real recording. This lab goes with the
concept page
[Neural Coding, Inference, and Evidence: How Much a Signal or a Study Shows](l04_concept_neural_coding_evidence.qmd),
which has the sources of what is said here about real brains.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: each one uses what the cells above it made. Setup and Steps 1, 2 and 4 go with the class; Steps 3 and 5 and the two exercises of *Your Turn* are for later. Where a question says "before you run", write your answer down first.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u01_foundations/l04_lab_neural_coding_evidence.ipynb)

## Setup

The lab starts from two **invented neurons**. Each fires some spikes after a touch on the left or on the right, and we
watch them for 200 ms. The next cell writes down when each spike came, in ms from the start of the touch.

- **There is nothing to install.** The lab uses only NumPy, which Colab has.
- **Only Step 5 and Exercise 2 download something:** two files a person, of about 1.3 megabytes each.

```python
import urllib.request
from pathlib import Path

import numpy as np

# when each neuron fired, in ms from the start of a touch
SPIKES = {("neuron 1", "left"): [20, 60, 100, 140, 180],
          ("neuron 1", "right"): [90, 170],
          ("neuron 2", "left"): [45, 110, 170],
          ("neuron 2", "right"): [70, 120, 160]}

print(len(SPIKES), "lists of spike times")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
4 lists of spike times
~~~
</details>

Each key of `SPIKES` is a pair, a neuron and a side: `SPIKES[("neuron 2", "left")]` is the list of neuron 2 after a touch
on the left.
<!-- #endregion -->

## Step 1: Two readings of the same spikes

A reader can use the same spikes in two ways ([section 1 of the concept page](l04_concept_neural_coding_evidence.qmd#c1-codes)):
**how many** came, as a rate in spikes a second, or **how soon** the first one came. The next cell computes both, for each
neuron and each side. Look for a neuron whose two sides differ in one reading and not in the other.

```python
def rate(spikes, until=200):
    """Spikes a second, counted from the touch until that time (ms)."""
    return 1000 * sum(t < until for t in spikes) / until

for (neuron, side), spikes in SPIKES.items():
    print(neuron, side, "rate", rate(spikes), "first spike", min(spikes))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
neuron 1 left rate 25.0 first spike 20
neuron 1 right rate 10.0 first spike 90
neuron 2 left rate 15.0 first spike 45
neuron 2 right rate 15.0 first spike 70
~~~
</details>

For neuron 1 both readings separate the sides. Neuron 2 has the same rate, 15 spikes a second, after both touches: over the
200 ms its count says nothing about the side. Its first spike does: 45 ms after a left touch, 70 ms after a right one.
<!-- #endregion -->

**(a) Before you run:** neuron 2 has the same rate after both touches. If the reader waits only 50 ms, can the count tell the
sides apart?

**(b)** Check with `rate(spikes, until=50)` for the four lists.

**(c)** The reader does not know when the touch began. In one left touch, every spike comes 25 ms later than in the list. At
what time is neuron 2's first spike? What would the reader take it for? What can still tell the side?

```python
# (b) and (c) Complete the blanks, then uncomment the lines.
# for (neuron, side), spikes in SPIKES.items():
#     print(neuron, side, "rate in 50 ms", rate(spikes, until=____))
# print("neuron 2, 25 ms late:", min(SPIKES[("neuron 2", "left")]) + ____)
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
for (neuron, side), spikes in SPIKES.items():
    print(neuron, side, "rate in 50 ms", rate(spikes, until=50))
print("neuron 2, 25 ms late:", min(SPIKES[("neuron 2", "left")]) + 25)
~~~

~~~text
neuron 1 left rate in 50 ms 20.0
neuron 1 right rate in 50 ms 0.0
neuron 2 left rate in 50 ms 20.0
neuron 2 right rate in 50 ms 0.0
neuron 2, 25 ms late: 70
~~~

**(a) and (b)** Yes. Left and right give $(20, 0)$ spikes a second in neuron 1, and $(20, 0)$ in neuron 2 too. In a window
that short, the count says only whether the first spike has come. So here the two readings are almost one.

**(c)** At 70 ms, which is when neuron 2's first spike comes after a right touch. A reader that uses this time alone would
take it for a right touch. The order of the two neurons can still tell: the delay is the same for both, so neuron 1 still
fires before neuron 2, as after a left touch. After a right touch neuron 2 is first.
</details>
<!-- #endregion -->

## Step 2: From spikes to a probability

The same two neurons, over many touches. Each response is now "many" or "few" spikes. Neuron 1 gives "many" after 80% of the
left touches and 20% of the right ones; neuron 2, after 75% and 25%. So "many" is $\frac{80}{20} = 4$ times as probable
after a left touch in neuron 1, and 3 times in neuron 2; these are the **likelihood ratios**. For "few" they are
$\frac{1}{4}$ and $\frac{1}{3}$.

`posterior` takes the probability of a left touch before the response and the ratios of the responses. It
multiplies the odds by each ratio and turns the result back into a probability
([Bayes' rule, in section 1 of the concept page](l04_concept_neural_coding_evidence.qmd#c1-bayes)). The star in `*ratios`
lets it take one ratio, or two, or more. The next cell uses it with two priors: half of the touches on the left, and 1 in 5.

```python
def posterior(prior, *ratios):
    """Bayes' rule: the odds before times each likelihood ratio."""
    odds = prior / (1 - prior)
    for ratio in ratios:
        odds = odds * ratio
    return odds / (1 + odds)

for prior in (0.5, 0.2):
    print("prior", prior)
    print("  neuron 1 many:", round(posterior(prior, 4), 2))
    print("  both many:    ", round(posterior(prior, 4, 3), 2))
    print("  many, few:    ", round(posterior(prior, 4, 1 / 3), 2))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
prior 0.5
  neuron 1 many: 0.8
  both many:     0.92
  many, few:     0.57
prior 0.2
  neuron 1 many: 0.5
  both many:     0.75
  many, few:     0.25
~~~
</details>

The same "many" from neuron 1 leaves the reader at 0.80 when half of the touches are on the left, and at 0.50 when only 1 in
5 are. The response did not change; the starting point did.
<!-- #endregion -->

Multiplying the ratios is allowed here because the responses are independent for a given side. To see what
happens when they are not, the next cell simulates touches with **three** neurons. Neuron 3 is as good as neuron 1. With
`copy=False` it is independent of the others; with `copy=True` it repeats what neuron 1 says. In the code, `left[:, None]`
turns `left` into a column, so that `np.where` gives each touch its own row of three chances of "many", the row for left or the
row for right.

```python
def touches(n, prior, seed, copy=False):
    """n touches: was it left?, and three neurons, 1 for many and -1 for few."""
    rng = np.random.default_rng(seed)
    left = rng.random(n) < prior
    chance = np.where(left[:, None], [0.8, 0.75, 0.8], [0.2, 0.25, 0.2])
    many = rng.random((n, 3)) < chance
    if copy:
        many[:, 2] = many[:, 0]                # neuron 3 repeats neuron 1
    return left, np.where(many, 1, -1)

left, x = touches(20000, 0.5, seed=1)
print("left:", left[:4], "first touch:", x[0])
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
left: [False False  True False] first touch: [-1 -1 -1]
~~~
</details>

`left` says, for each touch, whether it was on the left. Each row of `x` is one touch, with 1 for "many" and $-1$ for
"few". The first touch was on the right, and all three neurons said "few".
<!-- #endregion -->

**(a) Before you run a new cell:** half of the touches are on the left. Neuron 1 says "few" and neuron 2 says "many". Is the
probability of a left touch below or above one half? Check with `posterior`.

**(b)** Simulate 20000 touches, half on the left, with `seed=1`, and again with `copy=True`. Among the touches after which
neurons 1 and 3 both said "many", what share was on the left? Compare each share with `posterior` given the ratio 4 once,
and given it twice.

```python
# (a) and (b) Complete the blanks, then uncomment the lines.
# print("few, many:", round(posterior(0.5, ____, 3), 2))
# for copy in (False, True):
#     left, x = touches(20000, 0.5, seed=1, copy=copy)
#     both = (x[:, 0] == 1) & (x[:, ____] == 1)
#     print("copy:" if copy else "independent:", f"{left[both].mean():.2f}")
# print("ratio 4 once: ", f"{posterior(0.5, 4):.2f}")
# print("ratio 4 twice:", f"{posterior(0.5, ____, ____):.2f}")
```

<!-- #region -->
<details><summary>Answers to (a) and (b)</summary>

~~~python
print("few, many:", round(posterior(0.5, 1 / 4, 3), 2))
for copy in (False, True):
    left, x = touches(20000, 0.5, seed=1, copy=copy)
    both = (x[:, 0] == 1) & (x[:, 2] == 1)
    print("copy:" if copy else "independent:", f"{left[both].mean():.2f}")
print("ratio 4 once: ", f"{posterior(0.5, 4):.2f}")
print("ratio 4 twice:", f"{posterior(0.5, 4, 4):.2f}")
~~~

~~~text
few, many: 0.43
independent: 0.94
copy: 0.80
ratio 4 once:  0.80
ratio 4 twice: 0.94
~~~

**(a)** Below: 0.43. The two neurons disagree, and neuron 1 is the more telling of the two: its "few" divides the odds by 4,
while the "many" of neuron 2 multiplies them by 3.

**(b)** With an independent neuron 3 the share is 0.94, near the ratio used twice. With a copy it is 0.80, near the ratio
used once: the copy added nothing. A reader that used the ratio twice for a copy would be too sure
([the same witness twice, in section 1 of the concept page](l04_concept_neural_coding_evidence.qmd#c1-copies)).
</details>
<!-- #endregion -->

## Step 3: A unit learns to weigh

An **artificial unit** multiplies each input by a weight, adds the products and a bias, and turns the sum into a number
between 0 and 1 ([section 2 of the concept page](l04_concept_neural_coding_evidence.qmd#c2-unit)). Here the inputs are the
neurons' responses, 1 or $-1$, and the answer is to be read as the probability of a left touch.

Nobody gives the unit the ratios. `train` starts with every weight at zero and tells the unit the right answer (the
**target**: 1 for left, 0 for right). For one touch, the learning rule changes each weight by step times error times input,
where the error is the target minus the unit's answer; the bias changes by step times error. In each round, `train` moves
the weights by the mean of that change over all the touches: `error @ x` adds up error times input over the touches, for each
input, and `len(x)` is the number of touches.

The next cell trains a unit on neurons 1 and 2, over 20000 simulated touches, 1 in 5 on the left. Beside the result it
prints the weights that make the unit compute Bayes' rule: $\ln 4$ and $\ln 3$, with the bias $\ln \frac{1}{4}$, the
logarithm of the odds before.

```python
def unit(x, w, b):
    return 1 / (1 + np.exp(-(x @ w + b)))

def train(x, target, rounds=2000, step=0.5):
    """Start from zero; in each round move the weights by the mean error."""
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(rounds):
        error = target - unit(x, w, b)
        w = w + step * error @ x / len(x)
        b = b + step * error.mean()
    return w, b

left, x = touches(20000, 0.2, seed=1)
w, b = train(x[:, :2], left)
print("learned:  ", w.round(2), round(b, 2))
print("by Bayes: ", np.log([4, 3]).round(2), round(np.log(1 / 4), 2))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
learned:   [1.39 1.14] -1.37
by Bayes:  [1.39 1.1 ] -1.39
~~~
</details>

From examples alone, the unit came close to the weights of Bayes' rule. They are not equal, because the unit saw a sample of
touches and not the exact percentages. The negative bias holds what it learned about how rare a left touch is.
<!-- #endregion -->

For (c), and again in Step 5, a claim gets one of three **verdicts**. It **fits the evidence** if it claims no more than the
evidence shows. It is **too strong** if a weaker version of the same claim fits. It is **not supported** if the evidence
goes against it, or is no evidence for it, and no such version is left.

**(a) By hand:** one step from zero, with target 1, inputs $-1$ and $1$, and step $\frac{1}{2}$. What are the two weights and
the bias? Then check with `train`.

**(b) Before you run:** train on all three inputs, with 20000 touches, half on the left, `seed=1` and `copy=True`, so that
neuron 3 repeats neuron 1. What weights will neurons 1 and 3 get?

**(c)** Judge this claim: "The unit found the weights of Bayes' rule, so real neurons use Bayes' rule."

```python
# (a) and (b) Complete the blanks, then uncomment the lines.
# w, b = train(np.array([[-1, 1]]), np.array([1]), rounds=____)
# print("one step:   ", w.round(2), round(b, 2))
# left, x = touches(20000, 0.5, seed=1, copy=____)
# w, b = train(x, left)
# print("with a copy:", w.round(2), round(b, 2))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
w, b = train(np.array([[-1, 1]]), np.array([1]), rounds=1)
print("one step:   ", w.round(2), round(b, 2))
left, x = touches(20000, 0.5, seed=1, copy=True)
w, b = train(x, left)
print("with a copy:", w.round(2), round(b, 2))
~~~

~~~text
one step:    [-0.25  0.25] 0.25
with a copy: [0.69 1.09 0.69] 0.03
~~~

**(a)** With every weight at zero the sum is 0 and the answer is $\frac{1}{2}$, so the error is $\frac{1}{2}$. The weights
become $(-0.25, 0.25)$ and the bias $\frac{1}{4}$: each change is $\frac{1}{2} \cdot \frac{1}{2}$, with the sign of its
input.

**(b)** The weights of neurons 1, 2 and 3 are $(0.69, 1.09, 0.69)$. Neurons 1 and 3 always say the same, so the rule changes
their weights alike, and the two share $\ln 4$, about 1.39. Their evidence counts once, as it should.

**(c)** Not supported. The run shows what a unit can learn when it is told the right answer each time. No neuron was
measured, so it is no evidence about what neurons do
([is the unit a neuron?](l04_concept_neural_coding_evidence.qmd#c2-brain)).
</details>
<!-- #endregion -->

## Step 4: Hold age equal, or toss a coin

Suppose that people who do puzzles have better memory scores. Do the puzzles help? The next cell simulates 2000 invented
people by a rule that we wrote ourselves, so here we know the answer. The score falls with age, the young do more puzzles, and doing puzzles adds `effect`
points, which is 0 here. Age is a **confounder**: a third cause, of both the puzzles and the score
([section 4 of the concept page](l04_concept_neural_coding_evidence.qmd#c4-cause)).

`gap` is the mean score with puzzles minus the mean score without. The cell prints it for everyone together, and then inside
groups of ten years of age, where ages are nearly equal.

```python
def people(n, seed, randomized=False, effect=0):
    """n invented people: age, puzzles or not, memory score."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(20, 80, n)
    chance = 0.5 if randomized else (90 - age) / 80      # the young do more
    puzzles = rng.random(n) < chance
    return age, puzzles, 40 - 0.2 * age + effect * puzzles + rng.normal(0, 3, n)

def gap(puzzles, score):
    return score[puzzles].mean() - score[~puzzles].mean()

age, puzzles, score = people(2000, seed=2)
print("all together:", round(gap(puzzles, score), 1))
for low in range(20, 80, 10):
    group = (age >= low) & (age < low + 10)
    print(low, "to", low + 9, round(gap(puzzles[group], score[group]), 1))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
all together: 3.2
20 to 29 0.2
30 to 39 0.4
40 to 49 0.2
50 to 59 0.1
60 to 69 0.5
70 to 79 -0.6
~~~
</details>

All together, the people who do puzzles score 3.2 points more, though the puzzles do nothing here. Inside the groups most
of that gap is gone: what looked like an effect of the puzzles came from age.
<!-- #endregion -->

The last gap, $-0.6$, is the largest inside a group, and it points the other way. How many people is it based on? `group` still
holds the last ten years.

```python
print(puzzles[group].sum(), "of", group.sum())
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
54 of 338
~~~
</details>

Few people of that age do puzzles, 54 of 338, and the mean of a small group moves more by chance. No effect was put in, so
the $-0.6$ is chance.
<!-- #endregion -->

**(a) Before you run a new cell:** with `randomized=True`, a coin decides who does puzzles. What will the gap be, all
together? Use `seed=2`, as in the cell.

**(b)** Now let the puzzles help: `effect=2`. What is the gap, all together, when people choose, and with the coin? Which of
the two can be believed without knowing the ages?

```python
# (a) and (b) Complete the blanks, then uncomment the lines.
# for effect in (0, ____):
#     for randomized in (False, ____):
#         age, puzzles, score = people(2000, 2, randomized, effect)
#         who = "coin:  " if randomized else "choice:"
#         print("effect", effect, who, round(gap(puzzles, score), 1))
```

<!-- #region -->
<details><summary>Answers to (a) and (b)</summary>

~~~python
for effect in (0, 2):
    for randomized in (False, True):
        age, puzzles, score = people(2000, 2, randomized, effect)
        who = "coin:  " if randomized else "choice:"
        print("effect", effect, who, round(gap(puzzles, score), 1))
~~~

~~~text
effect 0 choice: 3.2
effect 0 coin:   0.2
effect 2 choice: 5.2
effect 2 coin:   2.2
~~~

**(a)** Near 0: it is 0.2. A coin does not look at age, so the two groups have nearly the same mean age, and age no
longer makes a gap, except by chance.

**(b)** When people choose, the gap is 5.2: the 2 that we put in, on top of the 3.2 that was there without any effect. With the coin it is 2.2,
near the 2 that we put in. The coin's gap is the one to believe without knowing the ages. By the argument of
[section 4 of the concept page](l04_concept_neural_coding_evidence.qmd#c4-cause), a coin also balances, on average, the
causes that were there before it and that nobody thought of measuring. This run does not show that: the only third cause in
our rule is age.
</details>
<!-- #endregion -->

## Step 5: Read the eyes from the rhythm

In Lesson 3, one person's rhythm from 8 to 12 cycles a second grew when the eyes were closed. Can a unit use it to
tell closed eyes from open ones, on pieces of the recording that it has not seen?

- **The data:** the *EEG Motor Movement/Imagery Dataset*, version 1.0.0 (Schalk, 2009), at
  [PhysioNet](https://doi.org/10.13026/C28G6P), under the Open Data Commons Attribution License 1.0. Each person has one
  minute at rest with the eyes open (run 1) and one with the eyes closed (run 2). The cell downloads person 1's two files.
- **`at_oz`** reads one electrode, Oz, at the back of the head.
- **`strength`** cuts the minute into 30 pieces of 2 s and gives, for each piece, the logarithm of the power in a band of
  rhythms, from 8 to 12 cycles a second unless told otherwise.
- **`reader`** trains the unit of Step 3 on pieces of both kinds, with this one number as its input. It first rescales the
  number: it subtracts the mean of the training pieces and divides by their standard deviation. It returns a function
  that says `True` for "closed", when the unit's answer is over 0.5.

The unit learns from pieces 1 to 15 of each minute and is tried on pieces 16 to 30. The cell needs the cells of Setup and
Steps 2 and 3. If PhysioNet does not answer, run the cell again.

```python
URL = "https://physionet.org/files/eegmmidb/1.0.0"
SIZE = 1275936                       # bytes in each of these files

def at_oz(person, run):
    """One minute of EEG at Oz (Lesson 3's files), 160 values a second."""
    name = f"S{person:03d}R{run:02d}.edf"
    path = Path("/tmp") / name
    if not path.exists() or path.stat().st_size != SIZE:
        urllib.request.urlretrieve(f"{URL}/S{person:03d}/{name}", path)
    raw = path.read_bytes()
    names = [raw[256 + 16 * i:272 + 16 * i].decode().strip(" .") for i in range(64)]
    values = np.frombuffer(raw, "<i2", offset=256 * 66)
    start = names.index("Oz") * 160
    return values.reshape(int(raw[236:244]), -1)[:, start:start + 160].ravel()

def strength(person, run, low=8, high=12):
    """At Oz, for each piece of 2 s: the logarithm of the power in a band."""
    pieces = at_oz(person, run)[:30 * 320].reshape(30, 320)
    pieces = (pieces - pieces.mean(axis=1, keepdims=True)) * np.hanning(320)
    rhythm = np.fft.rfftfreq(320, 1 / 160)
    power = np.abs(np.fft.rfft(pieces)) ** 2
    return np.log(power[:, (rhythm >= low) & (rhythm <= high)].sum(axis=1))

def reader(opened, closed):
    """Train a unit on pieces of both kinds; the result says True for closed."""
    x = np.concatenate([opened, closed])
    mean, sd = x.mean(), x.std()
    target = np.repeat([0, 1], [len(opened), len(closed)])
    w, b = train(((x - mean) / sd)[:, None], target)
    return lambda pieces: unit(((pieces - mean) / sd)[:, None], w, b) > 0.5

opened, closed = strength(1, run=1), strength(1, run=2)
reads = reader(opened[:15], closed[:15])
print("new pieces, open, read as open:    ", (~reads(opened[15:])).sum(), "of 15")
print("new pieces, closed, read as closed:", reads(closed[15:]).sum(), "of 15")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
new pieces, open, read as open:     15 of 15
new pieces, closed, read as closed: 14 of 15
~~~
</details>

The unit reads 29 of the 30 new pieces right. What that number means depends on what it is compared with, and on what else
differs between the two minutes.
<!-- #endregion -->

**(a) Before you run:** a reader that always answers "open" gets how many of the 30 new pieces right?

**(b)** Someone says: "Each state is one recording, so anything that differs between the two minutes would do." Test one
version of this: train and try a reader in the same way, with `low=4, high=7`.

**(c)** Judge this claim with the verdicts of Step 3: "The unit reads whether a person's eyes are closed."

```python
# (b) Complete the blanks, then uncomment the lines.
# slow_open = strength(1, run=1, low=____, high=____)
# slow_closed = strength(1, run=2, low=____, high=____)
# slow = reader(slow_open[:15], slow_closed[:15])
# right = (~slow(slow_open[15:])).sum() + slow(slow_closed[____:]).sum()
# print("new pieces read right, 4 to 7:", right, "of 30")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
slow_open = strength(1, run=1, low=4, high=7)
slow_closed = strength(1, run=2, low=4, high=7)
slow = reader(slow_open[:15], slow_closed[:15])
right = (~slow(slow_open[15:])).sum() + slow(slow_closed[15:]).sum()
print("new pieces read right, 4 to 7:", right, "of 30")
~~~

~~~text
new pieces read right, 4 to 7: 16 of 30
~~~

**(a)** 15: all the open ones and none of the closed ones. The unit's 29 is to be compared with that, not with 0.

**(b)** With the band from 4 to 7 the reader gets 16 of 30, about what the constant answer gets. So not any band will do. A
difference between the two recordings in the band from 8 to 12 alone, from something other than the eyes, is not excluded.
Many short stretches of each state, in mixed order, would test it.

**(c)** Too strong. A version that fits: "In this person, the rhythm from 8 to 12 at Oz told the minute with closed eyes from
the minute with open eyes." The claim speaks of any person and of the eyes; the evidence is one person and two minutes.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: Small studies, large effects

`studies` tests 1000 invented ideas, one study for each. The first 100 are true: there is a real difference of half a
standard deviation, `effect`, between two groups. The rest are false: there is no difference. Each study compares two groups
of `size` people, and its result is **significant** if a difference that large would be rare with no effect
([section 4 of the concept page](l04_concept_neural_coding_evidence.qmd#c4-repeat)).

In the code, `np.arange(ideas) < true` marks the first 100 ideas as true. `noise` is the standard deviation that chance
alone gives to the measured difference, and it is larger when `size` is smaller. With no effect, a difference passes 1.96
times `noise`, in either direction, in about 5% of studies: that is the cut for "significant". First run this cell.

```python
def studies(size, seed, ideas=1000, true=100, effect=0.5):
    """One study an idea: is it true?, the difference measured, significant?"""
    rng = np.random.default_rng(seed)
    real = np.arange(ideas) < true
    noise = np.sqrt(2 / size)                  # chance in a difference of two means
    measured = effect * real + rng.normal(0, noise, ideas)
    return real, measured, np.abs(measured) > 1.96 * noise

real, measured, found = studies(64, seed=1)
print("true ideas:", real.sum(), "first differences:", measured[:3].round(2))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
true ideas: 100 first differences: [0.56 0.65 0.56]
~~~
</details>

For each idea, `real` says whether it is true, `measured` is the difference that its study found, and `found` says whether
that was significant. The first three ideas are true, with a real difference of 0.5; chance moved what was measured.
<!-- #endregion -->

**(a)** With `seed=1`, and with sizes 64 and 12: how many results are significant, how many of them are true, and what share
is that?

**(b)** Take the true ideas that came out significant. What is the mean of the differences measured in them, for each size?
Compare it with `effect`. Then write in two sentences: what does a small study do to a real effect, and why?

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for size in (64, 12):
    real, measured, found = studies(size, seed=1)
    hits = real & found
    print(size, "people a group:", found.sum(), "significant,", hits.sum(), "true")
    print("  share true:          ", round(hits.sum() / found.sum(), 2))
    print("  mean difference:     ", round(measured[hits].mean(), 2))
    print("  must be larger than: ", f"{1.96 * np.sqrt(2 / size):.2f}")
~~~

~~~text
64 people a group: 129 significant, 83 true
  share true:           0.64
  mean difference:      0.54
  must be larger than:  0.35
12 people a group: 63 significant, 17 true
  share true:           0.27
  mean difference:      0.93
  must be larger than:  0.80
~~~

**(a)** With 64 people in each group, 129 results are significant and 83 of them are true, a share of 0.64. With 12 people,
63 are significant and 17 are true, a share of 0.27. The false ideas give 46 significant results both times, about 5% of 900.
What the small studies lose is true findings.

**(b)** The mean is 0.54 with 64 people, close to the real 0.5, and 0.93 with 12, almost twice as much. A small study makes a
real effect look larger, when only significant results are kept. The reason is the threshold: with 12 people a difference
must pass 0.80 to be significant, more than the real one, so only the lucky ones get through.
</details>
<!-- #endregion -->

### Exercise 2: Another person's eyes

In Step 5 the unit read one person. Does it read someone else? This exercise uses persons 4 and 5 of the same dataset; their
files are downloaded the first time you read them. Run the cells of Setup and Steps 2, 3 and 5 first: you need `strength`,
`reader`, and `reads`, the reader trained on person 1.

**(a)** Read all 30 pieces of each minute of persons 4 and 5 with `reads`. How many of the open pieces, and how many of the
closed ones, are read right?

**(b)** Train a reader for each of them on the first 15 pieces of their own two minutes, and try it on the other 15 of each.

**(c)** A constant answer gets 15 of 30. Print the mean `strength` of each half minute (15 pieces), open and closed, for
persons 1, 4 and 5. From these numbers:

- Why does person 1's reader fail in person 4, whose own reader works?
- Why does person 5's own reader do worse than a constant answer?
- What does a reader that works on one person show about another?

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for person in (4, 5):
    o, c = strength(person, run=1), strength(person, run=2)
    own = reader(o[:15], c[:15])
    print("person", person, "(open, closed)")
    print("  person 1's reader:", (~reads(o)).sum(), reads(c).sum(), "of 30 each")
    right = (~own(o[15:])).sum(), own(c[15:]).sum()
    print("  own reader:       ", right[0], right[1], "of 15 each")

print("mean strength, first and second half")
for person in (1, 4, 5):
    o, c = strength(person, run=1), strength(person, run=2)
    print("person", person, "open  ", f"{o[:15].mean():.2f} {o[15:].mean():.2f}")
    print("         closed", f"{c[:15].mean():.2f} {c[15:].mean():.2f}")

levels = np.arange(10, 20, 0.1)
print("person 1's reader says closed from", round(levels[reads(levels)].min(), 1))
~~~

~~~text
person 4 (open, closed)
  person 1's reader: 30 3 of 30 each
  own reader:        15 15 of 15 each
person 5 (open, closed)
  person 1's reader: 30 0 of 30 each
  own reader:        6 3 of 15 each
mean strength, first and second half
person 1 open   15.06 15.13
         closed 17.44 17.85
person 4 open   12.63 12.59
         closed 15.81 15.68
person 5 open   13.01 12.95
         closed 13.00 13.33
person 1's reader says closed from 16.3
~~~

**(a)** For open and closed pieces, person 1's reader gets $(30, 3)$ right in person 4 and $(30, 0)$ in person 5. Almost
everything is read as open.

**(b)** Their own readers get $(15, 15)$ in person 4, every new piece, and $(6, 3)$ in person 5: 9 of 30.

**(c)**

- **Person 4.** Person 1's reader says "closed" above a strength of 16.3, about midway between the means of its two training
  halves, 15.06 and 17.44. With closed eyes, person 4's rhythm grows even more than person 1's, but from lower: its means,
  15.81 and 15.68, stay under that line. A line learned from person 4 has them on the right side.
- **Person 5.** In the first halves, closed minus open is $-0.01$. The own reader learned "weaker means closed" from almost
  nothing. In the second halves the difference is $0.38$, a drift or chance, and the rule points the wrong way.
- **Another person.** A reader that works on one person need not read another. How strong the rhythm is with closed
  eyes, and how much it changes, differed among these three people, so a reader has to be tried on each person it is meant for.
</details>
<!-- #endregion -->

## Summary

- The same spikes can be read by how many they are or by how soon the first one comes, and one reading can separate what the
  other does not.
- Bayes' rule multiplies the odds before by each likelihood ratio. The same response leaves a reader less sure when the event
  was rarer before, and a copied response adds nothing.
- A unit that is told the right answers can come close to the weights of Bayes' rule. That does not show that neurons use the
  rule.
- A third cause can make a gap where there is no effect. Holding it equal takes most of the gap away, and a coin keeps it
  from arising, except by chance.
- Among significant results, small studies leave a smaller share of true ones, and make the real effects look larger.
- A reader is judged against a constant answer, on pieces it has not seen, and on each person it is meant for.
- To practice by hand, go to the [exercise page](l04_exercises_neural_coding_evidence.qmd). Lesson 5 goes on from here:
  perception itself as an inference from noisy signals.
