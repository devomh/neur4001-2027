---
title: "Lab: Epilepsy and Neural Dynamics: When Activity Feeds Itself"
unit: "V"
lesson: 21
type: lab
tags: [epilepsy, seizures, eeg, neural dynamics, rhythms, data leakage, machine learning, physionet, numpy, scikit-learn]
difficulty: introductory
duration: "60 mins"
---

# Lab: Epilepsy and Neural Dynamics: When Activity Feeds Itself

**Goal:** add up a thousand cells and find almost nothing; push a loop until it runs away; find a rhythm that noise hides; and then read real
recordings of 14 seizures, and ask of a machine that reads them too whom it was tested on. This lab goes with the concept page
[Epilepsy and Neural Dynamics: When Activity Feeds Itself](l21_concept_epilepsy_neural_dynamics.qmd), which has the sources of what is said there
about people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked runs and question (a) of Step 2 go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u05_disorders/l21_lab_epilepsy_neural_dynamics.ipynb)

## Setup

- **What is real here.** Steps 1 to 3 are invented: their cells, loops and rhythms are numbers of a model. Exercises 1 and 2 use real recordings.
- **One cell downloads.** The given cell of Exercise 1, in *Your Turn*, downloads 24.6 MB. Colab has every package.
- **What this lab is not.** Nothing here diagnoses anyone. If you worry about an attack, yours or another person's, talk to a health professional.
  Change no medicine without the doctor.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of
[Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-people). **Fits the evidence:** the claim says no more than the evidence
shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes against it, or is no evidence for
it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and four invented cells. Over four moments, the wave of each one is 1, 0, -1, 0. An electrode on the scalp shows a
sum of many cells. The code adds the four waves twice: first with all of them in step, and then with one cell starting at each moment.

```python
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

wave = np.array([1, 0, -1, 0])
print("four cells in step:         ", 4 * wave)
print("one starting at each moment:", sum(np.roll(wave, k) for k in range(4)))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
four cells in step:          [ 4  0 -4  0]
one starting at each moment: [0 0 0 0]
~~~
</details>

The same four cells, with the same waves, give a sum of height 4 or no sum at all. In the second case, at each moment one cell is at 1 and
another at -1, and they cancel. Step 1 does the same with hundreds of cells and smooth waves.
<!-- #endregion -->

## Step 1: A hundred cells against a thousand

The function `height` adds the waves of many invented cells, and gives the **height** of the sum: its largest value over one cycle. Each wave is
smooth, and goes from 1 down to -1 and back in a cycle. Each cell starts at random within a part of the cycle, the `spread`:

- with a spread of 0, all the cells start together: they are in step;
- with a spread of 1, a cell can start anywhere in the cycle: they have no common start.

The next cell of code takes 100 cells and four spreads.

```python
def height(cells, spread, seed=1):
    """The height of the sum; the cells start within a part of the cycle."""
    start = np.random.default_rng(seed).uniform(0, spread, cells)
    time = np.arange(100) / 100
    return np.cos(2 * np.pi * (time[:, None] - start)).sum(axis=1).max()

for spread in [0, 0.25, 0.5, 1]:
    print(f"100 cells within {spread} of a cycle: {height(100, spread):.0f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
100 cells within 0 of a cycle: 100
100 cells within 0.25 of a cycle: 90
100 cells within 0.5 of a cycle: 64
100 cells within 1 of a cycle: 4
~~~
</details>

In all four lines a hundred cells are active, and each one is as active as before. Only their timing changes, and the height goes from 100 to 4.
They need not be exactly in step: spread over a quarter of the cycle, they still give 90.
<!-- #endregion -->

**(a)** Now take ten times more cells, with no common start. Predict the height, then run `height(1000, 1)`. Is it more than that of a hundred cells
in step?

**(b)** Complete `height(____, 0)` with the least number of cells in step that are taller than the thousand of (a).

**(c)** The cells of (a) had one random start. Run the last line, which tries five. Does what you found in (a) hold for the others?

**(d)** Someone says: "The EEG is flat, so the cells are silent." Answer them.

```python
# (a) Predict first. Then uncomment the line and run it.
# print(round(height(1000, 1), 1))

# (b) Complete the line with a number of cells, then uncomment it.
# print(height(____, 0))

# (c) Five random starts; the first one is that of (a).
# print([round(height(1000, 1, seed=s)) for s in range(1, 6)])
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print(round(height(1000, 1), 1))
print(height(24, 0))
print([round(height(1000, 1, seed=s)) for s in range(1, 6)])
~~~

~~~text
23.8
24.0
[24, 16, 16, 35, 17]
~~~

**(a)** No. A thousand cells with no common start give 23.8, less than a hundred in step.

**(b)** 24. Cells in step give a height equal to their number, and 24 is the first whole number over 23.8.

**(c)** Yes. The height varies with the random start, from 16 to 35, and each of the five is under the 100 of a hundred cells in step.

**(d)** It does not follow. In (a) a thousand active cells gave almost nothing, because they were out of step. Flat is not silent: the cells
may be silent, or active and out of step, and the sum alone does not say which.
</details>

What an electrode shows depends on how many cells are in step, and not only on how many are active.
<!-- #endregion -->

## Step 2: Push the loop

In this invented model activity feeds itself, and a brake takes from it. At each step,

$$\text{next activity} = \text{gain} \times \text{activity} - \text{brake}$$

and never under 0. Then a **kick** from outside is added, if there is one, and the result is cut at 100. For a gain over 1 there is a **line**:

$$\text{line} = \frac{\text{brake}}{\text{gain} - 1}$$

Over the line the activity grows, under it it falls, and on it it stays. The function `run` prints the activity step by step. It takes:

- `kicks`, one for each step, from the first step on; after the last one, none;
- `gain`, `brake` and the number of `steps`;
- `tire`: how much of the activity each step adds to the brake. With 0, the brake never changes.

The code gives the loop one push of 8, and then, from rest again, one of 12. With a gain of 2 and a brake of 10, the line is
$\frac{10}{2 - 1} = 10$.

```python
def run(kicks, gain=2, brake=10, tire=0, steps=8):
    """The activity, step by step: the loop feeds it, the brake takes from it."""
    now, shown = 0, []
    for step in range(steps):
        kick = kicks[step] if step < len(kicks) else 0
        now = min(100, max(0, gain * now - brake) + kick)
        brake = brake + tire * now
        shown.append(f"{now:.0f}")
    print(" ".join(shown))

run([8])
run([12])
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
8 6 2 0 0 0 0 0
12 14 18 26 42 74 100 100
~~~
</details>

The two pushes differ by 4, and one ends at 0 and the other at 100. The push of 8 is under the line: the brake takes more than the loop adds, and
the activity dies out. The push of 12 is over the line: each step adds more than the one before, until the activity is cut at 100. In the model, that
is a seizure.
<!-- #endregion -->

**(a)** A weaker brake. Predict what the first push does now, then run `run([8], brake=7)`.

**(b)** Another loop, with a gain of 3 and a brake of 12. Compute its line first. Then complete `run([____], gain=3, brake=12)` with the least whole
push that runs away.

**(c)** Flashes. The first loop gets a kick of 6 at every step, `run([6] * 8)`, or at every second step, `run([6, 0] * 4)`. Which one runs away, and
why not the other?

**(d)** A brake that grows: `run([20] + [0] * 19 + [20], tire=0.1, steps=24)`. What ends the seizure? What becomes of the second push, and why? What
does this model leave out?

```python
# (a) Predict first. Then uncomment the line and run it.
# run([8], brake=7)

# (b) Compute the line, complete the push, then uncomment the line of code.
# run([____], gain=3, brake=12)

# (c) A flash at every step, and one at every second step.
# run([6] * 8)
# run([6, 0] * 4)

# (d) Two pushes of 20, at the first step and at step 21.
# run([20] + [0] * 19 + [20], tire=0.1, steps=24)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
run([8], brake=7)
run([7], gain=3, brake=12)
run([6] * 8)
run([6, 0] * 4)
run([20] + [0] * 19 + [20], tire=0.1, steps=24)
~~~

~~~text
8 9 11 15 23 39 71 100
7 9 15 33 87 100 100 100
6 8 12 20 36 68 100 100
6 2 6 2 6 2 6 2
20 28 41 63 100 100 100 100 100 100 100 100 95 75 27 0 0 0 0 0 20 0 0 0
~~~

**(a)** It runs away. The push is the same, but the line is now $\frac{7}{2 - 1} = 7$, and 8 is over it.

**(b)** The line is $\frac{12}{3 - 1} = 6$. A push of 6 stays at 6, so the least whole push that runs away is 7.

**(c)** The first. A kick of 6 is under the line of 10, but at every step the next kick is added to what is left of those before: 6, 8, and then 12,
which is over the line. At every second step, a kick falls from 6 to 2, and nothing is left of it when the next one comes: the kicks never add up.

**(d)** The brake ends it. While there is activity the brake grows, until it takes more than the loop can feed, even at 100. The second push dies out
at once, because the brake is still that high. In this model the brake never goes down again, so no later push can start a second seizure. A person with
epilepsy can have another one. The model also leaves out where in the brain a seizure starts, and why it comes today and not on another day.
</details>

A stronger push, a weaker brake, or small kicks that come quickly one after another: in the model, each of them took the activity over the line.
<!-- #endregion -->

## Step 3: Find the hidden rhythm

The **strength** of a rhythm of $f$ cycles a second in a piece with the values $x_t$ at the times $t$, in seconds, is what Lesson 3 called its power:

$$P(f) = \left(\sum x_t \cos 2\pi f t\right)^2 + \left(\sum x_t \sin 2\pi f t\right)^2$$

The cosine is the **wave** of the rhythm, and the sine is its **twin**. The function `strength` computes $P(f)$; `rate` is the number of values a
second. The code tries it on two invented pieces of one second, with four values each: 1, 0, 1, -2 from before a seizure, and 4, -1, -2, -1 from
during it. The slow rhythm has 1 cycle a second, and the fast one 2.

The end of the code makes a `trace` for the questions: 2 seconds of noise, 128 values a second, with a rhythm in it. Do not print `hidden`.

```python
def strength(piece, rhythm, rate):
    """How strong a rhythm is in a piece: by its wave, and by the wave's twin."""
    time = np.arange(len(piece)) / rate
    wave = np.cos(2 * np.pi * rhythm * time)
    twin = np.sin(2 * np.pi * rhythm * time)
    return (piece * wave).sum() ** 2 + (piece * twin).sum() ** 2

before, during = np.array([1, 0, 1, -2]), np.array([4, -1, -2, -1])
for piece in [before, during]:
    print(f"slow {strength(piece, 1, 4):.0f}, fast {strength(piece, 2, 4):.0f}")

rng = np.random.default_rng(21)
hidden = rng.integers(3, 30)  # do not print it
time = np.arange(256) / 128  # 2 s, 128 values a second
trace = 5 * np.cos(2 * np.pi * (hidden * time - 0.2)) + rng.normal(0, 6, 256)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
slow 4, fast 16
slow 36, fast 16
~~~
</details>

The slow rhythm is 9 times as strong during as before, and the fast one did not change. In the piece from before, the wave of the slow rhythm gives a
sum of 0, and the whole 4 comes from its twin: without the twin, that rhythm would seem absent.
<!-- #endregion -->

**(a)** Which rhythm is hidden in `trace`? Complete the line that computes the strengths of 1 to 30 cycles a second, and print the strongest. Why is
there a `+ 1`?

**(b)** Let the trace begin later: `np.roll(trace, 20)` moves it by 20 values, and brings the last 20 to the front. Complete the line with the rhythm
of (a). Did the strength change? Then run the given lines, which use the wave without its twin. What do they show?

```python
# (a) Complete the rate, then uncomment the three lines.
# found = [strength(trace, k, ____) for k in range(1, 31)]
# one = np.argmax(found) + 1
# print(one, round(found[one - 1]))

# (b) Complete the rhythm, then uncomment the line.
# print(round(strength(np.roll(trace, 20), ____, 128)))

# Without the twin. Given: uncomment the two lines.
# for t in [trace, np.roll(trace, 20)]:
#     print(round((t * np.cos(2 * np.pi * one * time)).sum() ** 2))
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
found = [strength(trace, k, 128) for k in range(1, 31)]
one = np.argmax(found) + 1
print(one, round(found[one - 1]))
print(round(strength(np.roll(trace, 20), 11, 128)))
for t in [trace, np.roll(trace, 20)]:
    print(round((t * np.cos(2 * np.pi * one * time)).sum() ** 2))
~~~

~~~text
11 420554
420554
31071
333743
~~~

**(a)** The rate is 128 values a second, and the strongest rhythm has 11 cycles a second. `np.argmax` gives the place in the list, counted from 0, and
the list starts at 1 cycle a second: place 10 is the rhythm of 11.

**(b)** No: it stays at 420554. With the wave alone, the number goes from 31071 to 333743, though the rhythm is the same. The wave alone also measures
where in its cycle the rhythm begins. The wave and the twin together do not, in a piece that holds a whole number of cycles, as this one does.
</details>

A recording can begin at any point of a rhythm, and that point says nothing about how strong the rhythm is. Exercise 1 measures strengths in real
pieces.
<!-- #endregion -->

## Your Turn

These two exercises are independent. Exercise 2 uses the given cell of Exercise 1, and nothing that you write there.

### Exercise 1: Fourteen seizures

The recordings are from the [Siena Scalp EEG Database](https://doi.org/10.13026/5d4a-j060), version 1.0.0 (Detti, 2020), on PhysioNet, under the
license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The people are 14 adults with epilepsy, recorded with video and EEG in one hospital
unit of Siena. Each of them signed a consent, and an expert clinician marked the seizures. Here a person is called by the file's name, such as
PN01, and nothing more is said of them.

From each person you get two recordings of 20 seconds, around the first seizure in the person's list:

- **before:** from ten minutes before the marked start. It is not proven free of epileptic activity;
- **during:** from the start that the clinicians marked.

The next cell is given. You do not need to follow how it reads the files. It takes ten electrodes, five on each side, and cuts each recording into ten
pieces of 2 seconds. Its function `levels` takes each piece's average away and fades out its ends, and then `np.abs(np.fft.rfft(pieces)) ** 2`
gives the strength of Step 3 for many rhythms at once. From them it computes the logarithm of the strength in four **bands**: from 1 to 4, 4 to 8, 8 to 13, and 13 to 30 cycles a
second. The cell defines two functions for you:

- `look(name)` draws the electrode T3, over the left temporal lobe, before and during;
- `grew(name)` gives, band by band, how many times the strength of before is reached during: 2 means twice as strong, and 0.5 half as strong. It
  compares medians over the electrodes and pieces.

```python
URL = "https://physionet-open.s3.amazonaws.com/siena-scalp-eeg/1.0.0"
START = {"PN00-1": 1143, "PN01-1": 10218, "PN03-1": 38673, "PN05-2": 7163,
         "PN06-1": 5583, "PN07-1": 22059, "PN09-1": 7249, "PN10-1": 7545,
         "PN11-1": 7554, "PN12-1.2": 1312, "PN13-1": 7062, "PN14-1": 7262,
         "PN16-1": 7184, "PN17-1": 8420}  # file: its seizure's start, in seconds
ELECTRODES = ["F7", "T3", "T5", "C3", "O1", "F8", "T4", "T6", "C4", "O2"]
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30)]  # cycles a second

def part(name, first, size):
    """Some bytes of one file, kept in /tmp."""
    path = Path("/tmp") / f"l21_{name}_{first}_{size}"
    wanted = {"Range": f"bytes={first}-{first + size - 1}"}
    ask = Request(f"{URL}/{name[:4]}/{name}.edf", headers=wanted)
    for attempt in range(5):
        if path.exists() and path.stat().st_size == size:
            break
        with suppress(OSError):  # no answer in time: ask again
            path.write_bytes(urlopen(ask, timeout=10).read())
    return path.read_bytes()

def twenty(name, second):
    """20 seconds from one second on, at the ten electrodes, in microvolts."""
    head = part(name, 0, 12800)
    n = int(head[252:256])  # signals in the file
    labels = [head[256 + 16 * i:272 + 16 * i].decode() for i in range(n)]
    labels = [label.replace("EEG", "").strip() for label in labels]
    raw = part(name, 256 * (n + 1) + 1024 * n * second, 1024 * n * 20)
    values = np.frombuffer(raw, "<i2").reshape(20, n, 512) / 8
    return np.array([values[:, labels.index(e)].ravel() for e in ELECTRODES])

def both(name):
    """Ten minutes before the seizure, and from its marked start."""
    return [twenty(name, START[name] - 600), twenty(name, START[name])]

def levels(volts):
    """The logarithm of the strength: 10 electrodes, 10 pieces of 2 s, 4 bands."""
    pieces = volts.reshape(10, 10, 1024)
    pieces = (pieces - pieces.mean(axis=2, keepdims=True)) * np.hanning(1024)
    power = np.abs(np.fft.rfft(pieces)) ** 2
    rhythm = np.fft.rfftfreq(1024, 1 / 512)
    bands = [power[:, :, (rhythm >= low) & (rhythm < high)] for low, high in BANDS]
    return np.stack([np.log10(band.sum(axis=2)) for band in bands], axis=2)

with ThreadPoolExecutor(8) as pool:  # 25 MB, eight parts at a time
    volts = dict(zip(START, pool.map(both, START)))
logs = {name: np.array([levels(v) for v in volts[name]]) for name in START}

def grew(name):
    """Band by band: how many times the strength of before is reached during."""
    before, during = np.median(logs[name], axis=(1, 2))
    return 10 ** (during - before)

def look(name):
    """Electrode T3, over the left temporal lobe, before and during."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 4), sharex=True, sharey=True)
    for ax, v, title in zip(axes, volts[name], ["before", "from the marked start"]):
        ax.plot(np.arange(10240) / 512, v[1] - np.median(v[1]), lw=0.5)
        ax.set(title=title, ylabel="microvolts", ylim=(-200, 200))
    axes[1].set_xlabel("seconds")
    plt.show()

print(len(logs), "people;", logs["PN01-1"].shape)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
14 people; (2, 10, 10, 4)
~~~
</details>

For each person: 2 recordings, 10 electrodes, 10 pieces, 4 bands. The next three cells are given too, and draw three of the people for question (a).
The drawings are cut at 200 microvolts up and down. Where a line meets that edge, the signal goes on beyond it. The first is PN01, the trace of the [concept page](l21_concept_epilepsy_neural_dynamics.qmd#c3-trace), to compare.
<!-- #endregion -->

```python
look("PN01-1")
```

The second is PN00.

```python
look("PN00-1")
```

The third is PN16, and both of its recordings go over the edge.

```python
look("PN16-1")
```

**(a)** Describe "during" in each of the three. Which burst may be muscle, and not brain?

**(b)** Print the 14 people with `for name in START: print(name, *grew(name).round(2))`. In how many people did each band at least double? In whom did
all four fall? Why? Look at that person's "before".

**(c)** The highest band grew in many of them. Name two causes other than the brain.

**(d)** Judge each claim, and rewrite it if it is too strong. (1) "In a seizure the rhythm from 4 to 8 grows." (2) "The strengths of PN16 show that
there was no seizure."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for name in START:
    print(name, *grew(name).round(2))
print(sum(grew(name) >= 2 for name in START))
~~~

~~~text
PN00-1 2.87 4.06 5.57 2.9
PN01-1 1.97 13.11 5.83 2.4
PN03-1 3.17 2.08 5.06 5.13
PN05-2 3.25 6.78 2.34 1.1
PN06-1 3.42 2.82 2.27 2.42
PN07-1 1.83 7.34 5.73 5.88
PN09-1 7.91 5.06 4.08 1.36
PN10-1 21.13 14.91 11.96 17.31
PN11-1 5.97 7.51 0.93 1.26
PN12-1.2 6.53 4.86 0.54 0.89
PN13-1 5.3 4.29 2.32 2.39
PN14-1 1.01 2.7 2.05 2.89
PN16-1 0.31 0.4 0.43 0.51
PN17-1 2.27 3.66 3.25 2.39
[10 13 11  9]
~~~

**(a)** PN01: after about four seconds a slow rhythm appears, some four waves a second; it grows, and goes on. PN00: a thick, quick burst from about 7
to 9 seconds, perhaps muscles. PN16: almost flat for 11 seconds, and then jumps and large slow swings.

**(b)** From the lowest band to the highest, it at least doubled in 10, 13, 11 and 9 people. All four fell in PN16: to 0.31, 0.4, 0.43 and 0.51 times
what they were. The "before" of PN16 has large swings too, in its first half. Against its calmer second half alone (the last five pieces), all four
bands rise. So the fall comes from that "before", which is not proven free of epileptic activity.

**(c)** For example, the muscles of the face and the jaw, and movement of the head or of the wires. An electrode adds up whatever reaches it.

**(d)** (1) Too strong: it speaks of every seizure, and in PN16 the band fell. A version that fits: "In these recordings it at least doubled in 13 of 14
people." (2) Not supported. Clinicians marked the seizure from the video and the whole EEG, and ten electrodes miss much.
</details>

A strength says how much of a rhythm there is. It does not say where the rhythm comes from, nor what state the "before" was.
<!-- #endregion -->

### Exercise 2: Who is in the test?

Can a machine tell "during" from "before"? The 14 people of Exercise 1 give 280 pieces of 2 seconds, and each piece is 40 numbers: ten electrodes by
four bands. The reader is one unit, as in [Lesson 4](../u01_foundations/l04_concept_neural_coding_evidence.qmd#c2-unit): it multiplies each number by
a weight, and adds. Its **score** is the share of the test's pieces that it reads right.

The next cell is given:

- `right(names, group)` trains a unit on 13 of the 14 groups and tests it on the other, each in turn. It gives 1 for each piece read right, and 0 for
  the others;
- `seizure` has the true names of the pieces, 1 for during and 0 for before;
- `deal(seed)` makes 14 groups of 20 pieces at random, whoever they come from; in `person`, each person is a group;
- `coin(seed)` makes names with no meaning: for each person, a coin decides which of the two recordings is called 1.

```python
x = np.array(list(logs.values())).transpose(0, 1, 3, 2, 4).reshape(280, 40)
person = np.repeat(np.arange(14), 20)
seizure = np.tile(np.repeat([0, 1], 10), 14)  # 10 pieces before, 10 during

def right(names, group):
    """1 for each piece read right by a unit trained on the 13 other groups."""
    found = np.zeros(280)
    for g in range(14):
        test = group == g
        mean, sd = x[~test].mean(axis=0), x[~test].std(axis=0)
        unit = LogisticRegression(max_iter=1000)
        unit.fit((x[~test] - mean) / sd, names[~test])
        found[test] = unit.predict((x[test] - mean) / sd) == names[test]
    return found

def deal(seed):
    """14 groups of 20 pieces, whoever they come from."""
    return np.random.default_rng(seed).permutation(280) % 14

def coin(seed):
    """Names with no meaning: a coin for each person says which recording is 1."""
    flips = np.random.default_rng(seed).integers(0, 2, 14)
    return seizure ^ flips[person]

print(x.shape, "pieces and numbers; in a group:", np.bincount(deal(0)).max())
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
(280, 40) pieces and numbers; in a group: 20
~~~
</details>

Half of the pieces are "during", so a reader that tosses a coin gets, on average, half of them right: a score of 0.5.
<!-- #endregion -->

**(a)** Split by pieces: `right(seizure, deal(seed)).mean()` is the score of one deal. Print the ten scores, from `deal(0)` to `deal(9)`, and their
mean.

**(b)** What would it score in new people? Complete `right(seizure, ____).mean()`. How large is the gap?

**(c)** Now the names with no meaning. Compute the mean of `right(coin(s), deal(s))` over `s` from 0 to 9, with the same `s` in both. Then
compute it with `person` in place of `deal(s)`. What does the first of the two show?

**(d)** Split by person, how many of the 20 pieces of each person are read right? From where to where do they go? Then judge each claim, and rewrite it
if it is too strong. (1) "For new people its score is, on average, that of (a)." (2) "Split by person, it is on average a little better than a coin in
these 14 people." (3) "It would do as well in any hospital."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
scores = [right(seizure, deal(s)).mean() for s in range(10)]
print(" ".join(f"{score:.2f}" for score in scores))
print(f"by pieces: {np.mean(scores):.2f}")

new = right(seizure, person)
print(f"by person: {new.mean():.2f}")

pieces = [right(coin(s), deal(s)).mean() for s in range(10)]
people = [right(coin(s), person).mean() for s in range(10)]
print(f"a coin's names, by pieces: {np.mean(pieces):.2f}")
print(f"a coin's names, by person: {np.mean(people):.2f}")

print(new.reshape(14, 20).sum(axis=1).astype(int))
~~~

~~~text
0.71 0.74 0.72 0.71 0.72 0.71 0.71 0.72 0.72 0.71
by pieces: 0.72
by person: 0.65
a coin's names, by pieces: 0.60
a coin's names, by person: 0.49
[11 17 13 10 14 10 12 16 12 17 14 14 12 10]
~~~

**(a)** The ten scores go from 0.71 to 0.74, and their mean is 0.72.

**(b)** With `person`, 0.65: each person is read by a unit that was trained on the 13 others. The gap is 0.07. It is modest, but each of the ten scores
of (a) is over 0.65. The [concept page](l21_concept_epilepsy_neural_dynamics.qmd#c4-score) has a score split by person that is very near to this one.
It comes from another method, and from many more pieces of the same people's recordings. Do not take the nearness as a confirmation.

**(c)** Split by pieces, 0.60; split by person, 0.49. The first is over a half with names that mean nothing, so the unit cannot have learned from them
what a seizure looks like. It knows the recording: other pieces of the same 20 seconds were in its training, under the same name. When the whole
person is left out, that help is gone, and the score is about that of a coin.

**(d)** From 10 to 17 of 20. In three people it is 10, as many as a coin gets on average. (1) Not supported: the score for new people is that of (b). In
(a), other pieces of each person were in the training. (2) Fits the evidence: it speaks of an average, and of these 14 people. (3) Too strong. These
are adults with epilepsy from one hospital, with one seizure each. A version that fits: "It would do about as well, on average, in new people of this
unit."
</details>

Before you believe a score, ask who is in the test, and whether the training has already met them.
<!-- #endregion -->

## Summary

- What a sum shows depends on timing: a thousand cells with no common start gave less than a hundred in step. Flat is not silent.
- In the model, activity that feeds itself has a line. A push over it runs away, and a weaker brake lowers the line. Kicks that were too small one by
  one ran away when they came at every step.
- The strength of a rhythm needs the wave and its twin. With the wave alone, the number changed when the recording began later.
- In 13 of 14 people the band from 4 to 8 cycles a second at least doubled from "before" to "during". Muscles and movement can raise a strength too.
- A reader tested on other pieces of the people it was trained on scored 0.72, and on people it had not met 0.65. Only the second is a score for new
  people.
- To practice by hand, go to the [exercise page](l21_exercises_epilepsy_neural_dynamics.qmd).
