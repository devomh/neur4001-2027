---
title: "Lab: Brain Networks and Methods: What Each Kind of Evidence Can Show"
unit: "I"
lesson: 3
type: lab
tags: [brain networks, lesions, dissociation, lesion-symptom mapping, EEG, fMRI, numpy, matplotlib]
difficulty: introductory
duration: "60 mins"
---

# Lab: Brain Networks and Methods: What Each Kind of Evidence Can Show

**Goal:** damage a small network, score invented people, map their lesions and add up two kinds of signal, to see what each
kind of evidence can show and what it leaves out; then measure a rhythm in a real recording. This lab goes with the
concept page
[Brain Networks and Methods: What Each Kind of Evidence Can Show](l03_concept_brain_networks_methods.qmd).

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: each one uses what the cells above it made. Setup and Steps 1 to 4 go with the class; Step 5 and the two exercises of *Your Turn* are for later. Where a question says "before you run", write your answer down first.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u01_foundations/l03_lab_brain_networks_methods.ipynb)

## Setup

The lab starts from an **invented network** of five places joined by four links. A task's signal goes in at one place and
follows the links in their direction. There are two tasks: to read a word aloud, the signal goes in at `see`; to repeat a
heard word, it goes in at `hear`. A task works if its signal reaches `speak`. None of these places is a named part of the
brain.

- **There is nothing to install.** The lab uses NumPy and Matplotlib, which Colab has.
- **Only Step 5 downloads something:** two files of about a megabyte each.

```python
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LINKS = {("see", "join"), ("hear", "join"), ("join", "speak"), ("join", "watch")}
STARTS = {"read": "see", "repeat": "hear"}       # where each task goes in
PLACES = ["see", "hear", "join", "speak", "watch"]

print(len(PLACES), "places,", len(LINKS), "links,", len(STARTS), "tasks")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
5 places, 4 links, 2 tasks
~~~
</details>

Each pair in `LINKS` is an arrow: `("see", "join")` carries a signal from `see` to `join`, and not back.
<!-- #endregion -->

## Step 1: Break a small network

A place is **active** in a task if the task's signal reaches it. It is **needed** if the task fails when that place is
damaged ([section 1 of the concept page](l03_concept_brain_networks_methods.qmd#c1-network)). The next cell follows the
signal from the task's start, around the damage. Then it damages the five places one at a time and, last, cuts one link.

**(a) Before you run:** the link from `hear` to `join` is cut. Which places are active when repeating?

```python
def active(task, damage=()):
    """The places a task's signal reaches; damage: a list of places and links."""
    reached = set()
    new = {STARTS[task]} - set(damage)
    while new:
        reached |= new
        ahead = {b for a, b in LINKS if a in reached and (a, b) not in damage}
        new = ahead - reached - set(damage)
    return reached

def works(task, damage=()):
    return "speak" in active(task, damage)

print("active when reading:", sorted(active("read")))
for damage in [*PLACES, ("see", "join")]:
    print(damage, {task: works(task, [damage]) for task in STARTS})
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
active when reading: ['join', 'see', 'speak', 'watch']
see {'read': False, 'repeat': True}
hear {'read': True, 'repeat': False}
join {'read': False, 'repeat': False}
speak {'read': False, 'repeat': False}
watch {'read': True, 'repeat': True}
('see', 'join') {'read': False, 'repeat': True}
~~~
</details>

The place `watch` is active when reading, and reading works without it: active is not the same as needed. In the last
line every place is intact and reading is lost all the same, because the damage is in a link.
<!-- #endregion -->

**(b)** Two lines of that table are equal: damage to `see` and a cut link from `see` to `join` cost the same task. Print
the active places for each. What tells the two apart, and what kind of method would see it?

**(c)** Add a spare link, from `see` straight to `speak`. Does reading still need `join`? Does repeating? The last line
takes the link out again, so that the network ends as it was.

```python
# (a), (b) and (c) Complete the blanks, then uncomment the lines.
# print("repeat, hear-join cut:", sorted(active("repeat", [("hear", "join")])))
# print("read, see damaged:    ", sorted(active("read", [____])))
# print("read, see-join cut:   ", sorted(active("read", [____])))
# LINKS.add(("see", "speak"))
# print("spare, join damaged:  ", {task: works(task, [____]) for task in STARTS})
# LINKS.discard(("see", "speak"))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
print("repeat, hear-join cut:", sorted(active("repeat", [("hear", "join")])))
print("read, see damaged:    ", sorted(active("read", ["see"])))
print("read, see-join cut:   ", sorted(active("read", [("see", "join")])))
LINKS.add(("see", "speak"))
print("spare, join damaged:  ", {task: works(task, ["join"]) for task in STARTS})
LINKS.discard(("see", "speak"))
~~~

~~~text
repeat, hear-join cut: ['hear']
read, see damaged:     []
read, see-join cut:    ['see']
spare, join damaged:   {'read': True, 'repeat': False}
~~~

**(a)** Only `hear`. The signal goes in there and has no other way out.

**(b)** With `see` damaged, nothing is active. With the link cut, `see` is active, though reading fails. The scores are
the same, so a test of reading cannot tell the two apart. A recording of activity could differ, and so could a scan of
the tissue.

**(c)** With the spare link, reading no longer needs `join`, because its signal has another way to `speak`. Repeating
still does. Whether a place is needed depends on the task and on the rest of the network.
</details>
<!-- #endregion -->

## Step 2: Scores, patterns, one resource

Two invented tests have norms, the mean and standard deviation (SD) of healthy people: naming pictures, mean 50 and SD 4;
repeating sentences, mean 30 and SD 3. A person's $z$ is the score minus the mean, divided by the SD. In this lesson a
higher score is always better, and the rule for one score is:

- **lost:** $z$ is $-2$ or lower;
- **preserved:** $z$ is $-1$ or higher;
- **undecided:** $z$ is between the two.

Two tests are **associated** in a person if both are lost, and **dissociated** if one is lost and the other preserved
([section 2 of the concept page](l03_concept_brain_networks_methods.qmd#c2-norms)). The next cell applies the rule to the
concept page's four invented people. Then it follows
[one resource that two tests share](l03_concept_brain_networks_methods.qmd#c2-resource): test A needs 3 units, test B
needs 7, and each missing unit lowers that test's $z$ by 1.

**(a) Before you run:** person 5 scores 41 in naming and 28 in repeating. Which test is worse for this person, and by
which measure?

```python
NORMS = {"naming": (50, 4), "repeating": (30, 3)}     # mean and SD

def zscore(test, score):
    mean, sd = NORMS[test]
    return (score - mean) / sd

def state(z):
    """The lesson's rule for one score."""
    return "lost" if z <= -2 else "preserved" if z >= -1 else "undecided"

def one_resource(units, needs=(3, 7)):
    """The z of tests A and B when both use one resource."""
    return [min(0, units - need) for need in needs]

scores = [(38, 29), (49, 21), (40, 22), (43, 23)]      # persons 1 to 4
for person, (naming, repeating) in enumerate(scores, 1):
    pair = [zscore("naming", naming), zscore("repeating", repeating)]
    print(person, [f"{z:.2f} {state(z)}" for z in pair])
for units in (10, 7, 4, 1, 0):
    print(units, "units left, z in A and B:", one_resource(units))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
1 ['-3.00 lost', '-0.33 preserved']
2 ['-0.25 preserved', '-3.00 lost']
3 ['-2.50 lost', '-2.67 lost']
4 ['-1.75 undecided', '-2.33 lost']
10 units left, z in A and B: [0, 0]
7 units left, z in A and B: [0, 0]
4 units left, z in A and B: [0, -3]
1 units left, z in A and B: [-2, -6]
0 units left, z in A and B: [-3, -7]
~~~
</details>

Persons 1 and 2 show single dissociations in opposite directions, which together are a double dissociation. Person 3
shows an association. Person 4 has one score lost and the other undecided, so the rule names no pattern.

With 4 units left, test B is lost and test A is untouched. A single dissociation like person 2's can come from one
resource of which one test needs more.
<!-- #endregion -->

**(b)** Compute $z$ and the state for person 5, with scores 41 and 28, and person 6, with 44 and 24. Name each pattern.

**(c)** Take naming as test A and repeating as test B. Can one resource with needs 3 and 7 give person 5's pattern? With
`needs=(7, 3)`? Can the same needs give both person 5's pattern and person 2's?

```python
# (b) and (c) Complete the blanks, then uncomment the lines.
# for person, (naming, repeating) in enumerate([(41, 28), (44, 24)], 5):
#     pair = [zscore("naming", ____), zscore("repeating", ____)]
#     print(person, [f"{z:.2f} {state(z)}" for z in pair])
# for units in (7, 5, 3, 1):
#     swapped = one_resource(units, needs=____)
#     print(units, "units left:", one_resource(units), "or", swapped)
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
for person, (naming, repeating) in enumerate([(41, 28), (44, 24)], 5):
    pair = [zscore("naming", naming), zscore("repeating", repeating)]
    print(person, [f"{z:.2f} {state(z)}" for z in pair])
for units in (7, 5, 3, 1):
    swapped = one_resource(units, needs=(7, 3))
    print(units, "units left:", one_resource(units), "or", swapped)
~~~

~~~text
5 ['-2.25 lost', '-0.67 preserved']
6 ['-1.50 undecided', '-2.00 lost']
7 units left: [0, 0] or [0, 0]
5 units left: [0, -2] or [-2, 0]
3 units left: [0, -4] or [-4, 0]
1 units left: [-2, -6] or [-6, -2]
~~~

**(a)** and **(b)** For person 5 naming is worse, measured by $z$, against the norms: a single dissociation, with naming
lost and repeating preserved. The raw 28 in repeating is the lower number, but it is close to that test's mean. Person 6
has naming undecided, so the pattern is undecided too.

**(c)** With needs 3 and 7, no: test A is never lost while test B is preserved, whatever is left of the resource. With
needs 7 and 3, yes, with 5 units for instance. The same needs cannot give both people: with fixed needs one resource gives
one order only, and persons 5 and 2 have opposite ones.
</details>
<!-- #endregion -->

## Step 3: A lesion map

A **lesion map** asks, place by place: how do the people whose lesion includes this place score, compared with those whose
lesion spares it ([section 2 of the concept page](l03_concept_brain_networks_methods.qmd#c2-map))? The next cell has eight
invented people, three places and one score. For each place, `difference` takes the mean score of the people with it
damaged minus the mean of the people with it spared. In this step a place is **marked** if its difference is at least 3
points under zero. The last line looks at B again, only in people whose A is spared.

```python
# one row a person: places A, B and C (1 = damaged), then the score
people = np.array([[1, 1, 1, 12], [1, 1, 0, 11], [1, 1, 0, 13], [1, 0, 1, 12],
                   [0, 1, 0, 20], [0, 0, 1, 19], [0, 0, 1, 21], [0, 0, 0, 20]])

def difference(damaged, score):
    """Mean score with the place damaged minus the mean with it spared."""
    damaged = damaged == 1
    return score[damaged].mean() - score[~damaged].mean()

score = people[:, 3]
for column, place in enumerate("ABC"):
    print(place, difference(people[:, column], score))
spared = people[people[:, 0] == 0]                    # only people with A spared
print("B, with A spared:", difference(spared[:, 1], spared[:, 3]))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
A -8.0
B -4.0
C 0.0
B, with A spared: 0.0
~~~
</details>

A and B are both marked. But three of the four people with B damaged have A damaged too, and among the people with A
spared, damage to B makes no difference. In this table B is marked for the company it keeps. The map alone does not say
which of the two the test needs; the comparison with A held spared does.
<!-- #endregion -->

**(a) Before you run the next cell:** take out persons 4 and 5, the only two in whom A and B differ. What will B's
difference be?

**(b)** Check it. Can any analysis of these six people tell A from B?

**(c)** To the eight, add two people with only B damaged, scores 21 and 19. Which places are now marked? Did anyone's
brain change?

```python
# (b) and (c) Complete the blanks, then uncomment the lines.
# six = np.delete(people, [3, 4], axis=0)      # persons 4 and 5 are rows 3 and 4
# print("six people, A", difference(six[:, 0], six[:, 3]))
# print("six people, B", difference(six[:, ____], six[:, 3]))
# ten = np.vstack([people, [[0, 1, 0, 21], ____]])
# for column, place in enumerate("ABC"):
#     print("ten people,", place, f"{difference(ten[:, column], ten[:, 3]):.1f}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
six = np.delete(people, [3, 4], axis=0)      # persons 4 and 5 are rows 3 and 4
print("six people, A", difference(six[:, 0], six[:, 3]))
print("six people, B", difference(six[:, 1], six[:, 3]))
ten = np.vstack([people, [[0, 1, 0, 21], [0, 1, 0, 19]]])
for column, place in enumerate("ABC"):
    print("ten people,", place, f"{difference(ten[:, column], ten[:, 3]):.1f}")
~~~

~~~text
six people, A -8.0
six people, B -8.0
ten people, A -8.0
ten people, B -2.0
ten people, C -1.3
~~~

**(a)** and **(b)** B's difference is $-8.0$, the same as A's. No analysis of these people can tell A from B: in all six
the two columns are equal, so whatever is computed from one comes out the same from the other.

**(c)** Only A. B's difference is now $-2.0$, and B is no longer marked. No brain changed, only who was in the table.
</details>
<!-- #endregion -->

## Step 4: Two signals by hand

A lesion map asks what a task needs. The next two methods ask what is active, and each loses something.

- **EEG** ([section 3 of the concept page](l03_concept_brain_networks_methods.qmd#c3-eeg)): an electrode records a sum. In
  this invented example two electrodes pick up three sources. Electrode 1 weighs them 2, 1 and 0; electrode 2 weighs them
  0, 1 and 2. A source's activity is negative when its current points the other way: its voltages have the opposite sign.
- **fMRI** ([also in section 3](l03_concept_brain_networks_methods.qmd#c3-fmri)): the signal is a slow response of the
  blood, so the responses to events that are close in time add up. Here an image is taken every 2 s, and one brief event
  gives the invented response 0, 1, 4, 5, 2, 0.

The next cell computes the voltages of three sets of sources, and the fMRI signal of one event and of two.

**(a) Before you run:** sources 1 and 3 have activity 2 and source 2 has none. Which activity of source 2 alone gives the
same voltages at both electrodes?

```python
WEIGHTS = np.array([[2, 1, 0],            # electrode 1: a weight per source
                    [0, 1, 2]])           # electrode 2
RESPONSE = np.array([0, 1, 4, 5, 2, 0])   # one brief event, an image every 2 s

def bold(events, images=12):
    """The fMRI signal of brief events; events: the image at which each happens."""
    signal = np.zeros(images, int)
    for event in events:
        signal[event:event + 6] += RESPONSE[:images - event]
    return signal

for sources in [(1, 0, 1), (0, 2, 0), (1, -2, 1)]:
    print("sources", sources, "give", WEIGHTS @ np.array(sources))
print("one event:         ", bold([0]))
print("two, 4 s apart:    ", bold([0, 2]))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
sources (1, 0, 1) give [2 2]
sources (0, 2, 0) give [2 2]
sources (1, -2, 1) give [0 0]
one event:          [0 1 4 5 2 0 0 0 0 0 0 0]
two, 4 s apart:     [0 1 4 6 6 5 2 0 0 0 0 0]
~~~
</details>

The first two sets of sources give the same readings, so the voltages cannot say which of them was active. In the third,
three sources are active and the electrodes record nothing. EEG loses the place.

The two events 4 s apart give one rise, longer than the rise of a single event. Nothing in its shape shows a pause between
them. The fMRI signal loses the time.
<!-- #endregion -->

**(b)** Add a third electrode, over source 2, with weights 0, 3 and 0. Do the cell's three sets of sources still give
repeated or silent readings?

**(c)** Find the smallest gap at which `bold([0, gap])` shows two separate rises. Give it in images and in seconds.

```python
# (b) and (c) Complete the blanks, then uncomment the lines.
# three = np.vstack([WEIGHTS, [____, ____, ____]])
# for sources in [(1, 0, 1), (0, 2, 0), (1, -2, 1)]:
#     print("sources", sources, "give", three @ np.array(sources))
# for gap in (1, 2, 3, 4):
#     print("gap of", gap, "images:", bold([0, ____]))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
three = np.vstack([WEIGHTS, [0, 3, 0]])
for sources in [(1, 0, 1), (0, 2, 0), (1, -2, 1)]:
    print("sources", sources, "give", three @ np.array(sources))
for gap in (1, 2, 3, 4):
    print("gap of", gap, "images:", bold([0, gap]))
~~~

~~~text
sources (1, 0, 1) give [2 2 0]
sources (0, 2, 0) give [2 2 6]
sources (1, -2, 1) give [ 0  0 -6]
gap of 1 images: [0 1 5 9 7 2 0 0 0 0 0 0]
gap of 2 images: [0 1 4 6 6 5 2 0 0 0 0 0]
gap of 3 images: [0 1 4 5 3 4 5 2 0 0 0 0]
gap of 4 images: [0 1 4 5 2 1 4 5 2 0 0 0]
~~~

**(a)** An activity of 4. Both give 4 at each electrode.

**(b)** No: the three readings are all different, and none is silent. With three sources, three such electrodes are
enough. A brain has far more sources than a cap has electrodes, so the problem comes back.

**(c)** 3 images, which is 6 s. There the signal reaches 5, it falls to 3 and rises again to 5. With a gap of 1 or
2 images it rises once and falls once.
</details>
<!-- #endregion -->

## Step 5: A real minute with the eyes closed

The concept page says that a rhythm of 8 to 12 cycles a second, over the back of the head, is stronger with the eyes
closed than with them open ([the claim and its source](l03_concept_brain_networks_methods.qmd#c3-rhythm)). Look for it in
one person.

- **The data:** the *EEG Motor Movement/Imagery Dataset*, version 1.0.0 (Schalk, 2009), at
  [PhysioNet](https://doi.org/10.13026/C28G6P), under the Open Data Commons Attribution License 1.0. It has 64 electrodes
  and 160 values a second. Each person has one minute at rest with the eyes open and one with the eyes closed. The cell
  downloads person 1's two files.
- **The measure:** the **power** of a rhythm is how strong it is. `power` cuts the minute into pieces of 2 s and
  takes the mean strength of each rhythm over the pieces. Then `ratio` divides the power from 8 to 12 cycles a second with
  the eyes closed by the same power with the eyes open. A ratio of 1 means no change.

If PhysioNet does not answer, run the cell again.

```python
URL = "https://physionet.org/files/eegmmidb/1.0.0"
SIZE = 1275936                       # bytes in each of these files

def recording(person, run):
    """One minute of EEG: the electrodes' names, and 160 values a second each."""
    name = f"S{person:03d}R{run:02d}.edf"
    path = Path("/tmp") / name
    if not path.exists() or path.stat().st_size != SIZE:
        urllib.request.urlretrieve(f"{URL}/S{person:03d}/{name}", path)
    raw = path.read_bytes()
    names = [raw[256 + 16 * i:272 + 16 * i].decode().strip(" .") for i in range(64)]
    values = np.frombuffer(raw, "<i2", offset=256 * 66)
    seconds = values.reshape(int(raw[236:244]), -1)      # one row a second
    return names, np.hstack([row[:64 * 160].reshape(64, 160) for row in seconds])

def power(volts):
    """How strong each rhythm is at each electrode: a mean over 30 pieces of 2 s."""
    pieces = volts[:, :30 * 320].reshape(64, 30, 320)
    pieces = (pieces - pieces.mean(axis=2, keepdims=True)) * np.hanning(320)
    return (np.abs(np.fft.rfft(pieces)) ** 2).mean(axis=1)

RHYTHM = np.fft.rfftfreq(320, 1 / 160)               # cycles a second
names, opened = recording(1, 1)
names, closed = recording(1, 2)
band = (RHYTHM >= 8) & (RHYTHM <= 12)
ratio = power(closed)[:, band].sum(axis=1) / power(opened)[:, band].sum(axis=1)
for electrode in ["Fpz", "Fz", "Cz", "Pz", "Oz"]:    # front to back
    print(electrode, f"{ratio[names.index(electrode)]:.1f}")
print("grew at", (ratio > 1).sum(), "of 64, doubled or more at", (ratio >= 2).sum())

oz = names.index("Oz")
fig, ax = plt.subplots(figsize=(7, 3))
shown = (RHYTHM >= 2) & (RHYTHM <= 30)
for volts, color, label in [(closed, "tab:blue", "eyes closed"),
                            (opened, "tab:orange", "eyes open")]:
    ax.semilogy(RHYTHM[shown], power(volts)[oz][shown], color=color, label=label)
ax.axvspan(8, 12, color="0.9")
ax.set_xlabel("cycles a second")
ax.set_ylabel("power at Oz")
ax.legend()
plt.show()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
Fpz 3.0
Fz 3.7
Cz 3.9
Pz 5.1
Oz 12.2
grew at 64 of 64, doubled or more at 63
~~~
</details>

Along these five electrodes the ratio grows from the front to the back, up to 12.2 at Oz. But the band grew at all 64
electrodes, not only at the back.

The figure shows the power at Oz of each rhythm from 2 to 30 cycles a second, and the gray strip is the band from 8 to 12.
The vertical axis is logarithmic: each main mark is ten times the one below it. The blue curve, with the eyes closed, has
its highest point there, at 10 cycles a second. The orange curve, with the eyes open, has no peak at 10: it is about 60
times lower there.
<!-- #endregion -->

**(a) Before you run the next cell:** at Oz it was mostly this rhythm that grew: from 4 to 7 cycles a second the ratio is
0.9, and from 13 to 19 it is 1.5. At Fz, near the front, the band from 8 to 12 grew too, 3.7 times. If every rhythm grew
there as much, what would the ratios for 4 to 7 and for 13 to 19 be? And if only this one did?

**(b)** Compute those two ratios at Fz. Then find the electrode with the smallest ratio in the band from 8 to 12.

**(c)** Which electrode has the largest ratio? Judge this sentence: "The rhythm grew most at that electrode, so its source
is right under it." Use the lesson's three verdicts:

- **fits the evidence:** it claims no more than the evidence shows;
- **too strong:** a weaker version of the same claim fits the evidence;
- **not supported:** the evidence goes against it, and no such version is left.

```python
# (b) and (c) Complete the blanks, then uncomment the lines.
# fz = names.index("Fz")
# for low, high in [(4, 7), (____, ____)]:
#     part = (RHYTHM >= low) & (RHYTHM <= high)
#     grew = power(closed)[fz, part].sum() / power(opened)[fz, part].sum()
#     print("Fz,", low, "to", high, f"cycles a second: {grew:.1f}")
# pairs = list(zip(ratio, names))
# for grew, name in [min(pairs), ____(pairs)]:
#     print(name, f"{grew:.1f}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
fz = names.index("Fz")
for low, high in [(4, 7), (13, 19)]:
    part = (RHYTHM >= low) & (RHYTHM <= high)
    grew = power(closed)[fz, part].sum() / power(opened)[fz, part].sum()
    print("Fz,", low, "to", high, f"cycles a second: {grew:.1f}")
pairs = list(zip(ratio, names))
for grew, name in [min(pairs), max(pairs)]:
    print(name, f"{grew:.1f}")
~~~

~~~text
Fz, 4 to 7 cycles a second: 0.8
Fz, 13 to 19 cycles a second: 1.2
T9 1.7
Po8 21.6
~~~

**(a)** If every rhythm grew as much, both ratios would be near the band's own ratio at Fz, 3.7. If only this one did, both
would be near 1.

**(b)** They are 0.8 and 1.2, near 1: at the front too, it was mostly this rhythm that grew. The smallest ratio is T9's,
1.7: it is the one electrode where the band did not double.

**(c)** Po8, with 21.6. The sentence is **too strong**: many sets of sources give the same voltages, as in Step 4, so the
electrode with the largest ratio does not say where the source is. A version that fits: "In this person the rhythm grew
most at that electrode, toward the back of the head."
</details>
<!-- #endregion -->

## Your Turn

Each exercise starts with a cell that is given: run it first. Then write your own code in the cell that follows.

### Exercise 1: Can chance make two opposite people?

In Step 2, one resource could not give two people with opposite patterns. But there every score was exact. A real score
also has chance in it, so test a rival: **one shared resource, plus chance**.

The function `patients` makes 1000 invented people and tests each one twice. Each $z$ has chance added, with a standard
deviation of 1. With `separate=False` both tests use one shared resource. With `separate=True` each test has a
resource of its own.

```python
def patients(needs, seed, separate=False, n=1000):
    """Invented people tested twice: z of tests A and B, with chance added."""
    rng = np.random.default_rng(seed)
    units = rng.uniform(0, 10, (n, 2))
    if not separate:
        units[:, 1] = units[:, 0]                    # one shared resource
    true = np.minimum(0, units - np.array(needs))
    return true + rng.normal(0, 1, (n, 2)), true + rng.normal(0, 1, (n, 2))

first, second = patients(needs=(5, 5), seed=1)
print(first[:2].round(1))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
[[-1.   0.1]
 [-2.  -3.6]]
~~~
</details>

Each row is a person on the first testing, with the $z$ of test A and of test B. Here both tests need 5 units of the same
resource, so without chance the two numbers of a row would be equal.
<!-- #endregion -->

Use `needs=(5, 5)` and `seed=1` in both cases, one shared resource and two separate ones.

1. On the first testing, count the people with A lost and B preserved, and the people with B lost and A preserved.
2. Of the people you counted, how many show the same pattern on the second testing?
3. Write two lines: which rival of "two needs" did you test, and what tells it apart?

**Hint:** `(first[:, 0] <= -2) & (first[:, 1] >= -1)` is true for the people with A lost and B preserved, and its `.sum()`
counts them.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
def pattern(z, lost, preserved):
    """True for each person with one test lost and the other preserved."""
    return (z[:, lost] <= -2) & (z[:, preserved] >= -1)

for separate in (False, True):
    first, second = patients(needs=(5, 5), seed=1, separate=separate)
    print("two resources" if separate else "one resource")
    for name, lost, preserved in [("A", 0, 1), ("B", 1, 0)]:
        picked = pattern(first, lost, preserved)
        again = picked & pattern(second, lost, preserved)
        print("  only", name, "lost:", picked.sum(), "and again:", again.sum())
~~~

~~~text
one resource
  only A lost: 30 and again: 3
  only B lost: 30 and again: 2
two resources
  only A lost: 166 and again: 101
  only B lost: 169 and again: 100
~~~

The rival is one shared resource plus chance. It gives both opposite patterns, 30 people each, by chance alone. The second
testing tells the two apart: with one resource the pattern came back in 3 of 30 people and in 2 of 30, while with two
resources it came back in 101 of 166 and in 100 of 169.

So two opposite people picked out of many are weak evidence for two needs, and a pattern that comes back on a second
testing is stronger. This does not show how large chance is in a real test: here its size was invented.
</details>
<!-- #endregion -->

### Exercise 2: Strokes come in stretches

In Step 3, B was marked because it was often damaged together with A. In a stroke that is common, because the damage follows
the blood vessels ([section 2 of the concept page](l03_concept_brain_networks_methods.qmd#c2-map)). Here each
invented person has one stretch of damage over 12 places in a row, numbered 0 to 11, and the task needs only place 6. Does
the map find it?

```python
def strokes(n, seed, together=False):
    """n invented people, one stroke each over 12 places; the task needs place 6."""
    rng = np.random.default_rng(seed)
    damage = np.zeros((n, 12), int)
    for person in damage:
        start = rng.integers(0, 12)
        person[start:start + rng.integers(1, 6)] = 1
    if together:                       # one vessel feeds places 6 and 7
        damage[:, 6] = damage[:, 7] = damage[:, 6] | damage[:, 7]
    return damage, 20 - 8 * damage[:, 6] + rng.normal(0, 2, n)

damage, result = strokes(200, seed=1)
print("people with each place damaged:", damage.sum(axis=0))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
people with each place damaged: [15 30 35 43 43 52 50 46 50 49 56 57]
~~~
</details>

Every place is damaged in at least 15 people, so each one can be compared. The score, `result`, drops 8 points only when
place 6 is damaged, and it has some chance added.
<!-- #endregion -->

As in Step 3, a place is marked if its difference is at least 3 points under zero.

**(a)** With these 200 people, compute `difference` at each place. Which places are marked?

**(b)** Do the same among the people with place 6 spared, for the places damaged in at least 5 of them.

**(c)** With 6000 people and `seed=1`, does the map of (a) become right?

**(d)** With 200 people, `seed=1` and `together=True`, compare places 6 and 7.

**Hint:** for (b), `damage[:, 6] == 0` picks the people, as `people[:, 0] == 0` did in Step 3.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
def lesion_map(damage, result):
    return [difference(damage[:, place], result) for place in range(12)]

def marked(differences):
    return [place for place, value in enumerate(differences) if value <= -3]

damage, result = strokes(200, seed=1)
lower = lesion_map(damage, result)
print("(a)", [f"{value:.1f}" for value in lower[:6]])
print("   ", [f"{value:.1f}" for value in lower[6:]])
print("    marked:", marked(lower))

spared = damage[:, 6] == 0
held = [difference(damage[spared, place], result[spared])
        for place in range(12) if damage[spared, place].sum() >= 5]
print("(b)", len(held), "places, from", f"{min(held):.1f} to {max(held):.1f}")

damage, result = strokes(6000, seed=1)
print("(c) marked:", marked(lesion_map(damage, result)))

damage, result = strokes(200, seed=1, together=True)
joined = lesion_map(damage, result)
print("(d) places 6 and 7:", [f"{value:.1f}" for value in joined[6:8]])
~~~

~~~text
(a) ['2.5', '2.6', '1.9', '0.9', '-1.1', '-4.7']
    ['-8.4', '-6.1', '-2.8', '0.5', '2.5', '2.9']
    marked: [5, 6, 7]
(b) 11 places, from -0.8 to 0.3
(c) marked: [5, 6, 7]
(d) places 6 and 7: ['-8.4', '-8.4']
~~~

**(a)** Places 5, 6 and 7, although the task needs only place 6. A stretch that damages one of its neighbors often damages
place 6 too.

**(b)** No other place is marked: the differences at the other 11 places lie between $-0.8$ and $0.3$.

**(c)** No, the same three places are marked. More people of the same kind make the same error surer.

**(d)** The two differences are equal, and they would be with any number of such people: nobody has one damaged and the
other spared, so nothing in the table can tell the two apart.
</details>
<!-- #endregion -->

## Summary

- A place can be active in a task without being needed, and a cut link can cost a task although every place is intact.
- A score means something against its norms. One shared resource can give a single dissociation; with fixed needs and no
  chance, it cannot give two opposite ones.
- A lesion map marks what the task needs and also what is damaged together with it. People who have one place damaged and
  the other spared can tell the two apart; more people of the same kind do not.
- Different sources can give the same voltages, so EEG loses the place. Two events close in time give one fMRI rise, so
  fMRI loses the time.
- In one person's recording, the rhythm from 8 to 12 cycles a second grew at every electrode when the eyes were closed,
  and most at one toward the back of the head. That does not say where its source is.
- To practice by hand, go to the [exercise page](l03_exercises_brain_networks_methods.qmd).
