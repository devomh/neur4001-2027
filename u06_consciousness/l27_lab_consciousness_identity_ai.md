---
title: "Lab: Consciousness, Identity and Artificial Intelligence: Four Theories, and What Would Tell Them Apart"
unit: "VI"
lesson: 27
type: lab
tags: [consciousness, global-workspace, recurrent-processing, higher-order-theories, integrated-information, evidence, artificial-intelligence]
difficulty: introductory
duration: "60 mins"
---

# Lab: Consciousness, Identity and Artificial Intelligence: Four Theories, and What Would Tell Them Apart

**Goal:** find the line that a signal must cross to be broadcast in a model of the workspace; find the cases that separate four theories of consciousness; count
how whole a small network is, and compare two networks that give the same answers; and then read a real record of the experiments that support or challenge the
four theories. This lab goes with the concept page
[Consciousness, Identity and Artificial Intelligence: Four Theories, and What Would Tell Them Apart](l27_concept_consciousness_identity_ai.qmd), which has the sources of what is said there
about the theories.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked runs and question (a) of Steps 1, 2 and 3 go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u06_consciousness/l27_lab_consciousness_identity_ai.ipynb)

## Setup

- **What is invented and what is real.** Steps 1 to 3 are invented models: we chose their numbers, their states and their networks. Exercise 1 has published counts.
- **Nothing to install or download.** The lab uses only Python's own library, and the counts are typed in their cell.
- **What the models are for.** They are made to think with, and none of these cells measures consciousness.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of
[Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-people). **Fits the evidence:** the claim says no more than the evidence
shows. **Too strong:** the evidence supports a weaker version of the claim itself, with the same subject and direction, and a smaller size, a narrower
condition or a "can". **Not supported:** the evidence goes against it, or there is none, and no such version is left. If a claim is too strong,
rewrite it so that it fits.

The next cell has the imports and the numbers of the model of [the workspace](l27_concept_consciousness_identity_ai.qmd#c2-workspace). A signal gives a first **kick**, the activity at the start. At each step
the activity is multiplied by the gain, 2, and the brake takes 30 away. The **line** is the brake divided by the gain minus 1: there, what the gain adds is exactly
what the brake takes.

```python
from itertools import combinations, product

GAIN, BRAKE = 2, 30          # the loop feeds activity back; the brake takes from it
LINE = BRAKE / (GAIN - 1)
print(f"a kick over {LINE:.0f} feeds itself; under it, it fades")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
a kick over 30 feeds itself; under it, it fades
~~~
</details>

The gain is over 1, so the distance to the line grows at every step: a kick over the line climbs away from it, and a kick under the line falls away from it.
<!-- #endregion -->

## Step 1: All or none

In the global workspace theory a content is conscious when it is **broadcast** to many specialized systems at once. In the model, a kick is broadcast if its activity reaches 100.
The function `workspace` gives the kick and then the activity after each step, kept between 0 and 100; `path[-1]` is the last value of the list so far.

The cell runs three kicks. Then it gives signals of four strengths, three trials each: chance takes 10 from the kick, leaves it as it is or adds 10. For
each strength it prints where the three trials end, and their mean.

```python
def workspace(kick, gain=GAIN, brake=BRAKE, steps=8):
    """The kick, then the activity after each step."""
    path = [kick]
    for _ in range(steps):
        path.append(min(100, max(0, gain * path[-1] - brake)))
    return path

for kick in (20, 28, 35):
    print(f"kick {kick}: {workspace(kick)}")

print("strength   three trials    mean")
for strength in (15, 25, 35, 45):
    ends = [workspace(strength + chance)[-1] for chance in (-10, 0, 10)]
    print(f"{strength:5d}      {str(ends):15s} {sum(ends) / 3:4.0f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
kick 20: [20, 10, 0, 0, 0, 0, 0, 0, 0]
kick 28: [28, 26, 22, 14, 0, 0, 0, 0, 0]
kick 35: [35, 40, 50, 70, 100, 100, 100, 100, 100]
strength   three trials    mean
   15      [0, 0, 0]          0
   25      [0, 0, 100]       33
   35      [0, 100, 100]     67
   45      [100, 100, 100]  100
~~~
</details>

- **Single kicks.** A kick of 28 ends at 0 and one of 35 at 100. No kick here ends in between.
- **Trials and their mean.** The mean goes 0, 33, 67, 100, as if the signal were seen a little more each time. But every single trial ended at 0 or at 100. What rises with the
  strength is how many of the three trials cross the line.
<!-- #endregion -->

**(a)** Predict: where does a kick of 29 end, and where does one of 33? After how many steps does the second one reach 100?

```python
# (a) Predict first. Then uncomment and run.
# for kick in (29, 33):
#     print(f"kick {kick}: {workspace(kick)}")
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
for kick in (29, 33):
    print(f"kick {kick}: {workspace(kick)}")
~~~

~~~text
kick 29: [29, 28, 26, 22, 14, 0, 0, 0, 0]
kick 33: [33, 36, 42, 54, 78, 100, 100, 100, 100]
~~~

The kick of 29 fades: 29, 28, 26, 22, 14, 0. The kick of 33 is broadcast: 33, 36, 42, 54, 78, 100, so it reaches 100 after 5 steps. The first number of each list is the kick
itself, before any step.
</details>
<!-- #endregion -->

**(b)** Now the brake is 40, and the gain is still 2. Complete the line with the smallest whole kick that is broadcast. To check it, try the whole number just below it too.

**(c)** Judge with the trials that the worked cell printed: "The mean rises smoothly with the strength, so in this model seeing is a matter of degree."

```python
# (b) Complete the blank, then uncomment.
# print(workspace(____, brake=40)[-1])
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
print(workspace(41, brake=40)[-1])
print(workspace(40, brake=40)[-1])
~~~

~~~text
100
40
~~~

**(b)** 41. With a gain of 2 the line is the brake itself, here 40, and a kick exactly on the line stays there: twice 40, minus 40, is 40 again.

**(c)** **Not supported.** Every printed trial ends at 0 or at 100, and so does any kick that is off the line, given enough steps. The mean only counts how many of the trials ended at 100.
To know whether seeing is all or none or a matter of degree, look at single trials.
</details>
<!-- #endregion -->

## Step 2: Which case separates

Each of the four theories asks something else of a state before it calls it conscious. In this step a state is described only by the **marks** it has:

| Theory | Its mark | What the mark means |
|:--|:--|:--|
| Recurrent processing | `loops` | later sensory areas answer back to earlier ones |
| Global workspace | `shared` | the content is broadcast |
| Higher-order | `noted` | the system represents that it is in this state |
| Integrated information | `whole` | the state belongs to a group of units that cannot be reduced to parts |

A state is a set of words, and `set()` is the empty one: a state with no mark. The five states and their marks are invented, like those of [the concept page](l27_concept_consciousness_identity_ai.qmd#c2-split).
A case **separates** two theories if one of them says yes, this is conscious, and the other says no. Four theories make 6 pairs. For each state, the cell prints how many pairs
it separates and which theories say yes. In `split`, `(a in yes(marks)) != (b in yes(marks))` is true when one of the two theories says yes and the other does not.

```python
THEORIES = {"recurrent": "loops", "workspace": "shared",
            "higher-order": "noted", "integrated": "whole"}
CASES = {
    "seen and told": {"loops", "shared", "noted", "whole"},
    "masked": set(),
    "attention elsewhere": {"loops", "whole"},
    "lost in a film": {"loops", "shared", "whole"},
    "an idle grid": {"whole"},
}
PAIRS = list(combinations(THEORIES, 2))

def yes(marks):
    """The theories that call a state with these marks conscious."""
    return [theory for theory, mark in THEORIES.items() if mark in marks]

def split(marks):
    """The pairs of theories that disagree about that state."""
    return [(a, b) for a, b in PAIRS if (a in yes(marks)) != (b in yes(marks))]

for name, marks in CASES.items():
    print(f"{name:20s}{len(split(marks))} of {len(PAIRS)} pairs;",
          "yes:", ", ".join(yes(marks)) or "none")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
seen and told       0 of 6 pairs; yes: recurrent, workspace, higher-order, integrated
masked              0 of 6 pairs; yes: none
attention elsewhere 4 of 6 pairs; yes: recurrent, integrated
lost in a film      3 of 6 pairs; yes: recurrent, workspace, integrated
an idle grid        3 of 6 pairs; yes: integrated
~~~
</details>

- **Two cases separate nothing.** About a picture that is seen and told, the four theories say yes; about a masked one, the four say no. An experiment that compares only those two cannot choose
  between the theories by what each calls conscious.
- **The other three separate some pairs.** Attention elsewhere separates 4, and the film and the idle grid 3 each.
- **The idle grid** has no loops at work and shares nothing, and integrated information still says yes: for that theory the wiring counts, not what runs on it.
<!-- #endregion -->

**(a)** Attention elsewhere separates 4 of the 6 pairs. Predict which two pairs it leaves together, and then print them.

```python
# (a) Predict first. Then uncomment and run.
# separated = split(CASES["attention elsewhere"])
# print([pair for pair in PAIRS if pair not in separated])
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
separated = split(CASES["attention elsewhere"])
print([pair for pair in PAIRS if pair not in separated])
~~~

~~~text
[('recurrent', 'integrated'), ('workspace', 'higher-order')]
~~~

Recurrent and integrated both say yes, and workspace and higher-order both say no. Two theories on the same side are not separated.
</details>
<!-- #endregion -->

**(b)** Invent a state with two marks that, together with attention elsewhere, separates every pair. Complete its marks: the cell must print 6. How many answers are there?

**(c)** Judge: "People asked afterwards say that they were not conscious of the unattended thing, so the workspace theory is right."

```python
# (b) Complete the blanks, then uncomment.
# mine = {"____", "____"}
# print(len(set(split(mine)) | set(split(CASES["attention elsewhere"]))))
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
mine = {"loops", "shared"}
print(len(set(split(mine)) | set(split(CASES["attention elsewhere"]))))

for marks in combinations(THEORIES.values(), 2):
    if len(set(split(marks)) | set(split(CASES["attention elsewhere"]))) == 6:
        print(marks)
~~~

~~~text
6
('loops', 'shared')
('loops', 'noted')
('shared', 'whole')
('noted', 'whole')
~~~

**(b)** There are 4 answers: one of `loops` and `whole`, and one of `shared` and `noted`. The new state has to separate the two pairs that (a) left together, so it takes one mark
from each of them.

**(c)** **Not supported.** To report a thing a person needs its content to be shared, and here it is not. So all four theories expect the answer "I was not conscious of it",
also the two that say there was an experience. The ratio of the probabilities that any two of them give to that answer is about 1, and it moves the odds between them hardly at all.
</details>
<!-- #endregion -->

## Step 3: Cuts and twins

Integrated information theory asks how far a network acts on itself as a whole. Its own measure, $\Phi$, is not what we compute here. We use a **stand-in**, a count of links, that shares two
things with the theory: the wiring counts, and links that never lead back give zero.

- **A cut** divides a group of units in two parts and takes away the links from the first part to the second. It leaves those that go back.
- **The weakest cut** of the group is the one that breaks the fewest links.
- **The integration** of a network is the highest weakest cut of any group of two or more of its units.

The cell takes four units, A to D, wired in four ways. `AB` is a link from A to B. In the code, `for a, b in links` takes the two letters of each link apart.

```python
WIRINGS = {
    "one way": "AB BC CD",
    "ring": "AB BC CD DA",
    "two pairs": "AB BA BC CD DC",
    "all to all": "AB AC AD BA BC BD CA CB CD DA DB DC",
}

def weakest(links, group):
    """The fewest links that a one-way cut of the group breaks."""
    broken = []
    for size in range(1, len(group)):
        for part in combinations(group, size):
            rest = set(group) - set(part)
            broken.append(sum(a in part and b in rest for a, b in links))
    return min(broken)

def integration(links):
    """The highest weakest cut of any group of two or more units."""
    units = sorted(set("".join(links)))
    return max(weakest(links, group) for size in range(2, len(units) + 1)
               for group in combinations(units, size))

for name, text in WIRINGS.items():
    links = text.split()
    print(f"{name:11s}weakest cut of the four {weakest(links, 'ABCD')},",
          f"integration {integration(links)}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
one way    weakest cut of the four 0, integration 0
ring       weakest cut of the four 1, integration 1
two pairs  weakest cut of the four 0, integration 1
all to all weakest cut of the four 3, integration 3
~~~
</details>

- **One way:** D has no link out, so the cut from D to the rest breaks nothing. The same happens in every smaller group, and the integration is 0.
- **Ring:** one more link, and every one-way cut of the four breaks at least one.
- **Two pairs:** nothing leads from C and D back to A and B, so the four together have 0. But A and B have links both ways, and so have C and D: each pair by itself has 1.
- **All to all:** the weakest cut of the four breaks 3 links.
<!-- #endregion -->

Now two networks that do the same job: they say whether the number of 1s among four bits is odd. The **looped** one takes the bits one at a time: it has an input X, a unit N ("now") and a unit K
("kept") that holds the last answer and gives it back to N. The **unrolled** one has four inputs and a new unit for each sum, P, Q and R. The cell gives both networks every
input of four bits and then computes their integrations.

```python
def looped(bits):
    """Is the number of 1s odd? The unit now, and one that keeps its value."""
    kept = 0
    for bit in bits:
        now = (bit + kept) % 2
        kept = now
    return now

def unrolled(bits):
    """The same with a new unit for each sum, and no way back."""
    a, b, c, d = bits
    p = (a + b) % 2
    q = (p + c) % 2
    return (q + d) % 2

LOOPED = "XN NK KN"                  # X the input, N now, K kept
UNROLLED = "aP bP PQ cQ QR dR"
inputs = list(product([0, 1], repeat=4))
print("the same answer to all", len(inputs), "inputs:",
      all(looped(bits) == unrolled(bits) for bits in inputs))
print("integration: looped", integration(LOOPED.split()),
      "and unrolled", integration(UNROLLED.split()))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
the same answer to all 16 inputs: True
integration: looped 1 and unrolled 0
~~~
</details>

No input of four bits tells the two networks apart, and their integrations differ: 1 and 0. In the looped one, N and K act on each other. In the unrolled one, no link leads back.
<!-- #endregion -->

**(a)** Give the ring its links in the other direction too: `AB`, `BC`, `CD`, `DA`, `BA`, `CB`, `DC`, `AD`. Predict its integration, and then compute it.

```python
# (a) Predict first. Then uncomment and run.
# both_ways = "AB BC CD DA BA CB DC AD".split()
# print(integration(both_ways))
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
both_ways = "AB BC CD DA BA CB DC AD".split()
print(integration(both_ways))
~~~

~~~text
2
~~~

The integration is 2. Cutting off one unit breaks its two links out, one to each neighbor, and no cut of the four breaks fewer. A smaller group gives at most 1.
</details>
<!-- #endregion -->

**(b)** The one-way network has a weakest cut of 0. Complete the line with the one link that brings it over 0.

**(c)** Judge: "The two networks give the same answers, so if one is conscious the other is too."

```python
# (b) Complete the blank, then uncomment.
# print(weakest(WIRINGS["one way"].split() + ["____"], "ABCD"))
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
print(weakest(WIRINGS["one way"].split() + ["DA"], "ABCD"))
~~~

~~~text
1
~~~

**(b)** `DA`. Only it leads from the end back to the start: D had no link out, and A had no link in. With it, the network is the ring.

**(c)** **Too strong.** "By a theory that looks only at a system's answers, if one is conscious the other is too" fits. The four theories of this lesson look inside, at the wiring or at
how contents are used, and no input of four bits shows that.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: A record of support

How often do experiments support each theory? The counts below come from [the ConTraSt database](https://contrastdb.tau.ac.il) (Yaron and others, 2022), whose data are under the license
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It collects published experiments and shows each as supporting or challenging theories of consciousness. We read the counts on 2026-12-25.
"Recurrent" stands for the database's family "first order and predictive processing".

Each pair is (supporting, challenging).

- **`RECORD`** splits the experiments by how the theory came in: `driven`, planned to test a prediction of a theory; `mentioning`, the theory is only named in the introduction;
  `post hoc`, brought in to read the results.
- **`ABOUT`** splits the same experiments by what they were about: a `content`, a `state`, or `both`.

The given cell adds up the rows of each theory: `zip(*rows.values())` puts the supporting counts together, and the challenging ones.

```python
# (supporting, challenging) experiments: ConTraSt database, read on 2026-12-25,
# https://contrastdb.tau.ac.il, CC BY-SA 4.0
RECORD = {
    "workspace": {"driven": (75, 39), "mentioning": (65, 11), "post hoc": (104, 7)},
    "recurrent": {"driven": (58, 21), "mentioning": (30, 3), "post hoc": (57, 0)},
    "integrated": {"driven": (39, 6), "mentioning": (41, 3), "post hoc": (49, 1)},
    "higher-order": {"driven": (7, 8), "mentioning": (1, 3), "post hoc": (6, 0)},
}
ABOUT = {
    "workspace": {"content": (164, 50), "state": (63, 6), "both": (17, 1)},
    "recurrent": {"content": (139, 22), "state": (5, 2), "both": (1, 0)},
    "integrated": {"content": (23, 5), "state": (97, 5), "both": (9, 0)},
    "higher-order": {"content": (10, 7), "state": (4, 4), "both": (0, 0)},
}

def share(pair):
    """The share of the experiments that support the theory."""
    return pair[0] / sum(pair)

for theory, rows in RECORD.items():
    total = [sum(column) for column in zip(*rows.values())]
    print(f"{theory:13s}supporting {total[0]:3d}, challenging {total[1]:2d}:",
          f"{share(total):.1%}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
workspace    supporting 244, challenging 57: 81.1%
recurrent    supporting 145, challenging 24: 85.8%
integrated   supporting 129, challenging 10: 92.8%
higher-order supporting  14, challenging 11: 56.0%
~~~
</details>

Each theory has more experiments for it than against it, and integrated information has the highest share. Before you read that as a ranking, ask how the experiments came in.
<!-- #endregion -->

**(a)** For each theory, find the `share` of the `driven` experiments and of the `post hoc` ones. Then add over the four theories (an experiment counts once for each theory it bears on): how many of the
253 `driven` ones challenge, and how many of the 224 `post hoc` ones?

**(b)** Of the experiments that support each theory, what share is about a state alone?

**(c)** Judge each claim:

1. "In this record, experiments planned to test a theory challenge it more often than those that bring it in afterwards."
2. "Integrated information has the highest share of support, so it is the best confirmed theory."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for theory, rows in RECORD.items():
    print(f"{theory:13s}driven {share(rows['driven']):.1%},",
          f"post hoc {share(rows['post hoc']):.1%}")

for how in ("driven", "post hoc"):
    against = sum(rows[how][1] for rows in RECORD.values())
    total = sum(sum(rows[how]) for rows in RECORD.values())
    print(f"{how}: {against} of {total} challenge")

for theory, rows in ABOUT.items():
    supporting = sum(pair[0] for pair in rows.values())
    print(f"{theory:13s}a state alone {rows['state'][0] / supporting:.1%}")
~~~

~~~text
workspace    driven 65.8%, post hoc 93.7%
recurrent    driven 73.4%, post hoc 100.0%
integrated   driven 86.7%, post hoc 98.0%
higher-order driven 46.7%, post hoc 100.0%
driven: 74 of 253 challenge
post hoc: 8 of 224 challenge
workspace    a state alone 25.8%
recurrent    a state alone 3.4%
integrated   a state alone 75.2%
higher-order a state alone 28.6%
~~~

**(a)** The share of support is lower among the `driven` experiments for each of the four theories. Together, 74 of the 253 `driven` ones challenge, and 8 of the 224 `post hoc` ones.

**(b)** 25.8% for the workspace, 3.4% for recurrent, 75.2% for integrated information and 28.6% for higher-order.

**(c)**

1. **Fits the evidence.** By (a), it is so for all four theories, and the claim speaks only of this record. It does not say why.
2. **Not supported.** The share is the highest, but the experiments differ in kind: by (b), three quarters of the support for integrated information is about a state alone, and only 3.4% of
   the support for recurrent is. And nobody drew these experiments by lot: the count also reflects which ones were chosen, how they were planned and how they were read.
</details>
<!-- #endregion -->

## Summary

- In the workspace model every single trial ended at 0 or at 100, and the mean over trials rose with the strength of the signal. Only the single trials show which of the two you have.
- A case tells two theories apart only if one says yes and the other no. Seen and told, or masked, the four theories agree; the cases between them do the work, and where nothing is
  shared there is no report to decide.
- In the lesson's count of links, a network whose links never lead back has an integration of 0. Two networks gave the same answer to all 16 inputs and had integrations of 1 and 0.
- In the record, experiments planned to test a theory challenged it more often than those that brought it in afterwards. A count of support also reflects how the experiments were
  chosen, planned and read.
- Next, Lesson 28: stimulating the brain, trials, and the ethics of research.
