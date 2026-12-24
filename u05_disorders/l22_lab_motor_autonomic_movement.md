---
title: "Lab: Motor, Autonomic and Movement Disorders: A Way, a Gate and Two Pulls"
unit: "V"
lesson: 22
type: lab
tags: [motor-pathway, parkinson, basal-ganglia, anisocoria, deep-brain-stimulation, stroke-recovery, physionet, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Motor, Autonomic and Movement Disorders: A Way, a Gate and Two Pulls

**Goal:** open a gate with less and less dopamine; find which pull of which eye is weak; see a "recovery" appear where nothing links the end to the
start; and then read real recordings of a finger, with a stimulator of the brain on and off. This lab goes with the concept page
[Motor, Autonomic and Movement Disorders: A Way, a Gate and Two Pulls](l22_concept_motor_autonomic_movement.qmd), which has the sources of what is
said there about people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked runs and question (a) of Steps 1 and 2 go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u05_disorders/l22_lab_motor_autonomic_movement.ipynb)

## Setup

- **What is real here.** Steps 1 to 3 are invented: their gate, their eyes and their people are numbers of a model. Exercises 1 and 2 use real
  recordings.
- **One cell downloads.** The given cell of Exercise 1, in *Your Turn*, downloads 1.7 MB. Colab has every package.
- **What this lab is not.** Nothing here diagnoses anyone. Sudden signs of a stroke, or a sudden small or wide pupil with pain or a drooping lid, need
  emergency help at once. Nobody should change a medicine without the doctor who prescribes it.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of
[Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-people). **Fits the evidence:** the claim says no more than the evidence
shows. **Too strong:** a weaker version of the claim itself fits. **Not supported:** the evidence goes against it, or there is none, and no weaker
version fits. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and one movement at the invented gate of [the concept page](l22_concept_motor_autonomic_movement.qmd#c2-gate). The cortex
asks for the movement with a strength of 10, the **ask**, and the dopamine, a number from 0 to 1, is 0.8. The gate has a **hold** of 10 at rest. The go
way takes the dopamine times the ask from the hold, and the stop way adds the rest of the ask to it.

```python
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ask, dopamine = 10, 0.8
go = dopamine * ask
stop = (1 - dopamine) * ask
print(f"go {go:.0f}, stop {stop:.0f}, hold {10 - go + stop:.0f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
go 8, stop 2, hold 4
~~~
</details>

Go takes 8 away from the hold at rest, and stop puts 2 back: 10 - 8 + 2 = 4. The limit of this gate is 5, and
a movement starts when its hold is **under** the limit. This one starts.
<!-- #endregion -->

## Step 1: Open the gate

Now the same rule as a function, for any ask and any dopamine. Two things are new:

- `cut` is the part of the stop way that is cut: 0 is none of it, and 1 is all of it;
- `first` lets the ask grow by 1 at each step, and gives the step at which the movement starts. Its "never" means "not within 100 steps".

The run takes the concept page's two asks, 10 and 5, and then `first` with the dopamine of 0.8.

```python
def hold(ask, dopamine, cut=0):
    """What holds a movement back: go takes from it, stop adds to it."""
    go = dopamine * ask
    stop = (1 - dopamine) * ask * (1 - cut)
    return round(max(0, 10 - go + stop), 6)

def first(dopamine, cut=0):
    """The ask grows by 1 each step: the step at which the movement starts."""
    for ask in range(1, 101):
        if hold(ask, dopamine, cut) < 5:
            return ask
    return "never"

print("ask 10:", hold(10, 0.8), "  ask 5:", hold(5, 0.8))
print("starts at step", first(0.8))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
ask 10: 4.0   ask 5: 7.0
starts at step 9
~~~
</details>

With the same dopamine, the ask of 10 starts its movement and the ask of 5 does not: a hold of 7 is over the limit. An ask that grows step by step gets
through at step 9, the first whole number over 8.33, the ask that this gate needs.
<!-- #endregion -->

**(a)** Predict, and then run `first(0.6)` and `first(0.4)`.

**(b)** Complete `hold(10, ____)` with the least dopamine, in hundredths, at which an ask of 10 starts its movement. Compute it first.

**(c)** The dopamine stays at 0.4, and the stop way is cut. Run `first(0.4, cut=1)`, and then `first(0.4, cut=0.5)`. What let the movement start?

**(d)** Someone says: "The model shows how deep brain stimulation works." In deep brain stimulation a wire gives electrical pulses to a nucleus of the
brain. Judge the claim. What does the model leave out?

```python
# (a) Predict first. Then uncomment the line and run it.
# print(first(0.6), first(0.4))

# (b) Compute first. Then complete the line, and uncomment it.
# print(hold(10, ____))

# (c) Uncomment the line and run it.
# print(first(0.4, cut=1), first(0.4, cut=0.5))
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print(first(0.6), first(0.4))
print(hold(10, 0.76), hold(10, 0.75))
print(first(0.4, cut=1), first(0.4, cut=0.5), first(0.4, cut=0.3))
~~~

~~~text
26 never
4.8 5.0
13 51 never
~~~

**(a)** 26, and never. With a dopamine of 0.6 the ask must be over 25, so the movement starts, but late. With 0.4 the stop way adds more than the go way
takes: a stronger ask only raises the hold.

**(b)** 0.76. With an ask of 10 and a dopamine $d$, the hold is $10 - 10d + 10(1 - d) = 20 - 20d$. It is under 5 when $d$ is over 0.75. One hundredth less,
0.75, and the hold is exactly the limit, not under it.

**(c)** With the whole stop way cut the movement starts at step 13, and with half of it cut at step 51. The dopamine is no higher than before. The movement
starts because go is over the stop that is left. The last run of the solution cuts less, 0.3 of the stop way: there go is not over the stop that is left, and
the answer is again "never".

**(d)** Too strong. The model shows one way in which it could work: enough of the stop way cut lets a movement through. How the current acts is not settled. The model
leaves out the tremor, the side of the body, and the time course. A claim that fits: "The model shows one way in which deep brain stimulation could help a
movement to start."
</details>

In the model, a movement can be missing although nothing is wrong with the ask, and there is more than one way to open the gate again.
<!-- #endregion -->

## Step 2: Two lights, two pupils

The next cell has an invented eye, that of [the concept page](l22_concept_motor_autonomic_movement.qmd#c3-pulls). Its pupil has a base of 4 mm. One pull widens
it, by 1 mm in the light and by 3 mm in the dark. The other pull narrows it, by 2 mm in the light and by nothing in the dark. Damage leaves only a part of a pull: `widen=0.5` is
half of the widening pull, and `widen=0` none of it.

`show` compares two eyes, first in the light and then in the dark. The left eye is always healthy, and the right eye has what you name. The first run names
nothing, and the second takes the whole widening pull from the right eye.

```python
def pupil(light, widen=1, narrow=1, base=4):
    """An invented pupil, in mm: one pull widens it, the other narrows it."""
    if light:
        return base + 1 * widen - 2 * narrow
    return base + 3 * widen

def show(**right):
    """The left eye is healthy; the right one has what is named."""
    for name, light in [("light", True), ("dark ", False)]:
        r, l = pupil(light, **right), pupil(light)
        print(f"{name}  right {r:.1f}  left {l:.1f}  right - left {r - l:+.1f}")

show()
print("the right widening pull lost:")
show(widen=0)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
light  right 3.0  left 3.0  right - left +0.0
dark   right 7.0  left 7.0  right - left +0.0
the right widening pull lost:
light  right 2.0  left 3.0  right - left -1.0
dark   right 4.0  left 7.0  right - left -3.0
~~~
</details>

Two healthy eyes have equal pupils in both lights. Without the widening pull, the right pupil is the smaller one in both lights, by 1 mm in the light and by 3 mm in
the dark. The dark is where the widening pull has most to do, so its loss shows most there. This gives the rule of
[the concept page](l22_concept_motor_autonomic_movement.qmd#c3-which):

- a difference that grows clearly in the dark points to a weak widening pull, of the smaller pupil;
- a difference that grows clearly in the light points to a weak narrowing pull, of the larger pupil;
- a small and steady difference is common in healthy people.
<!-- #endregion -->

**(a)** Half of the right widening pull is left. Predict the four sizes, and then run `show(widen=0.5)`. In which light does the difference grow?

**(b)** Another pair of eyes: in the light the right pupil has 3.5 mm, and in the dark 7 mm. The left eye is healthy. Which pull is weak, and how much of it is left?
Complete `show(narrow=____)`.

**(c)** The right eye loses both pulls: `show(widen=0, narrow=0)`. What does the rule of the dark find, and what does it miss?

**(d)** A healthy person has a slightly larger right pupil: `show(base=4.5)`. How does this differ from (a)?

```python
# (a) Predict first. Then uncomment the line and run it.
# show(widen=0.5)

# (b) Complete the line with the part of the pull that is left, then uncomment it.
# show(narrow=____)

# (c) Uncomment the line and run it.
# show(widen=0, narrow=0)

# (d) Uncomment the line and run it.
# show(base=4.5)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
show(widen=0.5)
print("(b)")
show(narrow=0.75)
print("(c)")
show(widen=0, narrow=0)
print("(d)")
show(base=4.5)
~~~

~~~text
light  right 2.5  left 3.0  right - left -0.5
dark   right 5.5  left 7.0  right - left -1.5
(b)
light  right 3.5  left 3.0  right - left +0.5
dark   right 7.0  left 7.0  right - left +0.0
(c)
light  right 4.0  left 3.0  right - left +1.0
dark   right 4.0  left 7.0  right - left -3.0
(d)
light  right 3.5  left 3.0  right - left +0.5
dark   right 7.5  left 7.0  right - left +0.5
~~~

**(a)** In mm, right and left: 2.5 and 3 in the light, 5.5 and 7 in the dark. The differences are 0.5, then 1.5: the difference grows in the dark.

**(b)** The narrowing pull is weak, and 0.75 of it is left. In the dark the right pupil has the 7 mm of a healthy eye, so its base and its widening pull are whole. In
the light it should have 4 + 1 - 2 = 3 mm and has 3.5 mm: the narrowing pull takes only 1.5 mm of its 2 mm.

**(c)** The right pupil has 4 mm in both lights, and the differences are 1, then 3. The difference grows clearly in the dark, and there the right pupil is the
smaller: the rule finds the weak widening pull of the right eye. It misses the narrowing one. Two things in the light show that one: the right pupil is the larger there, and it does not
react to the light at all.

**(d)** The right pupil is 0.5 mm larger in both lights, and it reacts as much as the left: each of them is 4 mm wider in the dark. In (a) the difference grows from one light
to the other; here it stays the same.
</details>

One look in one light is not enough: in the light, (b) and (d) print the same line. Only the dark tells them apart.
<!-- #endregion -->

## Step 3: A recovery without a rule

After a stroke, the movement of an arm can be scored from 0 to 66 points, where 66 is the top. The **loss** is 66 minus the start, and the **gain** is the end minus the start.
A well-known rule says that most people regain about 70% of what a stroke took. [The concept page](l22_concept_motor_autonomic_movement.qmd#c4-start) looks at
the evidence. Here you look at the arithmetic.

The next cell invents 1,000 people. Each one gets a start, and then an end that is drawn without a look at the start: in this world the start says nothing about the end, and
some people end lower than they began. `compare` prints two correlations, that of the start with the end, and that of the loss with the gain. Before you run it, say what you expect from each.

```python
def compare(start, end):
    """Two correlations: start with end, and loss with gain."""
    ends = np.corrcoef(start, end)[0, 1]
    gains = np.corrcoef(66 - start, end - start)[0, 1]
    print(f"start with end {ends:.2f}, loss with gain {gains:.2f}")

rng = np.random.default_rng(22)
start = rng.integers(0, 60, 1000)  # points of 66, soon after the stroke
end = rng.integers(0, 67, 1000)  # months later, drawn without a look at start
compare(start, end)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
start with end -0.03, loss with gain 0.68
~~~
</details>

The start and the end have almost nothing to do with each other. Still, the people who lost more gained more, with a correlation of 0.68. Nobody recovered by a rule here. The start
is inside both numbers, because it is taken away in the loss and in the gain: a low start makes both of them large.
<!-- #endregion -->

**(a)** Deal the ends out to other people: `compare(start, np.random.default_rng(1).permutation(end))`. What changed?

**(b)** Now nearly everybody ends near the top, again without a look at the start: `compare(start, np.random.default_rng(2).integers(58, 67, 1000))`. The ends
go from 58 to 66 points.

**(c)** Build a world in which the 70% rule is true, up to some noise. Complete the line that makes `rule`, and then run `compare(start, rule)`.

**(d)** Which correlation tells (c) from (a) and (b)? What would you ask a study that reports only the other one?

```python
# (a) Uncomment the line and run it.
# compare(start, np.random.default_rng(1).permutation(end))

# (b) Uncomment the line and run it.
# compare(start, np.random.default_rng(2).integers(58, 67, 1000))

# (c) Complete the line with a part of the loss, then uncomment both.
# rule = start + ____ * (66 - start) + np.random.default_rng(3).normal(0, 4, 1000)
# compare(start, rule)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
compare(start, np.random.default_rng(1).permutation(end))
compare(start, np.random.default_rng(2).integers(58, 67, 1000))
rule = start + 0.7 * (66 - start) + np.random.default_rng(3).normal(0, 4, 1000)
compare(start, rule)
~~~

~~~text
start with end -0.03, loss with gain 0.68
start with end -0.05, loss with gain 0.99
start with end 0.79, loss with gain 0.95
~~~

**(a)** Almost nothing: with other people's ends, the two correlations are the same to two decimals. The 0.68 does not need that a person's start and end belong together.

**(b)** The loss and the gain now go together almost perfectly, 0.99, and the start still says nothing of the end. When nearly everybody ends near the top, the gain is
almost the whole loss, whatever the start was.

**(c)** The number is 0.7. In this world the start does say something about the end: their correlation is 0.79. The noise takes some of the ends past 66, the top of the
score, which no real score could do.

**(d)** The first one, of the start with the end: 0.79 in (c), and near 0 in (a) and (b). The loss with the gain does not tell them apart: it is 0.95 with the rule, and 0.99 in (b) without it.
Ask the study for the ends against the starts.
</details>

A high correlation of loss and gain can come from a rule, and it can come from the subtraction alone. The number does not say which.
<!-- #endregion -->

## Your Turn

In both exercises you write the code. Exercise 2 uses the given cell of Exercise 1, and the function `mm` that you write there. If you did not write it, copy it from the solution of Exercise 1.

### Exercise 1: Twelve fingers

The recordings are from [Effect of Deep Brain Stimulation on Parkinsonian Tremor](https://physionet.org/content/tremordb/1.0.0/), version 1.0.0 (Beuter, Titcombe and Glass, 2001),
on PhysioNet, under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The dataset has 16 people with Parkinson's disease who have a
stimulator: a wire gives electrical pulses to a nucleus of the brain. The 12 people here are those who were recorded without medicine both with the stimulator on and with it off. A person is called by the file's letters, such as g2, and nothing more is said of them. For each one, a file
has the speed of one finger **at rest**, 100 values a second, for one to two minutes. The dataset puts four of them in a group with a large tremor, `LARGE`, and eight in a group with
a small one, `SMALL`. Each person has four recordings:

- **on**, **off** and **off 60:** without medicine, and with the stimulator on, off, and 60 minutes after it was stopped;
- **medicine:** with medicine, and with the stimulator off.

The next cell is given. You do not need to follow how it reads the files. It makes two things for you:

- `size(who, state)` is the **typical speed** of the finger, the SD of its speed: one number for one recording, in the unit of the file. It counts every movement of the finger,
  not only a tremor;
- `unit[who, state]` is that unit.

```python
URL = "https://physionet-open.s3.amazonaws.com/tremordb/1.0.0"
LARGE = {"g2": "rit", "s6": "let", "s7": "rit", "s8": "let"}  # person: hand
SMALL = {"g9": "rit", "g10": "let", "g11": "let", "g12": "rit",
         "g13": "rit", "s14": "rit", "s15": "rit", "s16": "let"}
STATES = {"on": "ref", "off": "rof", "off 60": "r60of", "medicine": "ron"}

def text(address):
    """One file, kept in /tmp."""
    path = Path("/tmp") / ("l22_" + address.replace("/", "_"))
    for attempt in range(5):
        if path.exists() and path.stat().st_size > 0:
            break
        with suppress(OSError):  # no answer in time: ask again
            path.write_bytes(urlopen(f"{URL}/{address}", timeout=20).read())
    return path.read_text()

def finger(job):
    """The speed of a finger at rest, 100 values a second, as in the file."""
    who, state = job
    folder = STATES[state] + ("h" if who in LARGE else "l")
    hand = (LARGE | SMALL)[who]
    return np.array(text(f"{folder}/{who}{STATES[state]}.{hand}").split(), float)

def size(who, state):
    """The typical speed: the SD of one recording, in the unit of its file."""
    return speed[who, state].std()

jobs = [(who, state) for who in LARGE | SMALL for state in STATES]
with ThreadPoolExecutor(8) as pool:  # 48 small files, eight at a time
    speed = dict(zip(jobs, pool.map(finger, jobs)))

lines = [line.split() for line in text("file_description.txt").splitlines()]
units = {line[1].split(".")[0]: line[3] for line in lines if len(line) == 7}
unit = {(who, state): units[who + STATES[state]] for who, state in jobs}
print(len(jobs), "recordings, in", sorted(set(unit.values())))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
48 recordings, in ['m/s', 'mm/s']
~~~
</details>

Twelve people with four recordings each are 48. The line also names the units that the files use.
<!-- #endregion -->

**(a)** For s6, s7 and s8, print the size and its unit with the stimulator off and with it on. Going by the sizes alone, which people seem to get worse with it on, and why is that wrong? Complete
`scale = {"m/s": ____, "mm/s": 1}`, and write `mm(who, state)`, the typical speed in mm a second.

**(b)** For the same three people print, in mm a second, off, on and off 60, and the ratio of on to off. Did the tremor come back?

**(c)** Print the ratio of on to off for the eight people of `SMALL`. In how many of them is the finger slower with the stimulator on?

**(d)** Print the ratio of `medicine` to `off` for s6, s7 and s8.

**(e)** Judge each claim, and rewrite it if it is too strong. The person g2 of [the concept page](l22_concept_motor_autonomic_movement.qmd#c4-switch) also counts: 5.0 mm a second on, and 312 off.

1. "The stimulator lowers the tremor of people with Parkinson's disease."
2. "The eight do not need the stimulator."
3. "The fall in s6, s7 and s8 was only a quiet minute."

**Hint:** a ratio of 1 is no change, 0.5 is half the speed, and 2 is twice the speed.

```python
# TODO: (a) print sizes and units, then complete scale and write mm(who, state)
# scale = {"m/s": ____, "mm/s": 1}

# TODO: (b) off, on, off 60, and the ratio of on to off, for s6, s7 and s8

# TODO: (c) the ratio of on to off for the eight of SMALL, and how many are under 1

# TODO: (d) the ratio of medicine to off for s6, s7 and s8
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
three = ["s6", "s7", "s8"]
for who in three:
    for state in ["off", "on"]:
        print(who, state, round(size(who, state), 3), unit[who, state])

scale = {"m/s": 1000, "mm/s": 1}

def mm(who, state):
    """The typical speed in mm a second."""
    return size(who, state) * scale[unit[who, state]]

print("in mm a second: off, on, off 60, ratio of on to off")
for who in three:
    off, on, later = [mm(who, state) for state in ["off", "on", "off 60"]]
    print(f"{who} {off:.0f}, {on:.1f}, {later:.0f}, ratio {on / off:.2f}")

ratios = [mm(who, "on") / mm(who, "off") for who in SMALL]
print("the eight:", ", ".join(f"{ratio:.2f}" for ratio in ratios))
print(sum(ratio < 1 for ratio in ratios), "of", len(ratios), "slower with it on")

drug = [mm(who, "medicine") / mm(who, "off") for who in three]
print("medicine to off:", ", ".join(f"{ratio:.2f}" for ratio in drug))
~~~

~~~text
s6 off 0.273 m/s
s6 on 19.485 mm/s
s7 off 52.921 mm/s
s7 on 14.289 mm/s
s8 off 0.13 m/s
s8 on 7.186 mm/s
in mm a second: off, on, off 60, ratio of on to off
s6 273, 19.5, 206, ratio 0.07
s7 53, 14.3, 63, ratio 0.27
s8 130, 7.2, 383, ratio 0.06
the eight: 2.33, 0.89, 0.51, 0.86, 0.52, 2.25, 0.85, 1.13
5 of 8 slower with it on
medicine to off: 0.05, 0.06, 0.02
~~~

**(a)** s6 and s8 seem to get worse: 0.273 becomes 19.485, and 0.13 becomes 7.186. But their "off" files are in m/s and their "on" files in mm/s, so the two numbers cannot
be compared as they are. One m/s is 1000 mm/s, and that is the missing number of `scale`.

**(b)** Yes, in all three. With the stimulator on, the finger was much slower than with it off; 60 minutes after the stop it was fast again. In s7 and s8 it was even
faster than in the "off" recording.

**(c)** In 5 of the 8. The ratios go from 0.51 to 2.33: in some people about half the speed, in others more than twice. There is no steady change.

**(d)** The ratios are 0.05, 0.06, 0.02. With the medicine the finger was much slower too. But there is only one recording with it for each person, and the dataset does not tell which came first.

**(e)**

1. Too strong. The large fall is in four people with a large tremor, with one recording in each state. In the eight there is no steady change. A claim that fits: "In these people with a large
   tremor it was much smaller with the stimulator on."
2. Not supported. A small tremor at rest is one sign, and they have the stimulator for other signs. These recordings measure only a finger at rest.
3. Not supported. An hour after the stop the tremor was large again, so "off" was no passing burst. And all four people with a large tremor, g2 too, would need a lucky quiet minute just when the
   stimulator was on. In one person alone that is not excluded. The dataset does not tell the order of the recordings, nor whether the people knew the setting.
</details>

A treatment that can be switched makes each person their own comparison, and the recording after the stop is part of it. The units come before all of that.
<!-- #endregion -->

### Exercise 2: The larger, the better?

The four people with a large tremor lost much of it with the stimulator on. Does the stimulator work best where the tremor is largest? This exercise puts the question to the same 12 people, with
what you saw in Step 3.

Use the `mm` of Exercise 1. Make two arrays over the 12 people, `off` and `on`, in the order of `LARGE | SMALL`: the first four values are those of `LARGE`. The **fall** is `off - on`.

**(a)** Compute the correlation of `off` with the fall, to three decimals.

**(b)** Print the four `off` values of `LARGE`, and the largest `on` value of all twelve. Then deal the `on` values out to other people with `np.random.default_rng(s).permutation(on)`, for `s` from 0 to
999, and print the lowest and the highest correlation of `off` with the fall. What does (a) show, then?

**(c)** Compute the ratio `on / off`. Print its median in the first four people, and in the other eight.

**(d)** Judge each claim.

1. "The correlation of (a) shows that the stimulator works best in those with the largest tremor."
2. "In the four with a large tremor, little was left with the stimulator on; in the eight there was no such fall."

```python
# TODO: (a) the arrays off and on, and the correlation of off with off - on

# TODO: (b) the four off values, the largest on value, and a thousand deals

# TODO: (c) the median of on / off in the first four and in the other eight
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
people = list(LARGE | SMALL)
off = np.array([mm(who, "off") for who in people])
on = np.array([mm(who, "on") for who in people])
print(f"off with the fall: {np.corrcoef(off, off - on)[0, 1]:.3f}")

print("off:", ", ".join(f"{who} {mm(who, 'off'):.0f}" for who in LARGE))
print(f"the largest on: {on.max():.1f} ({people[on.argmax()]})")
dealt = []
for s in range(1000):
    other = np.random.default_rng(s).permutation(on)
    dealt.append(np.corrcoef(off, off - other)[0, 1])
print(f"dealt out: from {min(dealt):.3f} to {max(dealt):.3f}")

ratio = on / off
print(f"median ratio: {np.median(ratio[:4]):.2f} and {np.median(ratio[4:]):.2f}")
~~~

~~~text
off with the fall: 0.999
off: g2 312, s6 273, s7 53, s8 130
the largest on: 19.5 (s6)
dealt out: from 0.999 to 1.000
median ratio: 0.06 and 0.87
~~~

**(a)** 0.999.

**(b)** From 0.999 to 1.000: as high with other people's results. The fall contains `off`, and in the four `off` is larger than every `on`. So the fall follows `off`, whoever's `on` is taken
away. The correlation of (a) shows this subtraction, and nothing about for whom the stimulator works best.

**(c)** 0.06 in the four and 0.87 in the eight. A ratio sets each person's `on` against the same person's `off`.

**(d)**

1. Not supported. The correlation is as high when each person gets the result of another, as (b) shows.
2. Fits the evidence. The ratios of Exercise 1 show it one by one: 0.07, 0.27 and 0.06 in s6, s7 and s8, and 5.0 / 312 = 0.02 in g2, against 0.51 to 2.33 in the eight. The medians of (c) are
   their summary. And the claim speaks only of these twelve people in these recordings.
</details>

A fall contains its start, as a gain does in Step 3. Before you read a rule from such a correlation, deal the ends out. If it stays as high, it is no evidence for the rule, and none against it.
<!-- #endregion -->

## Summary

- In the model of the gate, the less dopamine, the stronger the ask that a movement needs, and at 0.5 or less no ask is enough. Cutting enough of the stop way let it start with the dopamine as
  low as before.
- Unequal pupils need two lights. In the model, a weak widening pull shows more in the dark, a weak narrowing pull more in the light, and a harmless difference is the same in both.
- A gain contains its start. Loss and gain went together at 0.68 and 0.99 in worlds where the start said nothing of the end. The start against the end tells.
- In four people with a large tremor, the finger was much slower with the stimulator on, and fast again an hour after the stop. In eight with a small tremor there was no steady change.
- Before two numbers are compared, their units must be the same: two people seemed to get worse only because their files had different units.
