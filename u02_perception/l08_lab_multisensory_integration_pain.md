---
title: "Lab: Multisensory Integration and Pain: When Senses Combine, and When Harm Is Not Felt"
unit: "II"
lesson: 8
type: lab
tags: [multisensory integration, cue combination, causal inference, synesthesia, nociception, pain, spinal relay, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Multisensory Integration and Pain: When Senses Combine, and When Harm Is Not Felt

**Goal:** build small models of two senses that measure one event, of letters that have a color, and of the first two steps of
pain; then damage the last one and see which stimuli still get through. This lab goes with the concept page
[Multisensory Integration and Pain: When Senses Combine, and When Harm Is Not Felt](l08_concept_multisensory_integration_pain.qmd),
which has the sources of what is said here about real people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Steps 1 and 2 go with the class; Steps 3 to 5 and the two exercises of *Your Turn* are for later. Where a question says "before you run", write your answer down first.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u02_perception/l08_lab_multisensory_integration_pain.ipynb)

## Setup

The lab builds small models. Nothing downloads. The people whose numbers you compute are **invented**, and so are the places. Step 5 also
speaks of real people, who feel no pain; the concept page has the sources.

The next cell imports what the lab uses and checks one tool. `norm.pdf(x, 0, SD)` is the height at `x` of a bell curve
centered on 0: the higher the curve, the more expected a measurement near `x` is.

```python
import itertools

import numpy as np
from scipy.stats import norm

print("height of a bell curve of SD 5 at 0:", round(float(norm.pdf(0, 0, 5)), 3))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
height of a bell curve of SD 5 at 0: 0.08
~~~
</details>

This curve comes back in Step 2: it says how far apart a voice and a pair of lips are measured when both come from one place.
<!-- #endregion -->

## Step 1: Combine two senses

In a film, a voice is measured at 5 degrees to the right of straight ahead, with an SD of 4, and the lips are seen at 0. Sharp lips
have an SD of 3, and blurred lips an SD of 12. If voice and lips are one event, where is it?

`combine` weights each place by its reliability, $\frac{1}{\text{SD}^2}$, and gives the combined estimate and its SD
([section 1 of the concept page](l08_concept_multisensory_integration_pain.qmd#c1-combine)). That SD assumes that the errors of
the measurements are independent. `errors` tries the idea out: it puts an event at 0, measures it 20,000 times with two senses, and
gives the typical error of four ways to place it.

```python
def combine(places, sds):
    """The combined estimate and its SD: each place weighted by 1 / SD**2."""
    trust = 1 / np.array(sds)**2
    place = (trust * np.array(places)).sum() / trust.sum()
    return round(float(place), 2), round(float(1 / np.sqrt(trust.sum())), 2)

def errors(sds, n=20000, seed=1):
    """Typical error: the first alone, the second alone, plain mean, combined."""
    seen = np.random.default_rng(seed).normal(0, sds, (n, 2))  # the event is at 0
    trust = 1 / np.array(sds)**2
    rows = [seen[:, 0], seen[:, 1], seen.mean(axis=1), seen @ trust / trust.sum()]
    return [round(float(np.sqrt((r**2).mean())), 1) for r in rows]

print("sharp lips:  ", combine([5, 0], [4, 3]))
print("blurred lips:", combine([5, 0], [4, 12]))
print("typical errors, both SDs 4:", errors([4, 4]))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
sharp lips:   (1.8, 2.4)
blurred lips: (4.5, 3.79)
typical errors, both SDs 4: [4.0, 4.0, 2.8, 2.8]
~~~
</details>

With sharp lips the estimate is at 1.8 degrees, nearer to the lips; with blurred lips it is at 4.5, nearer to the voice. In both cases
its SD is smaller than that of either measurement. When the two SDs are equal, so are the weights, and the combined estimate is the
plain mean: the last two errors agree.
<!-- #endregion -->

**(a) Before you run:** the lips are very sharp, with an SD of 1. Which way does the estimate move? Then compute it.

**(b)** A third measurement of the same event: a hand is seen moving at 2 degrees, with an SD of 6. Combine it with the voice and the
sharp lips. Is the SD smaller than with two measurements?

**(c)** Compute the four typical errors for SDs 4 and 3, and for SDs 4 and 12. When is the plain mean worse than the voice alone?

**(d)** Judge the claim: "Two senses are always better than one." The verdicts are those of Lesson 3. **Fits the evidence:** the
claim says no more than the evidence shows. **Too strong:** a weaker version of the same claim fits it. **Not supported:** the evidence
goes against it, or is no evidence for it, and no such version is left. If the claim is too strong, rewrite it.

```python
# Complete the blanks, then uncomment the lines.
# print("very sharp lips:", combine([5, 0], [4, ____]))
# print("with the hand:  ", combine([5, 0, ____], [4, 3, ____]))
# print("SDs 4 and 3: ", errors([4, ____]))
# print("SDs 4 and 12:", errors([4, ____]))
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
print("very sharp lips:", combine([5, 0], [4, 1]))
print("with the hand:  ", combine([5, 0, 2], [4, 3, 6]))
print("SDs 4 and 3: ", errors([4, 3]))
print("SDs 4 and 12:", errors([4, 12]))
~~~

~~~text
very sharp lips: (0.29, 0.97)
with the hand:   (1.83, 2.23)
SDs 4 and 3:  [4.0, 3.0, 2.5, 2.4]
SDs 4 and 12: [4.0, 12.0, 6.3, 3.7]
~~~

**(a)** Toward the lips: from 1.8 to 0.29 degrees. The sharper measurement pulls harder.

**(b)** Yes: 2.23, against 2.4 with two. The hand is the least reliable of the three, and it still helps a little.

**(c)** With the blurred lips. The plain mean gives the poor measurement half of the weight, and its error is 6.3, against 4.0 for the
voice alone. The combined estimate has 3.7. That number comes from 20,000 simulated events, so it is near the 3.79 of the
formula and not equal to it.

**(d)** Too strong. In (c), the plain mean of two senses did worse than one sense alone. A version that fits: "Two measurements of one
event are better than one if each is weighted by its reliability."
</details>
<!-- #endregion -->

## Step 2: One source, or two?

Combining helps if the voice and the lips have one source. If they have two, the lips say nothing about the place of the voice. What
the listener has to go on is the **gap**, the distance between the two measured places.

- **One source:** the gap comes only from the errors of the two measurements. Its bell curve is centered on 0, with an SD of
  $\sqrt{4^2 + 3^2} = 5$ for the sharp lips.
- **Two sources:** here they can be at any gap up to 50 degrees on either side, all equally likely. That is a height of 0.01 for each
  degree.

`common` divides the first height by the second, multiplies by the odds before (Lesson 4), and turns the odds after into a probability.
`voice` then averages two answers: the combined estimate, weighted by the probability of one source, and the measured place of the voice,
weighted by the rest ([section 1 of the concept page](l08_concept_multisensory_integration_pain.qmd#c1-common)). The lips are at 0, and
before the signals come one source and two are equally probable. `pull` is how far the lips move the voice.

In `voice`, the voice's weight, `(1/heard**2) / (1/heard**2 + 1/seen**2)`, is written in a shorter form that gives the same number,
`seen**2 / (heard**2 + seen**2)`: the less exact the lips, the more weight the voice has.

```python
def common(gap, heard=4, seen=3, before=0.5):
    """How probable one source is; two sources: height 0.01 at every gap."""
    one = norm.pdf(gap, 0, np.sqrt(heard**2 + seen**2))
    odds = one / 0.01 * before / (1 - before)
    return odds / (1 + odds)

def voice(gap, heard=4, seen=3, before=0.5):
    """Where the voice is heard: measured at `gap`, with the lips at 0."""
    p = common(gap, heard, seen, before)
    combined = gap * seen**2 / (heard**2 + seen**2)
    return p * combined + (1 - p) * gap

pull = lambda gap: gap - voice(gap)
for gap in [0, 5, 10, 15, 20]:
    print(f"gap {gap:2}: one source {common(gap):.2f}, heard at {voice(gap):.1f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
gap  0: one source 0.89, heard at 0.0
gap  5: one source 0.83, heard at 2.3
gap 10: one source 0.52, heard at 6.7
gap 15: one source 0.08, heard at 14.2
gap 20: one source 0.00, heard at 20.0
~~~
</details>

At a gap of 5 the voice is heard at 2.3 degrees, more than halfway to the lips. At 15 it is heard at 14.2, almost where it was measured:
one source has become improbable, so the lips hardly count. Even at a gap of 0 one source is not certain, because two
sources can also be measured at the same place.
<!-- #endregion -->

**(a)** Among the whole gaps from 0 to 30, where is the pull largest, and how large is it? Before you run, look at the output above and
guess.

**(b)** At a gap of 15, how probable is one source with blurred lips, `seen=12`? And with sharp ones? Why is it more probable with
the blurred ones?

**(c)** At a gap of 10, how probable is one source if it was already probable before, `before=0.9`? And with `before=0.1`? What
in a cinema makes the first one fitting?

```python
# Complete the blanks, then uncomment the lines.
# largest = max(range(31), key=____)
# print(f"largest pull: gap {largest}, {pull(largest):.1f} degrees;",
#       f"at gap 9, {pull(9):.1f}")
#
# print(f"gap 15: blurred {common(15, seen=____):.2f}, sharp {common(15):.2f}")
#
# for before in [0.9, 0.1]:
#     print(f"gap 10, before {before}: {common(10, before=____):.2f}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
largest = max(range(31), key=pull)
print(f"largest pull: gap {largest}, {pull(largest):.1f} degrees;",
      f"at gap 9, {pull(9):.1f}")

print(f"gap 15: blurred {common(15, seen=12):.2f}, sharp {common(15):.2f}")

for before in [0.9, 0.1]:
    print(f"gap 10, before {before}: {common(10, before=before):.2f}")
~~~

~~~text
largest pull: gap 8, 3.5 degrees; at gap 9, 3.5
gap 15: blurred 0.61, sharp 0.08
gap 10, before 0.9: 0.91
gap 10, before 0.1: 0.11
~~~

**(a)** At a gap of 8: 3.5 degrees, and almost the same at 9. At a small gap there is little distance to move the voice; at a wide one,
one source is improbable. The largest pull lies between.

**(b)** 61% with the blurred lips, against 8% with the sharp ones. With a poor measurement of the lips, a gap of 15 is no
surprise for one source.

**(c)** 91% and 11%. The gap is the same; what was probable before is not. In a cinema the voices almost always belong to the lips on the
screen, and voice and lips move together.
</details>
<!-- #endregion -->

## Step 3: Steady, habit, or guess?

For a person with synesthesia, a letter may evoke a color
([section 2 of the concept page](l08_concept_multisensory_integration_pain.qmd#c2-synesthesia)). One way to study this is to ask for the
color of each letter, and to ask again on another day, without notice. Three invented people did so for five letters.

A color is three lights, red, green and blue, each from 0 to 1. The difference between two colors is the sum of the three lights'
differences, without sign. The code computes two numbers for each person:

- `apart`, printed as **own**: the color of each letter on day 1 against the color of the same letter on day 2, averaged.
- `mixed`: the color of each letter on day 1 against those of the **other** letters on day 2, averaged.

`np.roll` moves the rows of day 2 down by `k`, and the last ones come back at the top, so each letter meets another one. `np.tile`
repeats one color for the five letters. `np.clip` keeps every light from 0 to 1.

```python
def apart(first, second):
    """Mean difference between the two days, each letter with itself."""
    return float(np.abs(first - second).sum(axis=1).mean())

def mixed(first, second):
    """The same, each letter with every other letter."""
    turns = range(1, len(first))
    return float(np.mean([apart(first, np.roll(second, k, axis=0)) for k in turns]))

rng = np.random.default_rng(8)
own = rng.random((5, 3))                       # five letters: red, green, blue
red = np.tile([0.9, 0.1, 0.1], (5, 1))
people = {"Ana": (own, np.clip(own + rng.normal(0, 0.05, (5, 3)), 0, 1)),
          "Beto": (red, np.clip(red + rng.normal(0, 0.02, (5, 3)), 0, 1)),
          "Caro": (rng.random((5, 3)), rng.random((5, 3)))}
for name, days in people.items():
    print(f"{name:5} own {apart(*days):.2f}   mixed {mixed(*days):.2f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
Ana   own 0.10   mixed 1.04
Beto  own 0.07   mixed 0.07
Caro  own 0.82   mixed 0.70
~~~
</details>

Read each row as a comparison: is a letter's color nearer to itself on the other day than to the colors of the other letters?
<!-- #endregion -->

**(a)** From the printed rows: who has steady pairings of letter and color, who has a habit, and who guesses? Which number decides each?

**(b)** A test uses only `apart`, and passes everyone under 0.5. Who passes, and who should not?

**(c)** Suppose that Ana's choices on the second day had been less steady: `later`, in the cell below. Compute both numbers. Would you
still call her pairings steady?

**(d)** Judge, with the verdicts of Step 1: "Beto's colors change less than Ana's, so his synesthesia is stronger."

```python
# Complete the blanks, then uncomment the lines.
# later = np.clip(own + np.random.default_rng(1).normal(0, 0.3, (5, 3)), 0, 1)
# print(f"Ana, less steady: own {apart(own, ____):.2f}  ",
#       f"mixed {mixed(own, ____):.2f}")
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
later = np.clip(own + np.random.default_rng(1).normal(0, 0.3, (5, 3)), 0, 1)
print(f"Ana, less steady: own {apart(own, later):.2f}  ",
      f"mixed {mixed(own, later):.2f}")
~~~

~~~text
Ana, less steady: own 0.39   mixed 0.99
~~~

**(a)** Ana has steady pairings: 0.10 with the same letter, against 1.04 with the other letters. Beto has a habit: his own number is small,
0.07, but it is also 0.07 when the letters are mixed. He chose about the same red for every letter, and the mixed number shows it. Caro
guesses: her own number is large, 0.82, and her letters are no nearer to themselves than to the other letters, 0.70.

**(b)** Ana and Beto pass. Beto should not: his answers are steady, but they do not depend on the letter.

**(c)** Own 0.39 and mixed 0.99. Her letters are still nearer to themselves than to the others, but by less than before. One test of
five letters leaves it open.

**(d)** Not supported. Beto's letters do not differ in color, so nothing here shows a pairing, strong or weak.
</details>
<!-- #endregion -->

## Step 4: The nociceptor and the relay

Now two steps of the path from the skin toward pain. The model is small, and its numbers are invented, except for the 15 mV from rest to
threshold, which come from Lesson 2.

1. **The nociceptor.** A stimulus gives a **push**, in mV. An **amplifier** doubles it. Each mV over 15 gives 4 spikes a second.
2. **The relay,** in the spinal cord. It receives the nociceptor's spikes, $N$. Two things take spikes away: **touch**, half of its
   spikes $T$, and a **brake**, $B$, that comes down from the brain. So $\text{relay} = N - \frac{T}{2} - B$, or 0 if that is negative
   ([section 3 of the concept page](l08_concept_multisensory_integration_pain.qmd#c3-relay)).

All the outputs are in spikes a second. They are what the relay sends on, not what a person feels.

```python
def nociceptor(push, gain=2):
    """Spikes a second: 4 for each mV over the 15 from rest to threshold."""
    return max(0, gain * push - 15) * 4

def relay(spikes, touch=0, brake=0):
    """What the spinal relay sends on, in spikes a second."""
    return max(0, spikes - touch / 2 - brake)

for push in [5, 10, 20]:
    print(f"push {push:2}: nociceptor {nociceptor(push)}, "
          f"relay with touch 20: {relay(nociceptor(push), touch=20):.0f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
push  5: nociceptor 0, relay with touch 20: 0
push 10: nociceptor 20, relay with touch 20: 10
push 20: nociceptor 100, relay with touch 20: 90
~~~
</details>

A push of 5 becomes 10 mV, which is under 15: no spikes. At 10 and at 20 the same touch takes away the same 10 spikes a second. That is
half of what the weaker of these two pushes sends, and a tenth of what the stronger one sends.
<!-- #endregion -->

**(a)** By hand first, then with the code: push 12, touch 10, brake 15. What does the nociceptor send, and what does the relay send on?

**(b)** How much touch silences the relay at a push of 10, with no brake?

**(c)** With a brake of 30 and no touch, what is the smallest whole push that gets through?

**(d)** In (a) to (c), what did touch and brake change in the nociceptor?

In the cell, `next(... if ...)` gives the first value that passes the test. Here the values are the whole numbers from 0 up.

```python
# Complete the blanks, then uncomment the lines.
# spikes = nociceptor(____)
# print(f"(a) nociceptor {spikes},",
#       f"relay {relay(spikes, touch=____, brake=____):.0f}")
#
# touch = next(t for t in range(100) if relay(nociceptor(10), touch=t) == ____)
# print("(b) touch that silences the relay:", touch)
#
# push = next(p for p in range(100) if relay(nociceptor(p), brake=____) > 0)
# print("(c) smallest push:", push)
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
spikes = nociceptor(12)
print(f"(a) nociceptor {spikes}, relay {relay(spikes, touch=10, brake=15):.0f}")

touch = next(t for t in range(100) if relay(nociceptor(10), touch=t) == 0)
print("(b) touch that silences the relay:", touch)

push = next(p for p in range(100) if relay(nociceptor(p), brake=30) > 0)
print("(c) smallest push:", push)
~~~

~~~text
(a) nociceptor 36, relay 16
(b) touch that silences the relay: 40
(c) smallest push: 12
~~~

**(a)** The nociceptor sends $(2 \cdot 12 - 15) \cdot 4 = 36$, and the relay sends on $36 - \frac{10}{2} - 15 = 16$.

**(b)** 40. The nociceptor sends 20, and half of the touch has to reach that.

**(c)** 12: the nociceptor sends 36, more than the 30 of the brake. At 11 it sends 28, and nothing gets through.

**(d)** Nothing. They act on the relay. The nociceptor sends the same spikes with them or without them.
</details>
<!-- #endregion -->

## Step 5: Break the model

Run Step 4 first: this step uses its `nociceptor` and `relay`.

People with congenital insensitivity to pain (CIP) have felt no pain from birth. In one form of it, a channel of the nociceptors does not
work, and one role proposed for that channel is the amplifier's
([section 4 of the concept page](l08_concept_multisensory_integration_pain.qmd#c4-silent)). In the model this damage is one number:
`gain=1` instead of 2. The push still arrives, but nothing doubles it.

```python
for gain, name in [(2, "whole model"), (1, "no amplifier")]:
    sent = [relay(nociceptor(push, gain)) for push in [10, 20, 40]]
    print(f"{name:13} pushes 10, 20, 40: {sent}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
whole model   pushes 10, 20, 40: [20.0, 100.0, 260.0]
no amplifier  pushes 10, 20, 40: [0, 20.0, 100.0]
~~~
</details>

Without the amplifier the push of 10 no longer gets through. The other two do, with fewer spikes: a push of 40 now gives what
a push of 20 gave before.
<!-- #endregion -->

**(a) Before you run,** predict the smallest whole push that gets through in three cases: the whole model; without the amplifier; without
the amplifier and with a brake of 30. Then compute them.

**(b)** Now the nociceptor is lost: `gain=0`. Which pushes get through?

**(c)** The model's touch fibers are not damaged. What does each damage change in touch?

**(d)** Judge, with the verdicts of Step 1: "A lost amplifier explains why these people feel no pain at all."

```python
# Complete the blanks, then uncomment the lines.
# for gain, brake in [(2, 0), (____, 0), (1, ____)]:
#     push = next(p for p in range(100)
#                 if relay(nociceptor(p, gain), brake=brake) > 0)
#     print(f"gain {gain}, brake {brake:2}: smallest push {push}")
#
# through = [p for p in range(100) if relay(nociceptor(p, gain=____)) > 0]
# print("gain 0, pushes from 0 to 99 that get through:", through)
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
for gain, brake in [(2, 0), (1, 0), (1, 30)]:
    push = next(p for p in range(100)
                if relay(nociceptor(p, gain), brake=brake) > 0)
    print(f"gain {gain}, brake {brake:2}: smallest push {push}")

through = [p for p in range(100) if relay(nociceptor(p, gain=0)) > 0]
print("gain 0, pushes from 0 to 99 that get through:", through)
~~~

~~~text
gain 2, brake  0: smallest push 8
gain 1, brake  0: smallest push 16
gain 1, brake 30: smallest push 23
gain 0, pushes from 0 to 99 that get through: []
~~~

**(a)** 8, 16 and 23. Doubled, a push of 8 is 16 mV, just over 15; without the amplifier it takes a push of 16 to get there. With the
brake the nociceptor has to send more than 30 spikes a second, and a push of 23 gives $(23 - 15) \cdot 4 = 32$.

**(b)** None, however strong: 0 times any push is 0, which is under 15.

**(c)** Nothing. That fits people who perceive touch and not pain.

**(d)** Too strong. A version that fits the model: "A lost amplifier raises the push that is needed." The model still lets strong pushes
through, and the people reported no pain. So a lost amplifier, as it is in this model, does not explain the whole of it.
</details>
<!-- #endregion -->

## Your Turn

Two exercises with no blanks to fill. Write your own code, then open the solution.

### Exercise 1: Combine always, never, or when it is probable?

Run Step 2 first: the next cell uses its `common`. It simulates 20,000 events. The voice is at 0, measured with an SD of 4, and the lips
are measured with an SD of 3. In a share `same` of the events the lips are at the same place, one source; in the others they are at any
place up to 50 degrees on either side. `rules` gives the typical error of three rules for the place of the voice, in this order:

- **never** combine: keep the voice where it was measured;
- **always** combine, with the weights for sharp lips, 0.36 for the voice and 0.64 for the lips;
- combine **by probability**, as `voice` does in Step 2, with `same` as the probability before.

```python
def rules(same, n=20000, seed=1):
    """Typical error of the voice's place: never, always, by probability."""
    rng = np.random.default_rng(seed)
    one = rng.random(n) < same                              # one source?
    lips = np.where(one, 0, rng.uniform(-50, 50, n))        # the voice is at 0
    heard, seen = rng.normal(0, 4, n), lips + rng.normal(0, 3, n)
    always = 0.36 * heard + 0.64 * seen
    p = common(heard - seen, before=same)
    by_chance = p * always + (1 - p) * heard
    rows = heard, always, by_chance
    return [round(float(np.sqrt((r**2).mean())), 1) for r in rows]

print("one source in 7 of 10:", rules(0.7))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
one source in 7 of 10: [4.0, 10.2, 3.2]
~~~
</details>

With one source in 7 of 10 events, always combining has an error of 10.2 degrees, against 4.0 for never combining: in the other events the
voice is pulled toward lips that are not its own.
<!-- #endregion -->

**(a)** Compute `rules(0.9)`, `rules(0.5)` and `rules(0.1)`, and make a table of the three rules.

**(b)** Which rule is never the worst in your table, and never beaten by more than the rounding?

**(c)** `rules(1)` gives `nan`, "not a number", for the third rule, with a warning. Why? Use `rules(0.999)` instead. What does it show about
"always"?

**(d)** Judge, with the verdicts of Step 1: "The brain should always use both senses."

**Hint:** for (c), look for the division in `common` that uses `before`.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("share: never, always, by probability")
for same in [0.9, 0.5, 0.1, 0.999]:
    print(f"{same:5}: {rules(same)}")
~~~

~~~text
share: never, always, by probability
  0.9: [4.0, 6.3, 2.8]
  0.5: [4.0, 13.1, 3.6]
  0.1: [4.0, 17.6, 4.0]
0.999: [4.0, 2.5, 2.4]
~~~

**(a)** The first three rows. The error of "never" does not depend on the lips, so it stays at 4.0. In these rows that of "always" grows as
one source becomes rarer.

**(b)** Combining by probability. It has the smallest error at 0.9 and at 0.5, and at 0.1 it equals "never" to one decimal.

**(c)** With `before` equal to 1, `1 - before` is 0, and the odds before divide by zero. At 0.999 "always" has an error of 2.5, almost as
small as the 2.4 of the third rule. In this table "always" comes that close only here, where there is almost always one source.

**(d)** Too strong. A version that fits: "Using both helps when they probably have one source." And these are the errors of a model, not of
people.
</details>
<!-- #endregion -->

### Exercise 2: Find the damage

Run Steps 4 and 5 first. Four invented people have the model's two steps, each with a gain of 2, 1 or 0 and a brake of 0 or 40.
The table has what their relay sends on, in spikes a second, with no touch: at pushes 10 and 20, and at the same pushes with the brake
blocked, that is, with a brake of 0.

| Person | Push 10 | Push 20 | Push 10, brake blocked | Push 20, brake blocked |
|:--|--:|--:|--:|--:|
| P | 0 | 0 | 0 | 20 |
| Q | 0 | 60 | 20 | 100 |
| R | 0 | 0 | 0 | 0 |
| S | 0 | 20 | 0 | 20 |

**(a)** With `itertools.product([2, 1, 0], [0, 40])`, go over every gain and brake, and find the settings that give each person's four
numbers.

**(b)** P and R are alike before the brake is blocked. Which single push, whole and as small as possible, would tell them apart without
blocking anything?

**(c)** R has two settings that fit. Why can no push tell them apart?

**(d)** Judge, with the verdicts of Step 1: "P and R feel nothing at these pushes, so they have the same condition."

**Hint:** write a function that takes a gain and a brake and returns the four numbers in the order of the table. Then compare lists.

```python
records = {"P": [0, 0, 0, 20], "Q": [0, 60, 20, 100],
           "R": [0, 0, 0, 0], "S": [0, 20, 0, 20]}
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
def four(gain, brake):
    """Pushes 10 and 20 with the brake, then the same with the brake blocked."""
    return [relay(nociceptor(push, gain), brake=b)
            for b in [brake, 0] for push in [10, 20]]

for person, numbers in records.items():
    fits = [pair for pair in itertools.product([2, 1, 0], [0, 40])
            if four(*pair) == numbers]
    print(f"{person}: (gain, brake) {fits}")

push = next(p for p in range(100) if relay(nociceptor(p, 1), brake=40) > 0)
print("smallest push that gets through in P:", push)
~~~

~~~text
P: (gain, brake) [(1, 40)]
Q: (gain, brake) [(2, 40)]
R: (gain, brake) [(0, 0), (0, 40)]
S: (gain, brake) [(1, 0)]
smallest push that gets through in P: 26
~~~

**(a)** P has lost the amplifier and has a brake of 40. Q has the brake, with a whole nociceptor. R's nociceptor is lost, and either brake
fits. S has lost the amplifier and has no brake.

**(b)** 26. P's nociceptor then sends $(26 - 15) \cdot 4 = 44$, and 4 get past the brake; R's relay sends on 0 at every push.

**(c)** With no spikes from the nociceptor, the relay sends on 0 with any brake. There is nothing to take away.

**(d)** Not supported. P has a silent relay, although at a push of 20 the nociceptor sends spikes; R has a silent nociceptor. One result, two
mechanisms. And the relay's output is not what a person feels.
</details>
<!-- #endregion -->

## Summary

- Two independent measurements of one event, each weighted by its reliability, give an estimate with a smaller SD than either. A plain
  mean can do worse than the better sense alone.
- Combining helps when the signals probably have one source. The gap between them, and what was probable before, say how probable
  that is.
- Steady answers are not yet a pairing: the colors must also depend on the letter. The comparison with the other letters shows it.
- In the model, touch and brake act on the relay and leave the nociceptor as it was.
- A lost amplifier raises the push that is needed; a lost nociceptor lets nothing through. One silent result can come from two
  mechanisms.
- What the relay sends on is not pain, and a lost amplifier in this model does not explain a life without any pain.
- To practice by hand, go to the [exercise page](l08_exercises_multisensory_integration_pain.qmd). Lesson 9 begins the next unit, on
  memory, language and neurodevelopment.
