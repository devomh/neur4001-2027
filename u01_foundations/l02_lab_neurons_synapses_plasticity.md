---
title: "Lab: Neurons, Synapses, and Plasticity: What Makes a Neuron Fire"
unit: "I"
lesson: 2
type: lab
tags: [neurons, membrane potential, action potential, integrate-and-fire, synapses, plasticity, numpy, matplotlib]
difficulty: introductory
duration: "60 mins"
---

# Lab: Neurons, Synapses, and Plasticity: What Makes a Neuron Fire

**Goal:** build a neuron that adds up what pushes its voltage and fires at a threshold, feed it currents and inputs, and
then hold it against a human neuron that was recorded. This lab goes with the concept page
[Neurons, Synapses, and Plasticity: What Makes a Neuron Fire](l02_concept_neurons_synapses_plasticity.qmd).

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: each one uses what the cells above it made. Setup and Steps 1 to 4 go with the class; Step 5 and the two exercises of *Your Turn* are for later. Where a question says "before you run", write your answer down first.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u01_foundations/l02_lab_neurons_synapses_plasticity.ipynb)

## Setup

The lab builds one **model neuron**, the leaky integrate-and-fire neuron of the concept page, and changes one thing at a
time: the current, the resistance, the time constant, the inputs, the size of a synapse. At the end it compares the
model with a recorded neuron.

- **Units:** voltages in mV, times in ms, currents in pA, resistances in gigaohms, concentrations in millimoles per
  liter (mM). A resistance in gigaohms times a current in pA gives mV.
- **The model neuron:** rest at $-70$ mV, threshold at $-55$ mV, resistance 0.1 gigaohm, time constant $\tau = 20$ ms,
  refractory period 2 ms. An item that uses other values says so.
- **There is nothing to install or download.** The lab uses NumPy and Matplotlib, which Colab has, and the recorded
  numbers are printed in Step 5.

```python
import matplotlib.pyplot as plt
import numpy as np

RT_F = 26.7              # mV, at body temperature
REST, THRESHOLD = -70, -55           # mV, the model neuron's
K_OUT, K_IN = 4, 140                 # mM, round numbers
NA_OUT, NA_IN = 140, 15

print(f"from rest to threshold: {THRESHOLD - REST} mV")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
from rest to threshold: 15 mV
~~~
</details>

Those 15 mV are the distance that everything in this lab has to cover: a current or an input makes the model neuron fire
only if it takes the voltage at least that far over rest.
<!-- #endregion -->

## Step 1: Where the voltage is heading

An ion's **equilibrium potential** is the voltage at which its two pushes, from the concentrations and from the voltage,
cancel. With several kinds of channel open, the voltage heads for the average of their equilibrium potentials, each
weighted by its conductance, how easily its ions pass
([section 1 of the concept page](l02_concept_neurons_synapses_plasticity.qmd#c1-target)). The next cell writes both as
functions and tries them on three mixes of open channels: a neuron at rest, in the rise of a spike, and in its fall.

**(a) Before you run:** which of the two, potassium or sodium, has its equilibrium potential closer to rest? Why does
rest lie there?

```python
def equilibrium(outside, inside, charge=1):
    """The voltage (mV) at which an ion's two pushes cancel."""
    return RT_F / charge * np.log(outside / inside)

def target(*channels):
    """The voltage (mV) the membrane heads for; channels: (g, E) pairs."""
    return sum(g * E for g, E in channels) / sum(g for g, E in channels)

E_K = equilibrium(K_OUT, K_IN)
E_NA = equilibrium(NA_OUT, NA_IN)
print(f"E_K = {E_K:.1f} mV, E_Na = {E_NA:.1f} mV")
for phase, g_k, g_na in [("rest", 5, 1), ("rise", 1, 5), ("fall", 20, 1)]:
    heading = target((g_k, E_K), (g_na, E_NA))
    print(f"{phase}: potassium {g_k}, sodium {g_na}, heads for {heading:.1f} mV")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
E_K = -94.9 mV, E_Na = 59.6 mV
rest: potassium 5, sodium 1, heads for -69.2 mV
rise: potassium 1, sodium 5, heads for 33.9 mV
fall: potassium 20, sodium 1, heads for -87.6 mV
~~~
</details>

The two equilibrium potentials are the same in the three lines: the concentrations did not change. Only the mix of open
channels did, and the target went from $-69.2$ to $33.9$ and then to $-87.6$ mV. A spike rises and falls because
channels open and close, and the voltage follows its target.
<!-- #endregion -->

**(b)** In the next cell, compute chloride's equilibrium potential, with 110 mM outside and 7 mM inside. Its charge is
$-1$.

**(c)** Take the mix of the rise and open chloride channels as well, with conductance 30. What is the target now? Does
chloride have to take the voltage under rest to stop a spike?

```python
# (b) and (c) Complete the blanks, then uncomment the lines.
# E_CL = equilibrium(____, ____, charge=____)
# print(f"E_Cl = {E_CL:.1f} mV")
# print(f"rise with chloride: {target((1, E_K), (5, E_NA), (____, E_CL)):.1f} mV")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

**(a)** Potassium. At rest its channels are the most open, 5 to 1, so the average lies nearer to its equilibrium
potential than to sodium's.

**(b)** and **(c)**

~~~python
E_CL = equilibrium(110, 7, charge=-1)
print(f"E_Cl = {E_CL:.1f} mV")
print(f"rise with chloride: {target((1, E_K), (5, E_NA), (30, E_CL)):.1f} mV")
~~~

~~~text
E_Cl = -73.5 mV
rise with chloride: -55.6 mV
~~~

No. The target is $-55.6$ mV instead of the $33.9$ mV of the rise. That is still above rest, but it is under the
threshold of $-55$ mV: chloride's weight in the average is enough to hold the voltage there.
</details>
<!-- #endregion -->

## Step 2: One voltage, step by step

The model neuron does what you do by hand in
[section 2 of the concept page](l02_concept_neurons_synapses_plasticity.qmd#c2-lif). In each small step of time, the
voltage covers a fraction `dt / tau` of the distance left to where it heads, `rest + R * current`. At or above the
threshold the model notes a spike, goes back to rest and stays there for the refractory period.

`simulate` does this with steps of 0.1 ms, and every later step of the lab uses it. Its last argument, `kicks`, is for
Step 4: inputs that move the voltage at one moment. An input that arrives in the refractory period is lost.

The cell first repeats the four steps of 5 ms done by hand, with the threshold moved to 0 mV so that no spike interrupts
them. Then it draws the voltage under 140 and under 240 pA.

**(a) Before you run:** 240 pA fire the model neuron. Do they still fire it with half the resistance, `R=0.05`?

```python
def simulate(current, R=0.1, tau=20, rest=REST, threshold=THRESHOLD,
             refractory=2, duration=1000, dt=0.1, kicks=()):
    """A leaky integrate-and-fire neuron: its voltages and its spike times.

    current in pA, R in gigaohms, voltages in mV, times in ms;
    kicks: inputs, as (time, size in mV) pairs.
    """
    steps = round(duration / dt)
    jump = np.zeros(steps + 1)
    for when, size in kicks:
        jump[round(when / dt)] += size
    v = np.full(steps + 1, float(rest))
    spikes, ready = [], 0
    for n in range(1, steps + 1):
        if n <= ready:                   # refractory: it stays at rest
            continue
        push = rest - v[n - 1] + R * current
        v[n] = v[n - 1] + dt / tau * push + jump[n]
        if v[n] >= threshold:
            spikes.append(n * dt)
            v[n] = rest
            ready = n + round(refractory / dt)
    return v, np.array(spikes)

by_hand, _ = simulate(240, threshold=0, duration=20, dt=5)
print("by hand, every 5 ms:", by_hand.round(1))
fig, ax = plt.subplots(figsize=(8, 3))
for current, color in [(140, "tab:gray"), (240, "tab:blue")]:
    v, spikes = simulate(current, duration=100)
    ax.plot(np.arange(len(v)) * 0.1, v, color=color, label=f"{current} pA")
    ax.vlines(spikes, THRESHOLD, THRESHOLD + 4, color=color)
    print(f"{current} pA: {len(spikes)} spikes in 100 ms")
print(f"first spike at 240 pA: {spikes[0]:.1f} ms")
ax.axhline(THRESHOLD, color="tab:red", ls="--", label="threshold")
ax.set_xlabel("time (ms)")
ax.set_ylabel("voltage (mV)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
plt.show()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
by hand, every 5 ms: [-70.  -64.  -59.5 -56.1 -53.6]
140 pA: 0 spikes in 100 ms
240 pA: 4 spikes in 100 ms
first spike at 240 pA: 19.6 ms
~~~
</details>

By hand, the voltage is under $-55$ mV at 15 ms and over it at 20 ms. With steps of 0.1 ms, the spike comes at 19.6 ms.

In the figure, both voltages start at rest and climb quickly at first, then more slowly. Under 140 pA (gray) the voltage
levels off 1 mV under the threshold, and time does not help it. Under 240 pA (blue) it reaches the threshold, goes back
to rest and starts again. The short vertical lines mark the spikes: the model says when a spike happens, not what it
looks like.
<!-- #endregion -->

In the next cell:

- check your answer to **(a)**;
- **(b)** give 240 pA for 1000 ms with `tau=10`, and count the spikes against those with `tau=20`;
- **(c)** give 149 and then 151 pA for 1000 ms. How many spikes does each give? What does the difference of 2 pA say?

```python
# Complete the blanks, then uncomment the lines.
# A run lasts 1000 ms unless you say otherwise.
# print("(a) R = 0.05:", len(simulate(240, R=____)[1]), "spikes")
# for tau in [10, 20]:
#     print(f"(b) tau = {tau}:", len(simulate(240, tau=____)[1]), "spikes")
# for current in [____, ____]:
#     print(f"(c) {current} pA:", len(simulate(current)[1]), "spikes")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
print("(a) R = 0.05:", len(simulate(240, R=0.05)[1]), "spikes")
for tau in [10, 20]:
    print(f"(b) tau = {tau}:", len(simulate(240, tau=tau)[1]), "spikes")
for current in [149, 151]:
    print(f"(c) {current} pA:", len(simulate(current)[1]), "spikes")
~~~

~~~text
(a) R = 0.05: 0 spikes
(b) tau = 10: 84 spikes
(b) tau = 20: 46 spikes
(c) 149 pA: 0 spikes
(c) 151 pA: 9 spikes
~~~

**(a)** No. The current now takes the voltage toward 12 mV over rest, and the threshold is 15 mV over it.

**(b)** 84 against 46. Both neurons head for the same target; the one with the shorter $\tau$ gets there faster.

**(c)** None and 9. Firing starts between them, at 150 pA, where the target is the threshold itself: $0.1 \times 150 = 15$
mV over rest. And it starts slowly, because just past 150 pA the voltage creeps up to the threshold.
</details>
<!-- #endregion -->

## Step 3: From current to rate

Under a steady current the model fires at equal intervals, so its rate has a formula: one second divided by the
refractory period plus the time to threshold
([section 2 of the concept page](l02_concept_neurons_synapses_plasticity.qmd#c2-rate)). The next cell writes it, draws the
rate for each current from 0 to 500 pA, and then puts the formula beside a count of the spikes of `simulate`.

**(a) Before you run:** from 240 to 480 pA the current doubles. Does the rate double, less than double, or more than
double?

```python
def rate(current, R=0.1, tau=20, rest=REST, threshold=THRESHOLD, refractory=2):
    """Spikes per second under a steady current, by the formula."""
    push, need = R * current, threshold - rest
    if push <= need:
        return 0.0
    return 1000 / (refractory + tau * np.log(push / (push - need)))

currents = np.arange(0, 501)
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(currents, [rate(i) for i in currents], color="tab:blue")
ax.set_xlabel("current (pA)")
ax.set_ylabel("spikes per second")
plt.show()
for i in [120, 160, 240, 480]:
    count = len(simulate(i)[1])
    print(f"{i} pA: formula {rate(i):5.1f} per second, simulated {count}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
120 pA: formula   0.0 per second, simulated 0
160 pA: formula  17.4 per second, simulated 17
240 pA: formula  46.3 per second, simulated 46
480 pA: formula 105.3 per second, simulated 105
~~~
</details>

In the figure the rate is zero up to 150 pA and then rises steeply: more current below that point changes the voltage but
gives no spikes. In the four lines, the count of one simulated second is the formula's rate without its decimals: a
second holds whole spikes only.
<!-- #endregion -->

**(b)** In the next cell, at 240 pA, change one thing at a time: first the threshold, to $-50$ mV; then, with the threshold
back at $-55$, the resistance, to 0.2 gigaohm. For each, work out by hand the current above which the neuron fires, and
print the rate.

**(c)** Print the rate at 480 pA with `refractory=10`. What changes? Does the current above which the neuron fires
change?

```python
# Complete the blanks, then uncomment the lines.
# print(f"(b) threshold -50: {rate(240, threshold=____):.0f} per second")
# print(f"(b) R = 0.2:       {rate(240, R=____):.0f} per second")
# for ms in [2, ____]:
#     print(f"(c) refractory {ms} ms: {rate(480, refractory=ms):.0f} per second")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

**(a)** More than double: 46 and 105 spikes per second. The rate does not grow from 0 pA but from 150, and 480 pA is much
more than twice as far past that point.

**(b)** and **(c)**

~~~python
print(f"(b) threshold -50: {rate(240, threshold=-50):.0f} per second")
print(f"(b) R = 0.2:       {rate(240, R=0.2):.0f} per second")
for ms in [2, 10]:
    print(f"(c) refractory {ms} ms: {rate(480, refractory=ms):.0f} per second")
~~~

~~~text
(b) threshold -50: 26 per second
(b) R = 0.2:       105 per second
(c) refractory 2 ms: 105 per second
(c) refractory 10 ms: 57 per second
~~~

**(b)** With the threshold at $-50$ mV the voltage has to climb 20 mV, so the neuron fires above $20 / 0.1 = 200$ pA, and
at 240 pA its rate falls to 26 spikes per second. With 0.2 gigaohm it fires above $15 / 0.2 = 75$ pA, and its rate is 105.
That is the rate of the first neuron at 480 pA: twice the resistance or twice the current, the push is the same.

**(c)** The rate falls from 105 to 57 spikes per second. The current above which the neuron fires stays at 150 pA: the
refractory period acts only after a spike, and has no part in reaching the first one.
</details>
<!-- #endregion -->

## Step 4: Inputs that add, a synapse that changes

Now the current is off, and the pushes come from other neurons. Each **input** moves the voltage at once by its size in
mV, up if the synapse excites and down if it inhibits, and what it left then leaks away
([section 3 of the concept page](l02_concept_neurons_synapses_plasticity.qmd#c3-sum)). This is a simplification: it leaves
out the inhibitory synapse that raises the voltage a little from rest. An input is written as a pair, (time, size).

The next cell has three functions. `peak` says how far over rest a train of inputs takes the neuron when nothing makes it
fire (its threshold is moved out of reach), and `fires` says whether the train fires the model neuron. `learn` is the
timing rule of [section 4 of the concept page](l02_concept_neurons_synapses_plasticity.qmd#c4-rule): an input from 0 to
20 ms before the neuron's spike makes its synapse 1 mV stronger, one that comes up to 20 ms after the spike makes it 1 mV
weaker, and a wider gap changes nothing. A size stays between 0 and 12 mV.

**(a) Before you run:** do ten inputs of 9 mV, 20 ms apart, fire the neuron?

```python
def peak(kicks):
    """How far over rest the inputs take a quiet neuron, if it never fires."""
    v, _ = simulate(0, kicks=kicks, threshold=1000, duration=400)
    return v.max() - REST

def fires(kicks):
    """Do these inputs make a quiet neuron spike?"""
    return len(simulate(0, kicks=kicks, duration=400)[1]) > 0

def learn(size, gap):
    """The timing rule; gap: the spike's time minus the input's, in ms."""
    if 0 <= gap <= 20:
        size += 1
    elif -20 <= gap < 0:
        size -= 1
    return min(max(size, 0), 12)

trains = {"5 ms apart": [(10, 8), (15, 8), (20, 8)],
          "20 ms apart": [(10, 8), (30, 8), (50, 8)],
          "5 ms apart, one inhibited": [(10, 8), (15, 8), (15, -6), (20, 8)]}
for name, kicks in trains.items():
    print(f"{name}: peak {peak(kicks):.1f} mV, fires: {fires(kicks)}")
print("8 mV, 10 ms before a spike:", learn(8, 10), "mV")
print("8 mV, 10 ms after a spike:", learn(8, -10), "mV")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
5 ms apart: peak 19.1 mV, fires: True
20 ms apart: peak 12.0 mV, fires: False
5 ms apart, one inhibited: peak 14.4 mV, fires: False
8 mV, 10 ms before a spike: 9 mV
8 mV, 10 ms after a spike: 7 mV
~~~
</details>

The first two trains have the same three inputs of 8 mV, and only the first fires the neuron: 5 ms apart, each input finds
much of the earlier ones still there; 20 ms apart, most of it has leaked away. In the third train one inhibitory input of
$-6$ mV, at the moment of the second, leaves the peak at 14.4 mV, just short of the 15 mV needed.

In the last two lines the synapse and the gap are the same, and the order decides: before the spike the synapse gains,
after it the synapse loses.
<!-- #endregion -->

In the next cell:

- check your answer to **(a)**;
- **(b)** with inputs of 8 mV, 10 ms apart, find how many are needed for a spike;
- **(c)** a synapse has a size of 7 mV, and in each round its input comes 12 ms before a spike. After how many rounds does
  a pair of its inputs, 5 ms apart, fire the neuron? And if the input comes 12 ms after the spike?

```python
# Complete the blanks, then uncomment the lines.
# ten = [(10 + 20 * k, ____) for k in range(10)]
# print(f"(a) peak {peak(ten):.1f} mV, fires: {fires(ten)}")
# for count in [1, 2, 3, 4]:
#     train = [(10 + ____ * k, 8) for k in range(count)]
#     print(f"(b) number of inputs {count}, fires: {fires(train)}")
# for gap in [____, ____]:
#     size = 7
#     for rounds in [1, 2, 3]:
#         size = learn(size, gap)
#         pair = [(10, size), (15, size)]
#         print(f"(c) gap {gap}, round {rounds}: {size} mV, fires: {fires(pair)}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
ten = [(10 + 20 * k, 9) for k in range(10)]
print(f"(a) peak {peak(ten):.1f} mV, fires: {fires(ten)}")
for count in [1, 2, 3, 4]:
    train = [(10 + 10 * k, 8) for k in range(count)]
    print(f"(b) number of inputs {count}, fires: {fires(train)}")
for gap in [12, -12]:
    size = 7
    for rounds in [1, 2, 3]:
        size = learn(size, gap)
        pair = [(10, size), (15, size)]
        print(f"(c) gap {gap}, round {rounds}: {size} mV, fires: {fires(pair)}")
~~~

~~~text
(a) peak 14.2 mV, fires: False
(b) number of inputs 1, fires: False
(b) number of inputs 2, fires: False
(b) number of inputs 3, fires: True
(b) number of inputs 4, fires: True
(c) gap 12, round 1: 8 mV, fires: False
(c) gap 12, round 2: 9 mV, fires: True
(c) gap 12, round 3: 10 mV, fires: True
(c) gap -12, round 1: 6 mV, fires: False
(c) gap -12, round 2: 5 mV, fires: False
(c) gap -12, round 3: 4 mV, fires: False
~~~

**(a)** No. The peak of the ten is 14.2 mV: by then, as much leaks away between two inputs as each one adds, so more of
them would not help.

**(b)** Three.

**(c)** After 2 rounds, at 9 mV. With the input after the spike, never: the synapse gets weaker each round, until nothing
is left of it.

If you also work by hand, with 78% left after 5 ms, the last decimal can differ by one from the code's: a pair of 7 mV
reaches 12.4 mV here and 12.5 by hand, and one height in
[Exercise 5 of the exercise page](l02_exercises_neurons_synapses_plasticity.qmd#exercise-5-intermediate) is 7.4 here and
7.5 by hand.
</details>
<!-- #endregion -->

## Step 5: The model against a human neuron

**Neuron A** is a neuron of the human neocortex, recorded while an electrode gave it steps of current of one second. The
data are from the Allen Institute for Brain Science,
["Patch-seq recordings from human cortex (June 2020)"](https://doi.org/10.48324/dandi.000023/0.210914.1900), session
642864546, in the DANDI archive (license CC BY 4.0). The lab prints the numbers it uses.

A model of neuron A needs its own values. They come from steps in which it did not fire:

| Current (pA) | Voltage before (mV) | Voltage at the end (mV) | Time to 63% of the change (ms) |
|---:|---:|---:|---:|
| $-30$ | $-75.2$ | $-79.0$ | 19.9 |
| $10$ | $-74.7$ | $-73.0$ | 26.8 |
| $50$ | $-74.3$ | $-66.2$ | 28.1 |

- **Resistance:** the slope between the first and the last row, $(-66.2 + 79.0) / 80 = 0.16$ gigaohm.
- **Time constant:** the mean of the three times, 25 ms. After one $\tau$, $e^{-1} \approx 37\%$ of a change is still to
  come and 63% is done, so the time to 63% of the change is one $\tau$.
- **Rest:** the voltage before the step of 50 pA, $-74.3$ mV.
- **Threshold:** $-55$ mV, and this one we put. At 90 pA neuron A held $-58.9$ mV without firing. At 130 pA it fired, and
  there the model heads for $-53.5$ mV. So we chose a value between the two.

The start of firing is therefore a **setting**: we put it where neuron A began. The counts and the intervals are a
**test**, because nothing in the model was chosen to match them. One more difference to keep in mind: the recorded spikes
take off at a higher voltage than $-55$ mV. The model's threshold stands for "enough current", not for the voltage at
which a real spike starts.

**(a) Before you run:** can the model's intervals grow while the current is steady?

```python
# neuron A: spikes in one second at each current (pA), and the intervals (ms)
RECORDED = {130: 1, 150: 4, 190: 8, 230: 12, 270: 14}
INTERVALS = np.array([21.2, 49.5, 65.9, 64.8, 69.7, 74.1, 76.3, 78.9, 82.4,
                      73.8, 78.4, 77.7, 78.7])          # at 270 pA
MODEL = dict(R=0.16, tau=25, rest=-74.3, threshold=-55)

for current, count in RECORDED.items():
    spikes = simulate(current, **MODEL)[1]
    print(f"{current} pA: recorded {count:2}, model {len(spikes)}")
model = np.diff(spikes)                                 # at 270 pA
print(f"model, first and last interval: {model[0]:.1f}, {model[-1]:.1f} ms")
fig, ax = plt.subplots(figsize=(6, 3))
number = np.arange(1, len(INTERVALS) + 1)
ax.plot(number, INTERVALS, "o-", color="black", label="recorded")
ax.plot(number, model[:len(number)], "o-", color="tab:orange", label="model")
ax.set_ylim(0, 90)
ax.set_xlabel("interval number, at 270 pA")
ax.set_ylabel("interval (ms)")
ax.legend()
plt.show()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
130 pA: recorded  1, model 14
150 pA: recorded  4, model 23
190 pA: recorded  8, model 36
230 pA: recorded 12, model 48
270 pA: recorded 14, model 59
model, first and last interval: 16.8, 16.8 ms
~~~
</details>

The model fails the test twice. At each of the five currents it fires at least four times as often as neuron A. And in
the figure, at 270 pA, its intervals (orange) lie on a flat line at 16.8 ms, while the recorded ones (black) grow from
21.2 to 78.7 ms, quickly at first and then little. Neuron A slows down under a steady current, and the model does not.
<!-- #endregion -->

**(b)** Could another time constant repair it? In the next cell, find by trial a `tau` with which the model gives 14 spikes
at 270 pA, as neuron A did. Print also its first and last interval, and its counts at the other currents.

**(c)** Judge this sentence: "With the right `tau` the LIF model explains neuron A." (LIF is short for leaky
integrate-and-fire.) The verdicts are those of Lesson 1. A sentence **fits the evidence** if it claims no more than the
evidence shows; it is **too strong** if a weaker version of the same claim fits it; it is **not supported** if the evidence
goes against it and no such version is left. If it is too strong, write the version that fits.

```python
# (b) Uncomment the lines. Change tau until the count at 270 pA is 14.
# trial = MODEL | {"tau": 50}
# for current, count in RECORDED.items():
#     spikes = simulate(current, **trial)[1]
#     print(f"{current} pA: recorded {count:2}, model {len(spikes)}")
# gaps = np.diff(spikes)                                # at 270 pA
# print(f"first and last interval: {gaps[0]:.1f}, {gaps[-1]:.1f} ms")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

**(a)** No. Each spike sends the model back to the same state, rest, and the same current then takes the same time to
bring it to threshold.

**(b)** Any whole number from 110 to 117 ms gives 14 spikes. Here are the two ends:

~~~python
for tau in [110, 117]:
    trial = MODEL | {"tau": tau}
    print(f"tau = {tau} ms")
    for current, count in RECORDED.items():
        spikes = simulate(current, **trial)[1]
        print(f"  {current} pA: recorded {count:2}, model {len(spikes):2}")
    gaps = np.diff(spikes)                              # at 270 pA
    print(f"  first and last interval: {gaps[0]:.1f}, {gaps[-1]:.1f} ms")
~~~

~~~text
tau = 110 ms
  130 pA: recorded  1, model  3
  150 pA: recorded  4, model  5
  190 pA: recorded  8, model  8
  230 pA: recorded 12, model 11
  270 pA: recorded 14, model 14
  first and last interval: 67.1, 67.1 ms
tau = 117 ms
  130 pA: recorded  1, model  3
  150 pA: recorded  4, model  5
  190 pA: recorded  8, model  8
  230 pA: recorded 12, model 11
  270 pA: recorded 14, model 14
  first and last interval: 71.3, 71.3 ms
~~~

The count at 270 pA is right because we tuned `tau` to it. The other four come within 2 spikes of the recorded ones. But
the intervals are all equal, and the first recorded one, 21.2 ms, is far shorter than any of them.

**(c)** Too strong. To give the count at 270 pA, the model needs a time constant more than four times the measured one,
and its intervals stay equal while those of neuron A grow. A version that fits: "Some `tau` gives counts close to neuron
A's, but at equal intervals."
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: Give the model a brake

Neuron A slows down under a steady current, as if each spike left a brake behind. Build one.

1. Copy `simulate` as `simulate_braked`, with one more argument, `brake`, and one more variable, `w = 0`: a current, in pA,
   that opposes the push.
2. In each step of time, let `w` fade first: `w -= dt / 200 * w`, before the refractory line. The membrane then feels
   `current - w`. At each spike, `w += brake`.
3. With `MODEL` at 270 pA, try a brake of 0, 20, 40, 60 and 80 pA. Keep the one whose last interval is closest to the last
   recorded one.
4. Without changing it again, count the spikes at 130, 150, 190 and 230 pA, and put them beside the recorded counts.
5. Do the same with no brake and the `tau` that you found in Step 5. Then print the first six intervals of both models at
   270 pA. Which of your results tells the two apart?
6. Write three lines: what was set on the data, what is a test, and what do the results not show?

**Hint:** with a brake of 0 your function must give the same spikes as `simulate`. Check that first.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
def simulate_braked(current, brake, R=0.1, tau=20, rest=REST, threshold=THRESHOLD,
                    refractory=2, duration=1000, dt=0.1, kicks=()):
    """simulate, with a brake: a current w that grows at each spike and fades."""
    steps = round(duration / dt)
    jump = np.zeros(steps + 1)
    for when, size in kicks:
        jump[round(when / dt)] += size
    v = np.full(steps + 1, float(rest))
    spikes, ready = [], 0
    w = 0
    for n in range(1, steps + 1):
        w -= dt / 200 * w                # it fades in the refractory period too
        if n <= ready:
            continue
        push = rest - v[n - 1] + R * (current - w)
        v[n] = v[n - 1] + dt / tau * push + jump[n]
        if v[n] >= threshold:
            spikes.append(n * dt)
            v[n] = rest
            ready = n + round(refractory / dt)
            w += brake
    return v, np.array(spikes)

print(f"recorded: last interval {INTERVALS[-1]:.1f} ms")
for brake in [0, 20, 40, 60, 80]:
    gaps = np.diff(simulate_braked(270, brake, **MODEL)[1])
    print(f"brake {brake:2} pA: first {gaps[0]:.1f}, last {gaps[-1]:.1f} ms")
long_tau = MODEL | {"tau": 110}
for current in [130, 150, 190, 230]:
    free = len(simulate(current, **MODEL)[1])
    braked = len(simulate_braked(current, 60, **MODEL)[1])
    slow = len(simulate(current, **long_tau)[1])
    print(f"{current} pA: recorded {RECORDED[current]:2}, no brake {free}, "
          f"brake of 60 {braked:2}, tau of 110 {slow:2}")
print("first six intervals at 270 pA, in ms")
print("  recorded:   ", INTERVALS[:6])
print("  brake of 60:", np.diff(simulate_braked(270, 60, **MODEL)[1])[:6].round(1))
print("  tau of 110: ", np.diff(simulate(270, **long_tau)[1])[:6].round(1))
~~~

~~~text
recorded: last interval 78.7 ms
brake  0 pA: first 16.8, last 16.8 ms
brake 20 pA: first 18.4, last 36.1 ms
brake 40 pA: first 20.3, last 56.6 ms
brake 60 pA: first 22.7, last 76.8 ms
brake 80 pA: first 25.9, last 95.8 ms
130 pA: recorded  1, no brake 14, brake of 60  3, tau of 110  3
150 pA: recorded  4, no brake 23, brake of 60  5, tau of 110  5
190 pA: recorded  8, no brake 36, brake of 60  8, tau of 110  8
230 pA: recorded 12, no brake 48, brake of 60 12, tau of 110 11
first six intervals at 270 pA, in ms
  recorded:    [21.2 49.5 65.9 64.8 69.7 74.1]
  brake of 60: [22.7 33.7 52.5 69.8 75.6 76.6]
  tau of 110:  [67.1 67.1 67.1 67.1 67.1 67.1]
~~~

The brake to keep is 60 pA.

**Which result tells the two models apart?** Not the counts: with no brake and a `tau` of 110 ms they are 3, 5, 8 and 11,
about as close to the recorded ones as the brake's. The intervals do. Without a brake they are all equal. With it they
grow, as the recorded ones do, though more slowly at first: the second is 33.7 ms against 49.5.

- **Set on the data:** `MODEL`, on the quiet steps and on the step of 130 pA, where firing began; and the brake, on one
  interval, the last at 270 pA. The `tau` of 110 ms was set too, on the count at 270 pA. The 200 ms in which the brake fades
  were set by us, and not on the data.
- **A test:** the four counts, 3, 5, 8 and 12 against the recorded 1, 4, 8 and 12 (at 130 pA, how many spikes, not that it
  fires, which was set). Also the first interval at 270 pA, 22.7 ms against 21.2.
- **Not shown:** that this brake is the neuron's own. A brake of 40 pA that fades over 300 ms gives 2, 5, 8 and 12 spikes,
  about as good, so the counts do not say which of the two neuron A has, or whether it has either. Nor do they say
  anything about other neurons.
</details>
<!-- #endregion -->

### Exercise 2: Excitation against inhibition

Many neurons send inputs to one at the same time, at moments that nobody chose. First run this cell, which is given:
`barrage` makes random inputs of 1 mV, some that excite and some that inhibit, at a number per ms that you set.

```python
def barrage(excite, inhibit, duration, seed, dt=0.1):
    """Random inputs of 1 mV and -1 mV, at `excite` and `inhibit` per ms."""
    rng = np.random.default_rng(seed)
    steps = round(duration / dt)
    net = rng.poisson(excite * dt, steps) - rng.poisson(inhibit * dt, steps)
    return [(n * dt, size) for n, size in enumerate(net) if size]

print(len(barrage(5, 4.4, duration=100, seed=1)), "moments with a push in 100 ms")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
500 moments with a push in 100 ms
~~~
</details>

In 100 ms there are 1000 steps of 0.1 ms, and in half of them something moved the voltage. In the others no input came, or
the two kinds canceled.
<!-- #endregion -->

Three model neurons get these inputs, with no current:

| Neuron | Inputs that excite, per ms | Inputs that inhibit, per ms |
|:---|---:|---:|
| first | 1.2 | 0 |
| second | 5 | 4.4 |
| third | 5 | 3.3 |

1. By hand, find the mean height over rest of each voltage, as if the neuron never fired.
2. Run each for 10 seconds, with `seed=1`. Print its spikes per second, and the standard deviation of its intervals
   divided by their mean: the closer to zero, the more even the intervals.
3. Which neuron fires from its mean, and which by chance? What did a quarter less inhibition do to the second one?

**Hint:** the mean height is $\tau$ times the net input per ms, in mV
([section 3 of the concept page](l02_concept_neurons_synapses_plasticity.qmd#c3-balance)). In the code, give
`duration=10_000` to `barrage` and to `simulate`.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for excite, inhibit in [(1.2, 0), (5, 4.4), (5, 3.3)]:
    kicks = barrage(excite, inhibit, duration=10_000, seed=1)
    spikes = simulate(0, kicks=kicks, duration=10_000)[1]
    gaps = np.diff(spikes)
    height = 20 * (excite - inhibit)
    mean = sum(gaps) / len(gaps)
    deviation = (sum((gaps - mean) ** 2) / len(gaps)) ** 0.5
    print(f"{excite} and {inhibit} per ms: mean height {height:.0f} mV, "
          f"{len(spikes) / 10:.1f} spikes per second, ratio {deviation / mean:.2f}")
~~~

~~~text
1.2 and 0 per ms: mean height 24 mV, 47.7 spikes per second, ratio 0.30
5 and 4.4 per ms: mean height 12 mV, 28.8 spikes per second, ratio 0.81
5 and 3.3 per ms: mean height 34 mV, 75.5 spikes per second, ratio 0.49
~~~

**The first neuron fires from its mean.** Its mean height would be 24 mV, over the 15 needed, so the voltage climbs to
threshold again and again, and the intervals are the most even of the three.

**The second fires by chance.** Its mean height, 12 mV, is under the threshold: only a run of inputs that happens to push
upward takes it there. Its intervals are the most uneven.

**A quarter less inhibition** takes the mean height to 34 mV, over the threshold. The third neuron fires from its mean, at
2.6 times the rate of the second. Its intervals are still less even than those of the first neuron, though its mean is
higher. The reason is the number of random inputs: 8.3 per ms in all, both kinds together, against 1.2. More random inputs
make the voltage jitter more.
</details>
<!-- #endregion -->

## Summary

- The voltage heads for the average of the equilibrium potentials, weighted by conductance. Change the mix of open channels
  and the target moves.
- The leaky integrate-and-fire neuron fires under a steady current only if resistance times current takes it past the
  threshold, which is 150 pA for the model neuron. Its rate then grows with the current.
- Inputs add up while what they left has not leaked away. An inhibitory one can keep the sum under the threshold.
- Under the timing rule, the order of input and spike decides whether a synapse gains or loses, and a synapse that gained
  can fire a neuron that it did not fire before.
- A model is tested on what it was not set on. A longer time constant and a brake both bring the counts close to neuron
  A's, so the counts cannot tell them apart. The intervals can: they grow with the brake and stay equal without it. That
  does not show that the brake is the neuron's own.
- To practice by hand, go to the [exercise page](l02_exercises_neurons_synapses_plasticity.qmd).
