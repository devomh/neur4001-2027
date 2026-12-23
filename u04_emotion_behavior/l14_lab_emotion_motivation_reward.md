---
title: "Lab: Emotion, Motivation, and Reward: Learning from Surprise"
unit: "IV"
lesson: 14
type: lab
tags: [reward, surprise, learning, choice, dopamine, amygdala, lesion, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Emotion, Motivation, and Reward: Learning from Surprise

**Goal:** follow what a learner takes from each reward, let it choose in a world that changes, damage it, and compare it with the real choices
of 11 monkeys. This lab goes with the concept page
[Emotion, Motivation, and Reward: Learning from Surprise](l14_concept_emotion_motivation_reward.qmd), which has the sources of what is said
there about people and animals.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Step 1 go with the class; Steps 2 and 3 and the two exercises of *Your Turn* are for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u04_emotion_behavior/l14_lab_emotion_motivation_reward.ipynb)

## Setup

- **One download.** Exercise 1 of *Your Turn* downloads a table of 1.5 MB. Nothing else is downloaded, and Colab has NumPy and SciPy.
- **The learners in this lab are simulated,** and the rule they follow is a model. Exercise 1 has the choices of real monkeys.
- **Three words.** The **value** of a cue is the reward expected after it. The **surprise** is the reward minus the value (its name in the
  articles is "reward prediction error"): it is over zero when more comes than was expected, and under zero when less comes. The **learning
  rate** is the share of the surprise that is added to the value.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and computes one surprise: a reward of 8 came where 3 was expected.

```python
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat

print(f"expected 3, got 8: a surprise of {8 - 3:+}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
expected 3, got 8: a surprise of +5
~~~
</details>

The surprise is written with its sign. With a reward of 3 it would be zero, and with no reward it would be -3.
<!-- #endregion -->

## Step 1: The same juice, less and less to learn

In an invented experiment, a light comes on and then a juice worth 8 points arrives. At the first trial the light predicts nothing, so its value
is 0. After each reward, the rule of [section 2 of the concept page](l14_concept_emotion_motivation_reward.qmd#c2-error) moves the value:

$$\text{new value} = \text{value} + \alpha \cdot (\text{reward} - \text{value})$$

The learning rate $\alpha$ is `rate` in the code, and here it is one half. The function `learn` prints one line for each trial. The juice comes four
times, and the fifth time it does not come. Before you run, predict the four surprises, and the sign of the fifth.

```python
def learn(rewards, rate=0.5, value=0):
    """Follow the value of a cue, reward by reward."""
    for trial, reward in enumerate(rewards, 1):
        surprise = reward - value
        new = value + rate * surprise
        print(f"trial {trial}: value {value:.2f}, reward {reward},",
              f"surprise {surprise:+.2f}, new value {new:.2f}")
        value = new

learn([8, 8, 8, 8, 0])
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
trial 1: value 0.00, reward 8, surprise +8.00, new value 4.00
trial 2: value 4.00, reward 8, surprise +4.00, new value 6.00
trial 3: value 6.00, reward 8, surprise +2.00, new value 7.00
trial 4: value 7.00, reward 8, surprise +1.00, new value 7.50
trial 5: value 7.50, reward 0, surprise -7.50, new value 3.75
~~~
</details>

The juice is the same in the first four trials, and what is learned from it halves each time, because the surprise halves. At trial 5 there is no
reward, and the surprise is under zero: 7.50 points were expected. That one trial takes away half of the value.
<!-- #endregion -->

**Your part.** Predict first, then complete the lines and run them.

**(a)** The same four rewards, with a rate of 0.1 and with a rate of 1: what is the value after the fourth? Which of the two learners suits a
juice that changes often, each time for good?

**(b)** Now the juice comes every second time: `learn([8, 0] * 4)`. Does the surprise go away?

**(c)** With a rate of one half, what is the fewest rewards of 8 that show a surprise under one half?

```python
# Complete each blank, then uncomment the line.
# learn([8] * 4, rate=____)      # (a), once with each rate
# learn([8, 0] * ____)           # (b)
# learn([8] * ____)              # (c)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("(a)")
learn([8] * 4, rate=0.1)
learn([8] * 4, rate=1)
print("(b)")
learn([8, 0] * 4)
print("(c)")
learn([8] * 6)
~~~

~~~text
(a)
trial 1: value 0.00, reward 8, surprise +8.00, new value 0.80
trial 2: value 0.80, reward 8, surprise +7.20, new value 1.52
trial 3: value 1.52, reward 8, surprise +6.48, new value 2.17
trial 4: value 2.17, reward 8, surprise +5.83, new value 2.75
trial 1: value 0.00, reward 8, surprise +8.00, new value 8.00
trial 2: value 8.00, reward 8, surprise +0.00, new value 8.00
trial 3: value 8.00, reward 8, surprise +0.00, new value 8.00
trial 4: value 8.00, reward 8, surprise +0.00, new value 8.00
(b)
trial 1: value 0.00, reward 8, surprise +8.00, new value 4.00
trial 2: value 4.00, reward 0, surprise -4.00, new value 2.00
trial 3: value 2.00, reward 8, surprise +6.00, new value 5.00
trial 4: value 5.00, reward 0, surprise -5.00, new value 2.50
trial 5: value 2.50, reward 8, surprise +5.50, new value 5.25
trial 6: value 5.25, reward 0, surprise -5.25, new value 2.62
trial 7: value 2.62, reward 8, surprise +5.38, new value 5.31
trial 8: value 5.31, reward 0, surprise -5.31, new value 2.66
(c)
trial 1: value 0.00, reward 8, surprise +8.00, new value 4.00
trial 2: value 4.00, reward 8, surprise +4.00, new value 6.00
trial 3: value 6.00, reward 8, surprise +2.00, new value 7.00
trial 4: value 7.00, reward 8, surprise +1.00, new value 7.50
trial 5: value 7.50, reward 8, surprise +0.50, new value 7.75
trial 6: value 7.75, reward 8, surprise +0.25, new value 7.88
~~~

**(a)** The values are 2.75 and 8.00. The learner with rate 1 suits that juice: each new value is the last reward, so after a change for good it
needs one trial to be right again.

**(b)** No. The last two values are 5.31 and 2.66, and the last two surprises are +5.38 and -5.31. You see the pattern at once, but this rule
keeps one number and nothing about the order. It cannot predict "now yes, now no", so the surprise stays.

**(c)** Six. At the fifth reward the surprise is exactly one half, which is not under one half.
</details>
<!-- #endregion -->

## Step 2: A learner in a world that changes

Now the learner chooses. It keeps one value for each of two options, and the difference between the values decides how probable each choice is.
This is the formula of [section 4 of the concept page](l14_concept_emotion_motivation_reward.qmd#c4-choice):

$$P(A) = \frac{1}{1 + e^{-\beta (V_A - V_B)}}$$

The **sharpness** $\beta$ is `sharp` in the code. It says how much a difference in value counts in the choice. The cell has three functions:

- `chance` is the formula.
- `session` simulates 4,000 learners who make 80 choices each. One option is rewarded 80% of the time and the other 20%. Once, after 30 to 50
  choices, the two options swap. A reward counts 1 and no reward counts 0. Both values start at one half.
- `report` prints three percentages: how often the better option was taken, how often a choice was made again right after it was
  rewarded, and how often it was made again right after it was not.

```python
def chance(a, b, sharp):
    """The probability of choosing an option of value a over one of value b."""
    return 1 / (1 + np.exp(-sharp * (a - b)))

def report(best, picks, paid, same_block=True):
    """How often the better option, and the last choice again, were taken."""
    again = picks[1:] == picks[:-1]
    after = [again[same_block & (paid[:-1] == was)].mean() for was in [True, False]]
    print(f"better option {100 * best.mean():.0f}%; same choice again:",
          f"{100 * after[0]:.0f}% after a reward, {100 * after[1]:.0f}% after none")

def session(rate=0.2, sharp=9, n=4000):
    """n learners, 80 choices each; between choice 30 and 50 the options swap."""
    rng = np.random.default_rng(14)
    value, everyone = np.full((n, 2), 0.5), np.arange(n)
    swap = rng.integers(30, 51, size=n)
    picks, best, paid = [], [], []
    for trial in range(80):
        better = (trial >= swap).astype(int)              # option 0, later option 1
        first = chance(value[:, 0], value[:, 1], sharp)
        pick = (rng.random(n) >= first).astype(int)
        reward = rng.random(n) < np.where(pick == better, 0.8, 0.2)
        value[everyone, pick] += rate * (reward - value[everyone, pick])
        picks.append(pick)
        best.append(pick == better)
        paid.append(reward)
    report(np.array(best), np.array(picks), np.array(paid))

print(f"values 6 and 4, sharpness 0.5: {chance(6, 4, 0.5):.2f}")
session()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
values 6 and 4, sharpness 0.5: 0.73
better option 85%; same choice again: 95% after a reward, 70% after none
~~~
</details>

These learners take the better option in 85% of their choices, although nobody tells them about the swap. After a reward they nearly always choose the
same again. After none they still do so in 70% of the cases.
<!-- #endregion -->

**Your part.** Predict the three percentages of (a) and (b), at least as "higher" or "lower" than in the worked run, then run.

**(a)** A sharpness of 0. What does this learner do after a choice that was not rewarded?

**(b)** A learning rate of 1. And this one?

**(c)** The values are 6 and 4. What is the least whole sharpness that gives the better option a probability of 90% or more?

**(d)** Judge: "After no reward the worked learner makes the same choice again in 70% of the cases, so it learns nothing from it."

```python
# Complete each blank, then uncomment the line.
# session(sharp=____)                      # (a)
# session(rate=____)                       # (b)
# print(f"{chance(6, 4, ____):.2f}")       # (c)
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
session(sharp=0)
session(rate=1)
print(f"sharpness 1: {chance(6, 4, 1):.2f}; sharpness 2: {chance(6, 4, 2):.2f}")
~~~

~~~text
better option 50%; same choice again: 50% after a reward, 50% after none
better option 78%; same choice again: 100% after a reward, 48% after none
sharpness 1: 0.88; sharpness 2: 0.98
~~~

**(a)** 50%, 50% and 50%: chance. With a sharpness of 0 the values do not count, so what happened before changes nothing in the next choice.

**(b)** 78%, 100% and 48%. It keeps any choice that was just rewarded. One unlucky trial is enough to make it leave about half of the time, and so it
takes the better option less often than the worked learner.

**(c)** 2. A sharpness of 1 gives 0.88, which is not enough.

**(d)** Not supported. After a reward the same learner repeats its choice in 95% of the cases, and after none in 70%. The rule lowers the
value of the option each time no reward comes. But the better option fails one time in five: one failure is weak evidence against it, and to stay is
often right.
</details>
<!-- #endregion -->

## Step 3: Break the model: losses that teach less

The learners of this step may play an invented machine or leave it. A game wins 10 points one time in four and loses 10 points otherwise. To leave
the machine is worth 0. Now the rule has two learning rates: the **gain rate** $\alpha_+$ (`up`) for a surprise over zero, and the
**loss rate** $\alpha_-$ (`down`) for a surprise under zero.

The function `machine` simulates 2,000 learners for 300 rounds, with a sharpness of 0.3. It prints the mean of their values at the end, the
percentage who play in the last round, and the points that a learner has won or lost, on average. In the worked run the two rates are equal.

```python
def machine(up, down, win=0.25, sharp=0.3, n=2000, rounds=300):
    """n learners play a machine or leave it (value 0), round after round."""
    rng = np.random.default_rng(14)
    value, points = np.zeros(n), np.zeros(n)
    for _ in range(rounds):
        plays = rng.random(n) < chance(value, 0, sharp)
        outcome = np.where(rng.random(n) < win, 10, -10)
        rate = np.where(outcome > value, up, down)
        value = value + plays * rate * (outcome - value)
        points = points + plays * outcome
    print(f"mean value {value.mean():+.1f}; {100 * plays.mean():.0f}% still play;",
          f"points for each learner {points.mean():+.0f}")

machine(up=0.1, down=0.1)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
mean value -5.8; 16% still play; points for each learner -294
~~~
</details>

At the end 16% still play. The machine gives -5 points a game on average, and
[section 4 of the concept page](l14_concept_emotion_motivation_reward.qmd#c4-rates) finds that with equal rates the value settles there. Here the mean
value is -5.8, a little lower. The reason is in the choices: a learner whose value falls low, after some bad luck, seldom plays, and so it seldom
corrects the value.
<!-- #endregion -->

One more call shows that this is the reason. With a sharpness of 0, all play about half of the rounds, whatever the value.

```python
machine(up=0.1, down=0.1, sharp=0)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
mean value -4.9; 49% still play; points for each learner -746
~~~
</details>

The mean value is now the formula's -5, but for chance.
<!-- #endregion -->

**Your part.** Now break the learner.

**(a)** The loss rate falls to 0.02 and the gain rate stays at 0.1. Predict the value from section 4 of the concept page, then run. Who loses more points, these
learners or the worked ones?

**(b)** A good machine wins three times in four: `win=0.75`. Compare the learner with `up=0.02, down=0.1` with the learner whose two rates are 0.1.
What does the first one miss?

**(c)** What in the model stands for a medicine, and what does the model leave out?

**(d)** Judge: "So people who gamble on such a medicine have a small loss rate."

```python
# Complete each blank, then uncomment the line.
# machine(up=0.1, down=____)                   # (a)
# machine(up=____, down=____, win=0.75)        # (b), once for each learner
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("(a)")
machine(up=0.1, down=0.02)
print("(b)")
machine(up=0.02, down=0.1, win=0.75)
machine(up=0.1, down=0.1, win=0.75)
~~~

~~~text
(a)
mean value +2.3; 66% still play; points for each learner -945
(b)
mean value -2.9; 29% still play; points for each learner +507
mean value +4.7; 79% still play; points for each learner +1160
~~~

**(a)** The value is 2.3, a little under the 2.5 of section 4, for the same reason as before. The learners with the small loss rate lose more: 945 points on
average, against 294. The machine is the same, but 66% of them still play it at the end.

**(b)** A good game. Its value is under zero for this learner, -2.9, and only 29% still play, against 79% with equal rates. Most of these learners leave
a machine that gives 5 points a game on average.

**(c)** The loss rate: the model asks what would follow if a medicine lowered it. The model leaves out wanting apart from value, the brake that holds
an action back, other people, and feeling.

**(d)** Too strong. A version that fits: "A small loss rate would give such behavior; whether these medicines lower it is contested."
[Section 4 of the concept page](l14_concept_emotion_motivation_reward.qmd#c4-rates) has the evidence. A model that behaves like a person does not show that
the person works like the model.
</details>
<!-- #endregion -->

## Your Turn

Try each one before you open its solution. Exercise 1 uses the function `report` of Step 2, and Exercise 2 its function `session`.

### Exercise 1: Eleven monkeys, two lesions

The task of Step 2 is a real one. In [Amygdala and Ventral Striatum Make Distinct Contributions to Reinforcement
Learning](https://doi.org/10.1016/j.neuron.2016.09.025), monkeys chose between two pictures. Juice came 80% of the time for one and 20% of the time for
the other, and the pictures swapped once in a block of 80 choices. Four monkeys had lesions of both amygdalae and three had lesions of both
ventral striata, made for the study. Four had no lesion. Both places are among those in
[section 2 of the concept page](l14_concept_emotion_motivation_reward.qmd#c2-brain).

The choices are public: [Probabilistic and Deterministic Reversal Learning Datasets from Rhesus
Macaques](https://doi.org/10.5281/zenodo.20086410) (Costa, Zenodo, CC BY 4.0). The next cell is given. It downloads the table, keeps the condition of 80%
against 20%, and prints the three percentages of Step 2 for the monkeys with no lesion.

```python
URL = ("https://zenodo.org/api/records/20086410/files/"
       "stochasticRL_CostaAverbeck2016.mat/content")
path = Path("/tmp/costa_averbeck_2016.mat")
if not path.exists():
    urllib.request.urlretrieve(URL, path)
table = loadmat(path)["stochasticRL"]
table = table[table[:, 11] == 8020]                       # 80% against 20%

def monkeys(group, who=None):
    """group: 1 no lesion, -1 amygdala, -2 ventral striatum; who: one monkey."""
    rows = table[table[:, 15] == group]
    if who is not None:
        rows = rows[rows[:, 0] == who]
    first, before_swap = rows[:, 8] == 1, rows[:, 9] == 1
    block = rows[:, [0, 1, 3]]                            # monkey, day, block
    report(first == before_swap, rows[:, 8], rows[:, 10] == 1,
           (block[1:] == block[:-1]).all(axis=1))

print(len(table), "choices of", len(np.unique(table[:, 0])), "monkeys")
monkeys(1)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
109760 choices of 11 monkeys
better option 85%; same choice again: 96% after a reward, 72% after none
~~~
</details>

The first number of `monkeys` is the group: 1 for no lesion, -1 for the amygdala, -2 for the ventral striatum. A second number asks for one monkey.
<!-- #endregion -->

**(a)** Run `monkeys(-1)` and `monkeys(-2)`. Is the amygdala group farther from the monkeys with no lesion after a reward, or after none?

**(b)** Now one by one: `monkeys(1, who)` for monkeys 6, 7, 8 and 10; `monkeys(-1, who)` for 1 to 4; `monkeys(-2, who)` for 11 to 13. After a reward, does
either lesion group overlap with the monkeys with no lesion?

**(c)** What does a lesion show that a recording does not?

**(d)** Judge: (1) "The amygdala is for fear, so it has no part in learning from reward." (2) "The ventral striatum is the reward center."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
print("(a)")
monkeys(-1)
monkeys(-2)
print("(b) no lesion")
for who in [6, 7, 8, 10]:
    monkeys(1, who)
print("amygdala")
for who in [1, 2, 3, 4]:
    monkeys(-1, who)
print("ventral striatum")
for who in [11, 12, 13]:
    monkeys(-2, who)
~~~

~~~text
(a)
better option 62%; same choice again: 73% after a reward, 57% after none
better option 69%; same choice again: 79% after a reward, 57% after none
(b) no lesion
better option 85%; same choice again: 96% after a reward, 70% after none
better option 90%; same choice again: 99% after a reward, 77% after none
better option 81%; same choice again: 94% after a reward, 72% after none
better option 84%; same choice again: 95% after a reward, 69% after none
amygdala
better option 59%; same choice again: 63% after a reward, 51% after none
better option 59%; same choice again: 79% after a reward, 66% after none
better option 64%; same choice again: 75% after a reward, 54% after none
better option 69%; same choice again: 82% after a reward, 61% after none
ventral striatum
better option 69%; same choice again: 79% after a reward, 59% after none
better option 70%; same choice again: 81% after a reward, 57% after none
better option 68%; same choice again: 78% after a reward, 55% after none
~~~

**(a)** After a reward. The amygdala group is 23 points under the monkeys with no lesion after a reward, and 15 points under them after none.

**(b)** No. After a reward, the monkeys with no lesion repeat their choice in 94% of the cases or more, and the seven with a lesion in 82% at most.

**(c)** That this learning, which is worse after the lesion, depended, at least in part, on something there. A recording shows what goes together
with the learning, and that can be so without the learning depending on it: see
[section 2 of the concept page](l14_concept_emotion_motivation_reward.qmd#c2-cause).

**(d)** (1) Not supported. With these lesions of the amygdala, monkeys took the better option less often, 62% against 85%, in a task whose reward is
juice. (2) Too strong. A version that fits: "This learning depended, at least in part, on something there too." Both lesion groups did worse, so the
ventral striatum is not the only place that counts, and neither group fell to chance, 50%.
</details>
<!-- #endregion -->

### Exercise 2: Same score, which damage?

The learner of Step 2 comes near the monkeys with no lesion: 85%, 95% and 70%, against their 85%, 96% and 72%. Its rate, 0.2, and its sharpness, 9, were
chosen so. Damage it in two ways, one at a time, until it takes the better option in 62% of its choices, as the monkeys with lesions of the
amygdala do.

**(a)** Lower only `sharp`, and leave `rate` as it was.

**(b)** Lower only `rate`, and leave `sharp` as it was.

**(c)** Compare the other two percentages with those of the amygdala group, 73% and 57%. Which damage looks like the lesion?

**(d)** Judge: (1) "Both learners reach 62%, so they have the same problem." (2) "So the amygdala sets the learning rate."

**Hint:** halve the number, run, and look at the first percentage. If it is still over 62, halve again; if it is under, go back up a little.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
session(sharp=1.3)
session(rate=0.035)
~~~

~~~text
better option 62%; same choice again: 62% after a reward, 44% after none
better option 62%; same choice again: 73% after a reward, 58% after none
~~~

**(a), (b)** A sharpness of about 1.3, or a rate of about 0.035. Near values serve as well.

**(c)** The smaller rate. It comes within one point of the group on all three percentages. With less sharpness the learner repeats its choice too
seldom in both cases: 62% against 73% after a reward, and 44% against 57% after none.

**(d)** (1) Not supported. What each does after a reward and after none is different, so one score hid two kinds of damage. (2) Too strong. A version that fits: "In
this simple model, a smaller learning rate gives the group's three numbers." With a fuller model,
[the article](https://doi.org/10.1016/j.neuron.2016.09.025) found two changes in the monkeys with lesions of the amygdala: less learning from reward,
and less consistent choice. And a match between a model and an animal is not yet a mechanism, as Lesson 4 says.
</details>
<!-- #endregion -->

## Summary

- What is learned from a reward is a share of its surprise. In Step 1 the same juice taught less each time it came.
- A learner that keeps one number for a cue cannot predict a pattern: when the juice came every second time, the surprise stayed.
- The sharpness says how much the values count in a choice, and the learning rate how fast they change. To repeat a choice that has just failed can be right.
- A learner that takes less from losses than from gains can keep playing a machine that loses. Whether a medicine does that to a person is another question.
- In the real choices, both lesions made this learning worse, and neither took all of it away. Two different damages of the model gave the same score,
  and what the learner did after a reward and after none told them apart.
- To practice by hand, go to the [exercise page](l14_exercises_emotion_motivation_reward.qmd). Lesson 15 goes on with the brake.
