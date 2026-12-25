---
title: "Lab: Brain Injury and Altered Awareness: a Closed Skull, and a Person Who Does Not Answer"
unit: "VI"
lesson: 26
type: lab
tags: [brain-injury, intracranial-pressure, coma, minimally-conscious-state, locked-in-syndrome, hidden-awareness, likelihood-ratio]
difficulty: introductory
duration: "60 mins"
---

# Lab: Brain Injury and Altered Awareness: a Closed Skull, and a Person Who Does Not Answer

**Goal:** add volume to a closed skull and see when the pressure climbs; find what an examiner sees, and does not see, in six states; weigh an answer and a
silence in a scanner; and then test the model of repeated examinations on 692 real ratings. This lab goes with the concept page
[Brain Injury and Altered Awareness: a Closed Skull, and a Person Who Does Not Answer](l26_concept_brain_injury_awareness.qmd), which has the sources of
what is said there about people and brains.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked runs and question (a) of Steps 1, 2 and 3 go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u06_consciousness/l26_lab_brain_injury_awareness.ipynb)

## Setup

- **What is invented and what is real.** Steps 1 and 2 are invented models: we chose their numbers, and the people in the questions are invented too. Step 3 uses
  counts that a study published, with an invented suspicion and an invented share of false alarms. The ratings of Exercise 1 are real.
- **One cell downloads.** The given cell of Exercise 1, in *Your Turn*, downloads one file of 93 kB. Colab has everything that this lab imports.
- **What this lab is not.** Nothing here diagnoses anyone or advises anyone about their care.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of
[Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-people). **Fits the evidence:** the claim says no more than the evidence
shows. **Too strong:** the evidence supports a weaker version of the claim itself, with the same subject and direction, and a smaller size, a narrower
condition or a "can". **Not supported:** the evidence goes against it, or there is none, and no such version is left. If a claim is too strong,
rewrite it so that it fits.

The next cell has the imports and one pressure from the model of [the concept page](l26_concept_brain_injury_awareness.qmd#c2-skull). At rest the pressure inside this
skull is 10 mmHg. It takes in 30 mL more at no cost, its reserve; past that, each further 10 mL doubles the pressure. The cell adds 50 mL.

```python
import csv
import statistics
import urllib.request

REST, RESERVE, DOUBLE = 10, 30, 10   # mmHg; mL at no cost; mL that double it
volume = 50
pressure = REST * 2 ** ((volume - RESERVE) / DOUBLE)
print(f"{volume} mL more in the skull: {pressure:.1f} mmHg")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
50 mL more in the skull: 40.0 mmHg
~~~
</details>

Of the 50 mL, the reserve takes 30. The other 20 are two steps of 10, so the pressure doubles twice: from 10 to 20, and from 20 to 40 mmHg.
<!-- #endregion -->

## Step 1: A closed box

`inside(volume)` is the pressure inside with that many mL more. Blood arrives at a mean pressure of 90 mmHg, and what is left to push it through the brain is the
**perfusion**: 90 minus the pressure inside. In this lesson a perfusion under 60 mmHg counts as too low. An operation that opens the skull gives the brain room. In the
model, `room` is that number of mL, and it acts as a larger reserve.

The cell adds more and more volume, first with the skull closed and then with an opening that gives 20 mL. Before you run it, guess in which row the closed skull first has a
perfusion under 60.

```python
BLOOD = 90        # mmHg: the mean pressure of the blood that arrives

def inside(volume, room=0):
    """The pressure inside with that many mL more; room: what an opening gives."""
    over = max(0, volume - RESERVE - room)
    return REST * 2 ** (over / DOUBLE)

def perfusion(volume, room=0):
    """What is left to push blood through the brain."""
    return BLOOD - inside(volume, room)

print("added   inside  perfusion   opened: inside  perfusion")
for volume in (0, 30, 40, 50, 60):
    print(f"{volume:3d} mL  {inside(volume):6.1f}  {perfusion(volume):9.1f}"
          f"           {inside(volume, 20):6.1f}  {perfusion(volume, 20):9.1f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
added   inside  perfusion   opened: inside  perfusion
  0 mL    10.0       80.0             10.0       80.0
 30 mL    10.0       80.0             10.0       80.0
 40 mL    20.0       70.0             10.0       80.0
 50 mL    40.0       50.0             10.0       80.0
 60 mL    80.0       10.0             20.0       70.0
~~~
</details>

With the skull closed, the first 30 mL change nothing. The next 10 mL cost 10 mmHg, the 10 after them 20, and the last 10 cost 40. The perfusion is under 60 from the row of 50 mL
on. Opened, the same skull has a perfusion of 70 or more in all five rows.

What the opening takes away depends on when it is made. At 30 mL there is nothing to take away: the pressure is 10 either way. At 60 mL it takes the pressure from 80 to 20.
<!-- #endregion -->

**(a)** Take 35, 45 and 55 mL, with the skull closed. By how much do the first ten mL, from 35 to 45, multiply the pressure? And the next ten? Predict, then run.

```python
# (a) Predict first. Then uncomment and run.
# for volume in (35, 45, 55):
#     print(f"{volume} mL: {inside(volume):.1f} mmHg")
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
for volume in (35, 45, 55):
    print(f"{volume} mL: {inside(volume):.1f} mmHg")
~~~

~~~text
35 mL: 14.1 mmHg
45 mL: 28.3 mmHg
55 mL: 56.6 mmHg
~~~

By 2, both times. Doubling a larger pressure adds more: the first ten mL add about 14 mmHg and the next ten about 28, so each ten cost twice the ten before.
</details>
<!-- #endregion -->

**(b)** Complete the first line with the largest whole number of mL at which the perfusion is 60 or more. Then do the same in the second line, for the opened skull.

**(c)** After a fall, someone says: "She has talked for three hours since the fall, so nothing is bleeding." Judge the claim with the model, for a bleeding that adds 10 mL an hour.

```python
# (b) Complete each blank, then uncomment.
# print(f"closed: {perfusion(____):.1f}")
# print(f"opened: {perfusion(____, 20):.1f}")

# (c) Uncomment and run.
# for hours in (0, 3, 4):
#     print(f"{hours} hours of bleeding: {inside(10 * hours):.1f} mmHg")
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
for volume in (45, 46):
    print(f"closed, {volume} mL: {perfusion(volume):.1f}")
for volume in (65, 66):
    print(f"opened, {volume} mL: {perfusion(volume, 20):.1f}")
for hours in (0, 3, 4):
    print(f"{hours} hours of bleeding: {inside(10 * hours):.1f} mmHg")
~~~

~~~text
closed, 45 mL: 61.7
closed, 46 mL: 59.7
opened, 65 mL: 61.7
opened, 66 mL: 59.7
0 hours of bleeding: 10.0 mmHg
3 hours of bleeding: 10.0 mmHg
4 hours of bleeding: 20.0 mmHg
~~~

**(b)** 45 mL closed and 65 mL opened. The room of 20 mL moves the limit by its own size, 20 mL.

**(c)** **Not supported.** In the model, three hours of bleeding use up the reserve and leave the pressure where it was, at 10 mmHg. A person who bleeds and one who does not have the same pressure
at that hour, so being well for that time does not tell the two apart. One hour later the pressure has doubled.
</details>
<!-- #endregion -->

## Step 2: What the bedside shows

A state is now four numbers from 0 to 100, read against one line, 50: `wake`, `aware`, `limbs` and `eyes`. The last two say how well the person can move a hand, or the eyes, when asked.
`bedside(state)` gives what an examiner sees:

- with `wake` under the line, `eyes closed`;
- with `wake` at the line or more, `responds` if `aware` reaches the line and so does a part that was asked for;
- otherwise, `no response`.

The examiner never sees `aware`. The cell prints what the bedside shows when only a hand is asked for, then when the eyes are asked for too, and in the last column whether the
person is aware in the model.

Its last line is about asking again. If a person shows a sign in a share `q` of examinations, each a separate chance, `missed(q, n)` is the chance that `n` of them all miss it.

```python
LINE = 50
STATES = {
    "coma": {"wake": 10, "aware": 5, "limbs": 30, "eyes": 10},
    "unresponsive wakefulness": {"wake": 80, "aware": 10, "limbs": 60, "eyes": 60},
    "minimal, a good hour": {"wake": 75, "aware": 60, "limbs": 55, "eyes": 60},
    "minimal, a poor hour": {"wake": 70, "aware": 30, "limbs": 55, "eyes": 60},
    "locked-in": {"wake": 95, "aware": 95, "limbs": 0, "eyes": 85},
    "hidden awareness": {"wake": 80, "aware": 80, "limbs": 20, "eyes": 30},
}

def bedside(state, asked=("limbs", "eyes")):
    """What an examiner sees who asks for a movement of those parts."""
    if state["wake"] < LINE:
        return "eyes closed"
    if state["aware"] >= LINE and any(state[part] >= LINE for part in asked):
        return "responds"
    return "no response"

def missed(q, n):
    """The chance that n separate examinations miss a sign shown in a share q."""
    return (1 - q) ** n

print(f"{'state':25s} {'hand asked':12s} {'eyes too':12s} aware")
for name, state in STATES.items():
    print(f"{name:25s} {bedside(state, ['limbs']):12s} {bedside(state):12s} "
          f"{state['aware'] >= LINE}")
print(f"a sign in 4 of 10: missed once {missed(0.4, 1):.1%}, "
      f"five times {missed(0.4, 5):.1%}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
state                     hand asked   eyes too     aware
coma                      eyes closed  eyes closed  False
unresponsive wakefulness  no response  no response  False
minimal, a good hour      responds     responds     True
minimal, a poor hour      no response  no response  False
locked-in                 no response  responds     True
hidden awareness          no response  no response  True
a sign in 4 of 10: missed once 60.0%, five times 7.8%
~~~
</details>

Asked for a hand, the person in the locked-in state gives the same line as the person in unresponsive wakefulness. Asking for the eyes too separates them. For hidden awareness it does
not: that person is aware, and neither part reaches the line. In the minimally conscious state, the
answer depends on the hour: `aware` is over the line in the good one and under it in the poor one.

A sign that comes and goes is missed less often by five examinations than by one. Shown 4 times in 10, it is missed by one examination 60% of the time, and by all five 7.8% of the time.
<!-- #endregion -->

**(a)** Change one number of `"hidden awareness"` so that `bedside(changed)` gives `responds`. The braces make a changed copy, and `STATES` stays as it was. Which numbers can do it
alone, and to what value? Predict, then complete the line.

```python
# (a) Predict first. Then complete the two blanks and uncomment.
# changed = {**STATES["hidden awareness"], "____": ____}
# print(bedside(changed))
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
for part in ("limbs", "eyes"):
    for value in (49, 50):
        changed = {**STATES["hidden awareness"], part: value}
        print(f"{part} at {value}: {bedside(changed)}")
~~~

~~~text
limbs at 49: no response
limbs at 50: responds
eyes at 49: no response
eyes at 50: responds
~~~

`limbs` or `eyes`, to 50 or more: one part that can answer is enough. `wake` and `aware` are over the line already, so changing either of them alone cannot do it.
</details>
<!-- #endregion -->

**(b)** A sign shows in 3 of 10 examinations. Complete the line with the fewest examinations that all miss it 5% of the time or less.

**(c)** Judge with the table: "Eyes open and no response: this person is not aware."

```python
# (b) Complete the blank, then uncomment.
# print(f"{missed(0.3, ____):.1%}")

# (c) Uncomment and run: who gives this line when a hand is asked for?
# for name, state in STATES.items():
#     if bedside(state, ["limbs"]) == "no response":
#         print(f"{name}: aware {state['aware'] >= LINE}")
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
for n in (8, 9):
    print(f"{n} examinations: {missed(0.3, n):.1%}")
for name, state in STATES.items():
    if bedside(state, ["limbs"]) == "no response":
        print(f"{name}: aware {state['aware'] >= LINE}")
~~~

~~~text
8 examinations: 5.8%
9 examinations: 4.0%
unresponsive wakefulness: aware False
minimal, a poor hour: aware False
locked-in: aware True
hidden awareness: aware True
~~~

**(b)** 9 examinations. Eight still miss it a little more than 5% of the time.

**(c)** **Too strong.** "This person may not be aware" fits. Of the four states that give this line when a hand is asked for, two are aware.
</details>
<!-- #endregion -->

## Step 3: An answer and a silence

A person who follows no command at the bedside is asked, in a scanner or with an EEG, to imagine something. The test gives **an answer** or **a silence**. How much should each one change what
we think? As in earlier lessons, the odds before are multiplied by the ratio of the result:

- for an answer, the share of aware people who answer over the share of the others who seem to;
- for a silence, one minus the first share over one minus the second.

Nobody knows the first share for people who cannot show that they are aware. A control group has to stand in for them, and the cell tries two:

- **patients who do follow commands at the bedside.** In the study on [the concept page](l26_concept_brain_injury_awareness.qmd#c3-hidden), 43 of 112 of them answered, 38%.
  (Of the 241 participants with no observable response to commands, 60 answered.)
- **healthy people.** We take 90%, an invented number inside the 70 to 100% that was published.

The suspicion of 30% before the test is invented, and so is the 5% of people not aware who seem to answer. Before you run the cell, guess which group makes a silence weigh more.

```python
def after(p, ratio):
    """The probability after a result with that ratio, through the odds."""
    odds = p / (1 - p) * ratio
    return odds / (1 + odds)

suspected = 0.3       # invented: the probability before the scan
false_alarm = 0.05    # invented: the share of those not aware who seem to answer
controls = {"patients who follow commands": 0.38, "healthy people": 0.9}
for group, answer in controls.items():
    seen = answer / false_alarm
    silent = (1 - answer) / (1 - false_alarm)
    print(f"{group}: {answer:.0%} answer in the scanner")
    print(f"  an answer: ratio {seen:.2f}, {after(suspected, seen):.1%}")
    print(f"  silence:   ratio {silent:.2f}, {after(suspected, silent):.1%}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
patients who follow commands: 38% answer in the scanner
  an answer: ratio 7.60, 76.5%
  silence:   ratio 0.65, 21.9%
healthy people: 90% answer in the scanner
  an answer: ratio 18.00, 88.5%
  silence:   ratio 0.11, 4.3%
~~~
</details>

An answer raises the suspicion of 30% a lot with either group, to 76.5% or 88.5%. A silence depends on the group. Judged by healthy people it seems to settle the matter: 4.3% is left. Judged by
patients it lowers the suspicion only to 21.9%, because most of the patients who do follow commands gave a silence too. The person in the scanner has an injured brain, as those patients do,
so theirs is the closer comparison.
<!-- #endregion -->

**(a)** Now start from a suspicion of 50%, with the patients as the control group. What is the probability that the person is aware after an answer, and after a silence? Predict, then run.

```python
# (a) Predict first. Then uncomment and run.
# answer = controls["patients who follow commands"]
# print(f"an answer: {after(0.5, answer / false_alarm):.1%}")
# print(f"a silence: {after(0.5, (1 - answer) / (1 - false_alarm)):.1%}")
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
answer = controls["patients who follow commands"]
print(f"an answer: {after(0.5, answer / false_alarm):.1%}")
print(f"a silence: {after(0.5, (1 - answer) / (1 - false_alarm)):.1%}")
~~~

~~~text
an answer: 88.4%
a silence: 39.5%
~~~

The answer moves the probability by 38.4 points and the silence by 10.5.
</details>
<!-- #endregion -->

**(b)** How good would the test have to be for a silence to say much? Complete the line with the share of answers in the control group, to two decimals, at which a silence first brings a
suspicion of 50% to 20% or less.

**(c)** Judge, with (a): "The scan showed no answer, so she is not aware."

```python
# (b) Complete the blank, then uncomment.
# print(f"{after(0.5, (1 - ____) / (1 - false_alarm)):.1%}")
```

<!-- #region -->
<details><summary>Solution of (b) and (c)</summary>

~~~python
for answer in (0.76, 0.77):
    left = after(0.5, (1 - answer) / (1 - false_alarm))
    print(f"{answer:.2f} answer: a silence leaves {left:.1%}")
~~~

~~~text
0.76 answer: a silence leaves 20.2%
0.77 answer: a silence leaves 19.5%
~~~

**(b)** 0.77, more than twice the 0.38 seen in the patients.

**(c)** **Too strong.** "It is somewhat less likely that she is aware" fits: from a suspicion of 50%, a silence leaves 39.5%.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: Many eyes on one person

In Step 2, every person showed the sign in the same share of examinations. Do real people? The data are those of *Wisdom of the caregivers* (Hermann and others, 2019), on
[Dryad](https://doi.org/10.5061/dryad.1m03145) under the licence [CC0](https://creativecommons.org/publicdomain/zero/1.0/); the cell reads the copy
[on Zenodo](https://zenodo.org/records/4997413).

- **The ratings:** nurses and nursing assistants of one hospital rated 47 patients. At the end of a shift, each marked on a line from 0 to 100 the best level of consciousness seen during it.
- **The diagnosis:** experts examined each patient several times, and the diagnosis is the highest level that they found. It is the unresponsive wakefulness syndrome (`UWS`) in 20 people and the
  minimally conscious state (`MCS`) in 27. The staff who rated did not know the experts' result.
- **The cause** was a lack of oxygen in 53% of the patients and a traumatic injury in 17%.

The given cell downloads the file. `csv.DictReader` reads each line as a dictionary, with the names of the columns as keys, and `people.setdefault(key, [])` gives the list kept under that key, an empty one
the first time. Then `group(state)` gives one list of ratings for each person with that diagnosis, and `share(ratings)` gives the share of them that reach the line. The line is 50, as
in Step 2; it is this lesson's choice, not the study's.

```python
URL = "https://zenodo.org/records/4997413/files/DoC-feeling.csv?download=1"
raw = urllib.request.urlopen(URL, timeout=60).read().decode("latin-1")
people = {}
for row in csv.DictReader(raw.splitlines(), delimiter=";"):
    ratings = people.setdefault((row["state"], row["patient"]), [])
    ratings.append(10 * float(row["presence"]))   # centimeters to 0-100 points

def group(state):
    """One list of ratings for each person with that diagnosis."""
    return [ratings for (s, _), ratings in people.items() if s == state]

def share(ratings):
    """The share of a person's ratings that reach the line."""
    return sum(r >= LINE for r in ratings) / len(ratings)

for state in ("UWS", "MCS"):
    lists = group(state)
    print(f"{state}: {len(lists)} people, {sum(map(len, lists))} ratings")
first = group("MCS")[0]
print(f"one person: {len(first)} ratings, {min(first):.0f} to {max(first):.0f}, "
      f"median {statistics.median(first):.0f}, share {share(first):.2f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
UWS: 20 people, 289 ratings
MCS: 27 people, 403 ratings
one person: 18 ratings, 11 to 100, median 95, share 0.89
~~~
</details>

The person on the last line was rated 18 times, from 11 to 100. Most of those ratings reach the line and some do not.
<!-- #endregion -->

**(a)** Pool the ratings of each person: how many people of each group have a median that reaches the line? Of the single ratings, 43.2% of those of people in MCS are under the line, and 5.9% of those
of people in UWS reach it. Compare.

**(b)** For the people in MCS, find the mean of `share`. Put that mean in `missed`, with five ratings. Then compute `missed(share(ratings), 5)` for each person, and take the mean of those.

**(c)** How many people in MCS never reach the line, how many always do, and how many do both? How many in UWS never reach it?

**(d)** For each person in UWS, find the chance that at least one of five ratings reaches the line. What is the mean?

**(e)** Judge three claims:

1. "Here the median takes away all the false alarms and leaves most of the misses."
2. "A person who never reached the line is not conscious."
3. "When a nurse rates a person in UWS over the line, the nurse is wrong."

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
mcs, uws = group("MCS"), group("UWS")
for state, lists in (("MCS", mcs), ("UWS", uws)):
    reach = sum(statistics.median(ratings) >= LINE for ratings in lists)
    print(f"(a) {state}: the median reaches the line in {reach} of {len(lists)}")

shares = [share(ratings) for ratings in mcs]
mean_share = sum(shares) / len(shares)
own = [missed(q, 5) for q in shares]
print(f"(b) mean share {mean_share:.2f}")
print(f"    five ratings miss, everyone alike: {missed(mean_share, 5):.1%}")
print(f"    five ratings miss, each person's own share: {sum(own) / len(own):.1%}")

never = sum(q == 0 for q in shares)
always = sum(q == 1 for q in shares)
both = len(shares) - never - always
print(f"(c) MCS: never {never}, always {always}, both {both}")
others = [share(ratings) for ratings in uws]
print(f"    UWS: never {sum(q == 0 for q in others)}")

any_five = [1 - missed(q, 5) for q in others]
print(f"(d) UWS: at least one of five {sum(any_five) / len(any_five):.1%}")
~~~

~~~text
(a) MCS: the median reaches the line in 17 of 27
(a) UWS: the median reaches the line in 0 of 20
(b) mean share 0.54
    five ratings miss, everyone alike: 2.0%
    five ratings miss, each person's own share: 21.5%
(c) MCS: never 4, always 3, both 20
    UWS: never 13
(d) UWS: at least one of five 18.1%
~~~

**(a)** The median reaches the line in 17 of the 27 people in MCS and in none of the 20 in UWS. Taking the experts' diagnosis as right, no false alarm is left, where 5.9% of the single ratings were one.
The misses stay: 10 of the 27 people in MCS, 37%, are still under the line, against 43.2% of the single ratings.

**(b)** The mean share is 0.54. If everyone in MCS had that share, five ratings would all miss only 2.0% of the time. With each person's own share it is 21.5%. The formula is the same; what fails is
the condition that people are alike.

**(c)** In MCS, 4 people never reach the line, 3 always do, and 20 do both. The 4 who never reach it are where the formula with one share goes most wrong: with a share of 0, five
ratings miss every time. In UWS, 13 of the 20 never reach it.

**(d)** 18.1%, against 5.9% of single ratings. More chances find more signs, and more false alarms too.

**(e)**

1. **Fits the evidence.** By (a), no person in UWS has a median that reaches the line, and the misses go only from 43.2% to 37%.
2. **Too strong.** "A person who never reached the line may not be conscious" fits. Of the 17 people who never reach it, 4 are in MCS: they showed the experts signs of awareness.
3. **Too strong.** "The nurse may be wrong" fits. The diagnosis is itself what was seen at a bedside, and a bedside can miss awareness, as
   [the concept page](l26_concept_brain_injury_awareness.qmd#c3-hidden) shows.
</details>
<!-- #endregion -->

## Summary

- In the skull model, the reserve hides a growing volume. Once it is used up, each further 10 mL doubles the pressure. The room made by an operation moves the limit by its own size.
- In the examination model, "eyes open, no response" can come from a person who is aware: one asked only for a hand who can move only the eyes, or one who can move neither.
- An answer in the scanner says much and a silence says little: a suspicion of 50% became 88.4% after an answer and 39.5% after a silence, with patients as the control group.
- In 692 real ratings, people were not alike. Five ratings of a person in MCS would all miss 21.5% of the time, not the 2.0% of the formula with one share for everyone.
- Next, Lesson 27: what consciousness is, and the theories about it.
