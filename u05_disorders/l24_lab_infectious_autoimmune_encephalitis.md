---
title: "Lab: Infectious and Autoimmune Encephalitis: Cells That Die, Receptors That Return"
unit: "V"
lesson: 24
type: lab
tags: [encephalitis, herpes-simplex, nmda-receptor, likelihood-ratio, lyme, zenodo]
difficulty: introductory
duration: "60 mins"
---

# Lab: Infectious and Autoimmune Encephalitis: Cells That Die, Receptors That Return

**Goal:** count what a day of delay costs when a virus spreads; follow receptors that antibodies take away and that come back; find what a negative test
says on day two; and then read the real table of 303 people who had a positive blood test. This lab goes with the concept page
[Infectious and Autoimmune Encephalitis: Cells That Die, Receptors That Return](l24_concept_infectious_autoimmune_encephalitis.qmd), which has the
sources of what is said there about people and diseases.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. The worked runs and question (a) of Steps 1, 2 and 3 go with the class; the rest is for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u05_disorders/l24_lab_infectious_autoimmune_encephalitis.ipynb)

## Setup

- **What is real here.** Steps 1 and 2 are invented models: we chose their numbers. Step 3 uses counts that three studies published. The table of
  Exercise 1, which Exercise 2 uses again, is real.
- **One cell downloads.** The given cell of Exercise 1, in *Your Turn*, downloads a table of 61 kB. Colab has everything that this lab imports.
- **What this lab is not.** Nothing here diagnoses anyone or says how to treat anyone. Sudden confusion, a first seizure or a sudden change of behavior
  needs a hospital at once.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of
[Lesson 3](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-people). **Fits the evidence:** the claim says no more than the evidence
shows. **Too strong:** the evidence supports a weaker version of the claim itself, with the same subject and direction, and a smaller size, a narrower
condition or a "can". **Not supported:** the evidence goes against it, or there is none, and no such version is left. If a claim is too strong,
rewrite it so that it fits.

The next cell has the imports, and the first days of the spread of [the concept page](l24_concept_infectious_autoimmune_encephalitis.qmd#c2-spread). In
this invented model, a virus has killed 1 percent of the cells of a region on day 0, and the loss doubles every day.

```python
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

start, times = 1.0, 2.0
print("percent of the cells lost, days 0 to 3:",
      start, start * times, start * times ** 2, start * times ** 3)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
percent of the cells lost, days 0 to 3: 1.0 2.0 4.0 8.0
~~~
</details>

The cell multiplies by 2 once for each day that passes. After three days the loss is still 8 percent.
<!-- #endregion -->

## Step 1: The day the treatment starts

In the model, the loss is multiplied by the same number every day until the treatment starts on day $d$: $L = L_0 m^d$, at most 100. The treatment
stops the spread, and it brings no cell back. The function `lost` gives $L$ in percent. Its `start` is $L_0$, its `times` is $m$, and `min` keeps the
result at 100 or under. The run compares two people who differ only in the day the treatment starts.

```python
def lost(day, start=1.0, times=2.0):
    """The percent of the cells lost if the treatment starts on that day."""
    return min(100.0, start * times ** day)

for day in (3, 5):
    print(f"treated on day {day}: {lost(day):.0f} lost, {100 - lost(day):.0f} left")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
treated on day 3: 8 lost, 92 left
treated on day 5: 32 lost, 68 left
~~~
</details>

The same virus, two days later: 24 points more are lost. In the model, what is left on the day of the treatment is what the person keeps.
<!-- #endregion -->

**(a)** Predict, then run `lost(4)`. How much is left, and what would one more day cost?

```python
# (a) Predict first. Then uncomment and run.
# print(lost(4), 100 - lost(4))
# print(lost(5) - lost(4))
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
print(lost(4), 100 - lost(4))
print(lost(5) - lost(4))
~~~

~~~text
16.0 84.0
16.0
~~~

On day 4, 16 percent is lost and 84 percent is left. One more day costs 16 points: with a loss that doubles, the next day takes as much as was lost up to
then, as long as the loss stays under 100.
</details>
<!-- #endregion -->

**(b)** A slower virus: complete the line with the daily growth, to one decimal, at which five days cost about as much as three days cost in the worked
run, 8 percent.

**(c)** Back to the first virus. On which day are no cells left?

**(d)** Judge: "Two days of delay cost the same whenever they come." Compare days 1 to 3 with days 4 to 6.

```python
# (b) Complete the blank, then uncomment.
# print(f"{lost(5, times=____):.1f}")

# (c) Complete the days to try, then uncomment.
# for day in (____, ____, ____):
#     print(day, lost(day))

# (d) Complete the days, then uncomment.
# print(lost(3) - lost(1), lost(____) - lost(____))
```

<!-- #region -->
<details><summary>Solution of (b), (c) and (d)</summary>

~~~python
print(f"{lost(5, times=1.5):.1f}")
for day in (6, 7, 8):
    print(day, lost(day))
print(lost(3) - lost(1), lost(6) - lost(4))
~~~

~~~text
7.6
6 64.0
7 100.0
8 100.0
6.0 48.0
~~~

**(b)** 1.5, which gives 7.6 percent. With 1.4 the loss is 5.4 percent, and with 1.6 it is 10.5 percent.

**(c)** Day 7. The doubled number would be 128, more than all the cells, so the function stops at 100.

**(d)** **Not supported.** From day 1 to day 3 the delay costs 6 points, and from day 4 to day 6 it costs 48. Only the factor is the same: in both
cases the loss is multiplied by four.
</details>
<!-- #endregion -->

## Step 2: Receptors that come and go

Now no cell dies. In the second invented model, a cell puts new receptors on its surface every day, 20 percent of the usual number, and takes back a
share of those that are there, 0.2. Antibodies take away a further share, $x$. The number **settles** where as many receptors come as go, at
$R^{*} = \frac{p}{k + x}$ ([the concept page](l24_concept_infectious_autoimmune_encephalitis.qmd#c3-balance)). Three functions:

- `settled` gives that number for a share $x$;
- `follow` starts from `r` receptors and gives a list, one number for each day;
- `show` prints such a list.

The run starts from the usual number, 100, with antibodies that take a share of 0.3. Then it takes the antibodies away.

```python
NEW, OUT = 20, 0.2  # each day: receptors put in, share the cell takes back

def settled(x=0.0):
    """The number at which as many come as go; x is the antibodies' share."""
    return NEW / (OUT + x)

def follow(r, x=0.0, days=3):
    """The receptors on the surface, day by day, from r on day 0."""
    numbers = [r]
    for day in range(days):
        r = r + NEW - (OUT + x) * r
        numbers.append(r)
    return numbers

def show(numbers):
    """Print the numbers with one decimal."""
    print(" ".join(f"{r:.1f}" for r in numbers))

show(follow(100, x=0.3))
print(f"settles at {settled(0.3):.1f}; then the antibodies are gone:")
show(follow(settled(0.3)))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
100.0 70.0 55.0 47.5
settles at 40.0; then the antibodies are gone:
40.0 52.0 61.6 69.3
~~~
</details>

The first day takes 50 receptors away and puts 20 in, so 70 are left. With these antibodies, each day leaves half of the distance to 40. Without them the
number climbs back toward 100, and each day leaves 0.8 of the distance: the fall is quicker than the return. Compare Step 1, where nothing comes back.
<!-- #endregion -->

**(a)** Now there are twice as many antibodies: `x=0.6`. The worked run's antibodies left 40. Is half as much left? Predict, then run.

```python
# (a) Predict first. Then uncomment and run.
# show(follow(100, x=0.6))
# print(settled(0.6))
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
show(follow(100, x=0.6))
print(f"{settled(0.6):.1f}")
~~~

~~~text
100.0 40.0 28.0 25.6
25.0
~~~

The number settles at 25, more than half of 40. The antibodies' share doubled, and the cell's own share did not: together they went from 0.5 to 0.8, which
is less than twice as much.
</details>
<!-- #endregion -->

**(b)** Complete the line with the antibodies' share, to one decimal, that leaves half of the receptors.

**(c)** The antibodies are gone, and the cell starts from 40. Which day is the first with more than 80?

**(d)** Judge: "Halve the antibodies and the receptors double."

```python
# (b) Complete the blank, then uncomment.
# print(f"{settled(____):.1f}")

# (c) Uncomment and count the days. The first number is day 0.
# show(follow(40, days=10))

# (d) Complete with the share of (a) and with half of it, then uncomment.
# print(f"{settled(____):.1f} {settled(____):.1f}")
```

<!-- #region -->
<details><summary>Solution of (b), (c) and (d)</summary>

~~~python
print(f"{settled(0.2):.1f}")
show(follow(40, days=10))
print(f"{settled(0.6):.1f} {settled(0.3):.1f}")
~~~

~~~text
50.0
40.0 52.0 61.6 69.3 75.4 80.3 84.3 87.4 89.9 91.9 93.6
25.0 40.0
~~~

**(b)** 0.2, as large a share as the cell's own. Then twice as much is taken away as without antibodies, and half of the receptors are left.

**(c)** Day 5, with 80.3. Day 4 has 75.4.

**(d)** **Too strong.** What fits: "Halve the antibodies and the receptors rise, to less than twice as many." The cell's own share stays. Here they go
from 25 to 40.
</details>
<!-- #endregion -->

## Step 3: A negative on day two

A person is suspected of herpes simplex encephalitis, and the test for the virus in the spinal fluid is negative. What is the probability now? The
counts are published ones, and their sources are on [the concept page](l24_concept_infectious_autoimmune_encephalitis.qmd#c4-early):

- **The suspicion.** Of 208 patients who were presumed to have the disease and had a biopsy, 69 had it.
- **A test taken as late.** The study gives no day for its samples; this lesson takes them as late ones. The test missed 1 of 54 people with the
  disease, and it was negative in 44 of 47 others.
- **An early test.** In children with the disease, 8 of 33 samples taken before day 3 were negative. All of that study's children had the
  disease, so for the others `early` uses the same 44 of 47.

The **ratio** of a negative is the share of the ill whom the test misses, divided by the share of the others in whom it is negative. As in
[Lesson 4](../u01_foundations/l04_concept_neural_coding_evidence.qmd#c1-bayes), `after` turns the probability into odds, multiplies them by the ratio, and
turns them back.

```python
def after(p, ratio):
    """The probability after a result with that ratio, through the odds."""
    odds = p / (1 - p) * ratio
    return odds / (1 + odds)

suspected = 69 / 208           # presumed to have it, and had it
late = (1 / 54) / (44 / 47)    # missed among the ill / negative in the others
early = (8 / 33) / (44 / 47)   # the same, samples before day 3

print(f"suspected {suspected:.1%}")
print(f"after a late negative {after(suspected, late):.1%}, ratio {late:.2f}")
print(f"after an early negative {after(suspected, early):.1%}, ratio {early:.2f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
suspected 33.2%
after a late negative 1.0%, ratio 0.02
after an early negative 11.4%, ratio 0.26
~~~
</details>

The same word, "negative", and the same suspicion: a late test leaves 1.0%, and an early one leaves 11.4%, because the early test misses more of the ill.
The numbers mix three studies, and one of them had only children, so take them as a rough size.
<!-- #endregion -->

**(a)** And after a positive? Its ratio is the share of the ill who test positive, 53 of 54, divided by the share of the others who test positive, 3 of 47.
Predict, then run.

```python
# (a) Predict first. Then uncomment and run.
# positive = (53 / 54) / (3 / 47)
# print(f"{after(suspected, positive):.1%}, ratio {positive:.2f}")
```

<!-- #region -->
<details><summary>Solution of (a)</summary>

~~~python
positive = (53 / 54) / (3 / 47)
print(f"{after(suspected, positive):.1%}, ratio {positive:.2f}")
~~~

~~~text
88.4%, ratio 15.38
~~~

A positive takes the suspicion from 33.2% to 88.4%. It is strong evidence and no certainty, because the test was also positive in 3 of the 47 others.
</details>
<!-- #endregion -->

The [line of treatment](l24_concept_infectious_autoimmune_encephalitis.qmd#c4-line) of the concept page is 2%: with its invented costs, treating pays, on
average, while the probability of the disease is over that line.

**(b)** Complete the line with the largest suspicion, to two decimals, at which an early negative leaves the probability at 2% or less.

**(c)** An early negative, and then a late one. Run the line. What does it assume about the two tests?

**(d)** Judge: "The test was negative, so stop the medicine." The test was done on day two.

```python
# (b) Complete the blank, then uncomment.
# print(f"{after(____, early):.1%}")

# (c) Uncomment and run.
# print(f"{after(after(suspected, early), late):.1%}")
```

<!-- #region -->
<details><summary>Solution of (b), (c) and (d)</summary>

~~~python
for p in (0.07, 0.08):
    print(f"suspicion {p}: {after(p, early):.1%}")
print(f"after both {after(after(suspected, early), late):.1%}")
~~~

~~~text
suspicion 0.07: 1.9%
suspicion 0.08: 2.2%
after both 0.3%
~~~

**(b)** 0.07, a weak suspicion. An early negative is enough only when the disease was improbable before the test.

**(c)** 0.3%, under the line. Multiplying the two ratios assumes that the second test is new evidence, as in
[Lesson 4](../u01_foundations/l04_concept_neural_coding_evidence.qmd#c1-copies): a person whom the first test missed must be no more likely than another
ill person to be missed by the second.

**(d)** **Not supported.** After a negative on day two the probability is 11.4%, over the line of 2%. In the model, that says: go on with the medicine and
test again.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: Three hundred and three people

The table is [LNB](https://doi.org/10.5281/zenodo.17732813) (Ionica, Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), and
[Briciu and others (2026)](https://doi.org/10.3390/microorganisms14020264) describe it. The 303 people were sent to one centre in Romania because they had
neurological symptoms and positive blood tests for antibodies against the germ of Lyme disease. The question was whether they had **Lyme
neuroborreliosis**, that disease in the nervous system.

- **A positive blood test** here is two tests in a row, a screening one (ELISA) and a confirming one (Western blot). They look for two kinds of
  antibodies, IgM and IgG, and a borderline result counts.
- **The groups** are the centre's: 88 people, 29%, are "definite or possible", and 215 are "excluded". We take the first group as the people with
  the disease.

The next cell is given: run it, and do not stop at how it reads the spreadsheet. It keeps seven columns, with no age, sex or home, and makes:

- `people`, a list with a dictionary for each person. In a sign, `1` is yes and `0` is no. In `igg` and `igg again`, the IgG of the two blood
  tests, `0/1` is borderline;
- `share(sign, group)`, which counts the people of a group who have a sign, and those who have a record of it. Here a *sign* is a symptom, such as
  headache, or a finding, such as more white cells in the spinal fluid. The group `1` is "definite or possible", and `0` is "excluded";
- `igg(p)`, which says whether both blood tests found IgG in the person `p`.

```python
URL = ("https://zenodo.org/api/records/17732813/files/"
       "Supplementary%20material.xlsx/content")
path = Path("/tmp/lyme_303.xlsx")
if not path.exists():
    urllib.request.urlretrieve(URL, path)
KEEP = {"E": "lyme", "G": "cells", "M": "igg", "O": "igg again",
        "R": "headache", "U": "memory", "AA": "mental state"}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
with zipfile.ZipFile(path) as book:
    shared = ET.fromstring(book.read("xl/sharedStrings.xml"))
    sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
words = ["".join(t.text or "" for t in item.iter(NS + "t")) for item in shared]
people = []
for row in sheet.iter(NS + "row"):
    person = {}
    for cell in row:
        column = cell.get("r").rstrip("0123456789")
        value = cell.find(NS + "v")
        if column in KEEP and value is not None:
            text = value.text
            if cell.get("t") == "s":
                text = words[int(text)]
            person[KEEP[column]] = text
    people.append(person)
people = people[1:]  # the first row holds the titles
GROUPS = {"1": "definite or possible", "0": "excluded"}

def share(sign, group):
    """How many of the group have the sign, and how many have a record of it."""
    known = [p.get(sign) for p in people if p["lyme"] == group]
    known = [v for v in known if v in ("0", "1")]
    return known.count("1"), len(known)

def igg(p):
    """Did both blood tests find IgG? A borderline result, 0/1, counts."""
    return all(p.get(test) in ("1", "0/1") for test in ("igg", "igg again"))

for group in GROUPS:
    some, known = share("headache", group)
    print(f"{GROUPS[group]:20s} headache {some} of {known}, {some / known:.0%}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
definite or possible headache 38 of 85, 45%
excluded             headache 90 of 208, 43%
~~~
</details>

Each percent is of the people with a record: in the first group, 85 of the 88. Headache is about as frequent in the two groups. As a clue for this
disease, among these people, it says almost nothing.
<!-- #endregion -->

**(a)** Use `share` for "memory" (trouble with memory) and for "mental state" (a changed mental state). Give the percent in both
groups, and the ratio of each symptom, computed from the counts.

**(b)** All these people had a positive blood test. What does it say of one of them?

**(c)** Count the people with `igg(p)` in each group, and divide by the whole group. What is the ratio? With `after` of Step 3, what is the probability of the
disease for a person with IgG in both tests?

**(d)** Judge each claim:

1. "A positive blood test means that Lyme disease causes this person's trouble."
2. "A failing memory points to Lyme neuroborreliosis."
3. "Of people with a positive blood test, 71% do not have Lyme neuroborreliosis."

**Hint:** `[p for p in people if p["lyme"] == "1"]` is the list of the first group. The probability before the test of (c) is the first group's share of all.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for sign in ("memory", "mental state"):
    some1, known1 = share(sign, "1")
    some0, known0 = share(sign, "0")
    ratio = (some1 / known1) / (some0 / known0)
    print(f"{sign}: {some1} of {known1}, {some1 / known1:.0%};",
          f"{some0} of {known0}, {some0 / known0:.0%}; ratio {ratio:.2f}")

ill = [p for p in people if p["lyme"] == "1"]
others = [p for p in people if p["lyme"] == "0"]
g1 = len([p for p in ill if igg(p)])
g0 = len([p for p in others if igg(p)])
ratio = (g1 / len(ill)) / (g0 / len(others))
before = len(ill) / len(people)
print(f"IgG: {g1} of {len(ill)}, {g0} of {len(others)}; ratio {ratio:.2f}")
print(f"before {before:.0%}, with IgG {after(before, ratio):.1%}")
~~~

~~~text
memory: 9 of 85, 11%; 19 of 208, 9%; ratio 1.16
mental state: 8 of 85, 9%; 18 of 208, 9%; ratio 1.09
IgG: 60 of 88, 66 of 215; ratio 2.22
before 29%, with IgG 47.6%
~~~

**(a)** Memory: 11% and 9%, a ratio of 1.16. Mental state: 9% and 9%, a ratio of 1.09. Both are close to 1, so they say almost nothing.

**(b)** By itself, at most that the body has probably met the germ, now or years ago, or something like it
([the concept page](l24_concept_infectious_autoimmune_encephalitis.qmd#c4-blood) has the sources). It does not move this person's probability away from the
first group's share, 29%, because everyone in the table has a positive test: it brought them all here.

**(c)** 60 and 66 people, a ratio of 2.22. With IgG in both tests the probability goes from 29% to 47.6%. So IgG is about twice as frequent with the
disease, and still fewer than half of the people who have it have the disease. One excluded person has no result in `igg`, and `igg(p)` does not count that person
as having IgG.

**(d)**

1. **Too strong.** What fits: "Lyme disease can cause the trouble of a person with a positive blood test." In this table fewer than a third of them have the
   disease.
2. **Not supported.** In this table trouble with memory is about as frequent in the excluded people: 9%, against 11%.
3. **Too strong.** What fits: "Of the people who were sent to this centre with neurological symptoms and a positive blood test, 71% do not have it." Healthy
   people can have these antibodies too, and they are not in this table.
</details>
<!-- #endregion -->

### Exercise 2: A sign that made the groups

Use the table of Exercise 1 again. In it, 29% have the disease.

**(a)** Use `share` for "cells": more white cells than usual in the spinal fluid. Give the percent in both groups, and the ratio.

**(b)** The centre's definition of the disease ([its study](https://doi.org/10.3390/microorganisms14020264)) has three criteria: neurological symptoms with
no other obvious cause, more white cells in the spinal fluid, and antibodies against the germ made there. All three made a definite case, and two of the
three a possible one. Antibodies found in the fluid whose origin could not be computed also counted as possible. What does this do to the ratio of (a)? And
to the ratio of `igg` in Exercise 1?

**(c)** Count, in each group, the people with IgG in neither blood test, and divide by the whole group. What is the ratio, and the probability of the
disease after it? These people had positive blood tests all the same: what made them positive?

**(d)** Judge each claim:

1. "White cells in the fluid are twice as frequent with the disease, so they prove it."
2. "In this table, a person without IgG in the blood is less likely to have the disease than the others."

**Hint:** `igg` has `all(...)` over the two tests. For "in neither", write `not any(...)` over the same two.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
some1, known1 = share("cells", "1")
some0, known0 = share("cells", "0")
ratio = (some1 / known1) / (some0 / known0)
print(f"cells: {some1} of {known1}, {some1 / known1:.0%};",
      f"{some0} of {known0}, {some0 / known0:.0%}; ratio {ratio:.2f}")

def no_igg(p):
    """Did neither blood test find IgG?"""
    return not any(p.get(test) in ("1", "0/1") for test in ("igg", "igg again"))

ill = [p for p in people if p["lyme"] == "1"]
others = [p for p in people if p["lyme"] == "0"]
n1 = len([p for p in ill if no_igg(p)])
n0 = len([p for p in others if no_igg(p)])
ratio = (n1 / len(ill)) / (n0 / len(others))
before = len(ill) / len(people)
print(f"no IgG: {n1} of {len(ill)}, {n0} of {len(others)}; ratio {ratio:.2f}")
print(f"before {before:.0%}, without IgG {after(before, ratio):.1%}")
~~~

~~~text
cells: 26 of 84, 31%; 33 of 210, 16%; ratio 1.97
no IgG: 12 of 88, 102 of 215; ratio 0.29
before 29%, without IgG 10.5%
~~~

**(a)** 31% and 16%, a ratio of 1.97.

**(b)** The ratio of (a) is **circular evidence** ([the concept page](l24_concept_infectious_autoimmune_encephalitis.qmd#c4-blood)): the white cells helped to
form the first group, so part of the difference comes from the definition. The IgG in the blood is not one of the three criteria, so its ratio is
not circular in this way.

**(c)** 12 and 102 people, a ratio of 0.29, and a probability of 10.5%. IgM made their tests positive: all 114 had it in both tests. (The lab does not read
those columns; the full table has them.) The excluded person with no result in `igg` has IgG in `igg again`, and so is not counted here.

**(d)**

1. **Not supported.** This ratio cannot show it, because the cells helped to form the groups that it compares.
2. **Fits the evidence.** The probability is 10.5% without IgG in either test, under the 29% of all. The claim speaks of this table, and says no more.
</details>
<!-- #endregion -->

## Summary

- In the spread model a day costs more the later it comes: two days cost 6 points early and 48 later. What is lost stays lost.
- In the balance model the receptors settle where as many come as go, at 40 with the worked run's antibodies and at 25 with twice as
  many. Once the antibodies are gone, the receptors come back.
- A negative test counts by its ratio. From the same suspicion, a late negative left 1.0% and an early one 11.4%, over the line of 2%.
- In the real table, everyone had a positive blood test and 29% had the disease. Trouble with memory was about as frequent in both groups. IgG raised the
  probability to 47.6%, and its absence lowered it to 10.5%.
- A sign that helped to form the groups cannot show that the groups differ.
- Unit VI is next: sleep, consciousness and intervention.
