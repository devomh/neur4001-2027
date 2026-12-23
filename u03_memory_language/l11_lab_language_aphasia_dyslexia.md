---
title: "Lab: Language, Aphasia and Dyslexia: What Was Lost, and What Is Hard to Learn"
unit: "III"
lesson: 11
type: lab
tags: [language, aphasia, alexia, dyslexia, network, severity, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Language, Aphasia and Dyslexia: What Was Lost, and What Is Hard to Learn

**Goal:** break a small network of language and see which tasks fail, take words out of a model that reads aloud, test the same children
twice, and compare a child with others who read as well. This lab goes with the concept page
[Language, Aphasia and Dyslexia: What Was Lost, and What Is Hard to Learn](l11_concept_language_aphasia_dyslexia.qmd), which has the
sources of what is said there about real people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Step 1 go with the class; Steps 2 and 3 and the two exercises of *Your Turn* are for later. Where a question says "predict", write your answer down before you run.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u03_memory_language/l11_lab_language_aphasia_dyslexia.ipynb)

## Setup

- **One download.** Exercise 1 of *Your Turn* downloads a table of 8 kB. Nothing else is downloaded, and Colab has NumPy.
- **The people in this lab are invented,** except in Exercise 1, whose table is of real people without their names. The network is invented too, and so
  are the numbers of the models.
- **Two words.** Here **alexia** is acquired, a loss of reading, and **dyslexia** is developmental, a difficulty in learning to read.
  Many papers write "dyslexia" for both.

**The verdicts.** Some questions ask you to judge a claim. The verdicts are those of Lesson 3. **Fits the evidence:** the claim says no
more than the evidence shows. **Too strong:** a weaker version of the same claim fits the evidence. **Not supported:** the evidence goes
against it, or is no evidence for it, and no such version is left. If a claim is too strong, rewrite it so that it fits.

The next cell has the imports, and computes one **slope**: the time that each letter adds when a person reads a word. An invented person
with pure alexia takes 1500 ms to read a word of 3 letters, and 3500 ms to read a word of 7.

```python
import urllib.request
from pathlib import Path

import numpy as np

print("a slope of", (3500 - 1500) / (7 - 3), "ms for each letter")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
a slope of 500.0 ms for each letter
~~~
</details>

Four more letters cost 2000 ms, so each one adds half a second. The slope says how much a letter costs, not why. [Section 3 of the
concept page](l11_concept_language_aphasia_dyslexia.qmd#c3-length) compares this person with a healthy reader.
<!-- #endregion -->

## Step 1: Break a network of three places

The network has three **places**, `hear`, `meaning` and `say`, and three **links**: hear to meaning, meaning to say, and hear to say. A
**way** is a list of the places and links that a task goes through. A task **works** if one of its ways has no broken part; if none is
left, the task is **lost**. The cell has four tasks:

- **Understand a word:** from `hear` to `meaning`.
- **Name a picture:** from `meaning` to `say`. The picture reaches `meaning` by sight.
- **Repeat a word:** from `hear` straight to `say`, or round by `meaning`. It has two ways.
- **Repeat an invented word,** such as *jint*: only from `hear` straight to `say`, since the word has no meaning.

`damage` breaks the parts that you name and tries the four tasks. The code writes a link with a hyphen, as in `"hear-say"`. The last
line breaks that link. Before you run it, predict: which tasks are lost?

```python
WAYS = {
    "understand a word": [["hear", "hear-meaning", "meaning"]],
    "name a picture": [["meaning", "meaning-say", "say"]],
    "repeat a word": [["hear", "hear-say", "say"],
                      ["hear", "hear-meaning", "meaning", "meaning-say", "say"]],
    "repeat an invented word": [["hear", "hear-say", "say"]]}

def works(task, broken):
    """A task works if one of its ways has no broken part."""
    return any(not any(part in broken for part in way) for way in WAYS[task])

def damage(*broken):
    """Break these places and links, and try the four tasks."""
    print("broken:", ", ".join(broken))
    for task in WAYS:
        print(f"  {task:23} {'works' if works(task, broken) else 'lost'}")

damage("hear-say")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
broken: hear-say
  understand a word       works
  name a picture          works
  repeat a word           works
  repeat an invented word lost
~~~
</details>

Only the invented word is lost. A real word still goes round, from `hear` to `meaning` and from there to `say`. An invented word has no
such second way. So a test that uses real words only would miss this damage. [Section 1 of the concept
page](l11_concept_language_aphasia_dyslexia.qmd#c1-network) works out other damages by hand, and says where this network is wrong about
people.
<!-- #endregion -->

**Your part.** For each damage, predict the four results first. Then complete the lines, remove the `#` and run.

**(a)** Break the link from `meaning` to `say`. Which tasks are lost?

**(b)** Break the place `hear`. Which tasks still work?

**(c)** Now leave every place intact. Which two links, cut together, give the pattern of (b)?

**(d)** Judge: "A person who repeats words has the link from `hear` to `say` intact."

```python
# Complete the blanks, then remove the #:
# damage("____")             # (a)
# damage("____")             # (b)
# damage("____", "____")     # (c)
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
damage("meaning-say")
damage("hear")
damage("hear-meaning", "hear-say")
~~~

~~~text
broken: meaning-say
  understand a word       works
  name a picture          lost
  repeat a word           works
  repeat an invented word works
broken: hear
  understand a word       lost
  name a picture          works
  repeat a word           lost
  repeat an invented word lost
broken: hear-meaning, hear-say
  understand a word       lost
  name a picture          works
  repeat a word           lost
  repeat an invented word lost
~~~

**(a)** Naming is lost, and the rest works. A word that is heard can still be repeated, straight from `hear` to `say`.

**(b)** Only naming works. It is the only task here that does not begin at `hear`.

**(c)** The links from `hear` to `meaning` and from `hear` to `say`: the four results are the same as in (b). These are the two links
that leave `hear`. So the results do not say whether the place or its two links are broken.

**(d)** Too strong. A version that fits: "At least one of the two ways from `hear` to `say` works." With that link cut, a word still goes
round by `meaning`, as in the worked run. To test the link, ask the person to repeat an invented word: in this network, that task needs
it.
</details>
<!-- #endregion -->

## Step 2: Two routes, ten words

This model reads a printed word aloud in one of two ways:

- **The store** holds whole known words, each with its sound. If the word is still in the store, the model says that sound.
- **The rules** turn letters into sounds. If the word is not in the store, the model uses the most usual sound of its ending. Without
  the rules, it gives no answer.

A word is **regular** if the rules give its right sound, as in *mint*, and **irregular** if they do not, as in *pint*. The ten words of
the cell are of five kinds: common or rare, regular or irregular, and **invented** words, which are in no store. The sounds are written
in letters: the first letter, a hyphen, and the ending as it sounds.

Each word has a number, from 0 to 9, for how firmly it is stored. The numbers are invented. `harm=5` takes out of the store the words of
firmness 5 or less. In the last line only the store is harmed, and the rules are intact. Before you run it, predict: which words are
read wrong, and what does the model say for them?

```python
RULES = {"ave": "ayv", "int": "int", "eak": "eek", "oot": "oot", "asp": "asp"}
STORE = {  # word: (kind, how firmly it is stored, its sound)
    "save": ("common regular", 9, "s-ayv"), "weak": ("common regular", 9, "w-eek"),
    "tint": ("rare regular", 3, "t-int"), "gasp": ("rare regular", 3, "g-asp"),
    "have": ("common irregular", 9, "h-av"),
    "foot": ("common irregular", 9, "f-uht"),
    "pint": ("rare irregular", 3, "p-ynt"), "wasp": ("rare irregular", 3, "w-osp"),
    "jint": ("invented", 0, "j-int"), "dasp": ("invented", 0, "d-asp")}

def read(word, harm=0, rules=True):
    """The sound given to a word: from the store, or by the rules, or none."""
    kind, firm, sound = STORE[word]
    if firm > harm:                      # still in the store
        return sound
    return word[0] + "-" + RULES[word[1:]] if rules else "no answer"

def reader(**change):
    """Read every word, and mark the ones that are not read right."""
    for word, (kind, firm, sound) in STORE.items():
        said = read(word, **change)
        mark = "" if said == sound else "wrong"
        print(f"{word}  {kind:16} {said:9} {mark}".rstrip())

reader(harm=5)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
save  common regular   s-ayv
weak  common regular   w-eek
tint  rare regular     t-int
gasp  rare regular     g-asp
have  common irregular h-av
foot  common irregular f-uht
pint  rare irregular   p-int     wrong
wasp  rare irregular   w-asp     wrong
jint  invented         j-int
dasp  invented         d-asp
~~~
</details>

The four rare words are out of the store, and only the two irregular ones are wrong. The model reads all four by the rules, and for
*tint* and *gasp* the rules give the right sound. For *pint* and *wasp* they give a regular one: *pint* comes out as if it rhymed with
*mint*. So the error is not a random one: it is what the rules say. [Section 3 of the concept
page](l11_concept_language_aphasia_dyslexia.qmd#c3-routes) has the names of the alexias that look like this.
<!-- #endregion -->

**Your part.** For each run of (a), (b) and (c), predict first: how many words are wrong, and of which kinds? Then complete the lines,
remove the `#` and run.

**(a)** The whole store is intact and the rules are lost: `rules=False`.

**(b)** The whole store is lost and the rules are intact: `harm=9`.

**(c)** The words of firmness 5 or less are lost, and the rules too.

**(d)** Compare the worked run with (a). Which kinds of words are right in both? What can each of these kinds say about the route that
was used?

```python
# Complete the blanks, then remove the #:
# reader(rules=____)             # (a)
# reader(harm=____)              # (b)
# reader(harm=____, rules=____)  # (c)
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
print("(a)")
reader(rules=False)
print("(b)")
reader(harm=9)
print("(c)")
reader(harm=5, rules=False)
~~~

~~~text
(a)
save  common regular   s-ayv
weak  common regular   w-eek
tint  rare regular     t-int
gasp  rare regular     g-asp
have  common irregular h-av
foot  common irregular f-uht
pint  rare irregular   p-ynt
wasp  rare irregular   w-osp
jint  invented         no answer wrong
dasp  invented         no answer wrong
(b)
save  common regular   s-ayv
weak  common regular   w-eek
tint  rare regular     t-int
gasp  rare regular     g-asp
have  common irregular h-ayv     wrong
foot  common irregular f-oot     wrong
pint  rare irregular   p-int     wrong
wasp  rare irregular   w-asp     wrong
jint  invented         j-int
dasp  invented         d-asp
(c)
save  common regular   s-ayv
weak  common regular   w-eek
tint  rare regular     no answer wrong
gasp  rare regular     no answer wrong
have  common irregular h-av
foot  common irregular f-uht
pint  rare irregular   no answer wrong
wasp  rare irregular   no answer wrong
jint  invented         no answer wrong
dasp  invented         no answer wrong
~~~

**(a)** 2 words are wrong, the invented ones. They get no answer: they are in no store, and the rules are lost.

**(b)** 4 words are wrong, the irregular ones, common and rare. All ten are read by the rules, so each irregular word gets a regular
sound.

**(c)** 6 words are wrong: all but the common ones. The rare words have left the store, the invented ones were never in it, and without
the rules none of them gets an answer.

**(d)** The regular words, common and rare, and the common irregular ones are right in both.

- **The regular words say nothing about the route:** either one reads them right. In the worked run *tint* is read by the
  rules, and in (a) from the store.
- **The common irregular words say that the store still holds them:** the rules would give them another sound, as in (b).
</details>
<!-- #endregion -->

## Step 3: The same children, tested twice

Reading ability seems to have no gap, so a **line** decides who is counted as having dyslexia ([section 4 of the concept
page](l11_concept_language_aphasia_dyslexia.qmd#c4-line)). What happens to the children under a line when they are tested again?

`two_tests` makes 100,000 invented children and tests each one twice. Nothing happens to them in between: no teaching, no growth. The
scores are in SDs from the mean of all the children, so 0 is the mean. The function takes two numbers:

- `agree`: the correlation of the two tests. At 1 the second test puts the children in the same order as the first; at 0 the two are
  unrelated. Below 1, chance has a part in each score.
- `line`: a child whose score is lower than this is **under the line**.

The last line takes a line at $-1.5$ SDs and two tests that agree well. Before you run it, predict: of the children under the line in the
first test, what share is under it again?

```python
def two_tests(agree, line, n=100000):
    """Two tests of the same children, in SDs; nothing happens in between."""
    rng = np.random.default_rng(11)
    first = rng.normal(size=n)
    second = agree * first + np.sqrt(1 - agree**2) * rng.normal(size=n)
    under = first < line
    again = second[under]
    print(f"agree {agree}, line {line}: {100 * np.mean(under):.1f}% under the line")
    print(f"  of these, under it again: {100 * np.mean(again < line):.0f}%")
    print(f"  their mean: {first[under].mean():.2f}, then {again.mean():.2f}")

two_tests(agree=0.9, line=-1.5)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
agree 0.9, line -1.5: 6.8% under the line
  of these, under it again: 66%
  their mean: -1.94, then -1.74
~~~
</details>

About a third of the children who were under the line are not under it in the second test, although nothing was done and the tests
agree well. A low first score is in part bad luck, and the bad luck need not come twice. So the mean of these children also moves up, toward
the mean of all, 0.
<!-- #endregion -->

**Your part.** Complete the lines, remove the `#` and run.

**(a)** Keep `agree=0.9` and move the line to $-1$. What share of the children is under it? Of these, what share is under it again?

**(b)** Go back to the line at $-1.5$, now with `agree=0.5`. Of the children under it, what share is under it again? How far does their
mean move?

**(c)** In a published study, of 25 children counted as having dyslexia in grade 1, 7 were counted again in grade 3 ([section 4 of the
concept page](l11_concept_language_aphasia_dyslexia.qmd#c4-line)). Is the result with `agree=0.9` and the line at $-1.5$ closer to that
share, or the result of (b)? Does that show why those children changed?

**(d)** Judge, for the children of (b): "Their mean rose by half, so they were helped."

```python
# Complete the blanks, then remove the #:
# two_tests(agree=____, line=____)     # (a)
# two_tests(agree=____, line=____)     # (b)
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
two_tests(agree=0.9, line=-1)
two_tests(agree=0.5, line=-1.5)
~~~

~~~text
agree 0.9, line -1: 16.0% under the line
  of these, under it again: 73%
  their mean: -1.53, then -1.38
agree 0.5, line -1.5: 6.8% under the line
  of these, under it again: 27%
  their mean: -1.94, then -0.97
~~~

**(a)** 16.0% of the children are under the line, and 73% of these are under it again.

**(b)** 27% of the 6.8% are under it again. Their mean goes from $-1.94$ to $-0.97$ SDs: half of the way to the mean of all.

**(c)** The result of (b): 7 of 25 is 28%, and (b) gives 27%, against 66% in the worked run. It does not show why. Two years passed
between the two grades, and teaching, growth and chance all move a score. In the model only chance does.

**(d)** Not supported. Here nothing was done, and the mean rose. To see whether some teaching helps, compare with children who were as low
at first and did not get it.
</details>
<!-- #endregion -->

## Your Turn

Two exercises, for after the class. Each one starts with a cell that is given.

### Exercise 1: Does the type tell how severe?

The data are real. The [Aphasia Recovery Cohort](https://doi.org/10.18112/openneuro.ds004884.v1.0.2), version 1.0.2, is shared by Gibson
and others (2024) under the license CC0, and described in [their article](https://doi.org/10.1038/s41597-024-03819-7). It has 245 people who
were studied after a stroke on the left side of the brain. The cell downloads the table of the people and prints the names of its columns.
You need three of them:

- `wab_type`: the type of aphasia that a test of language, the Western Aphasia Battery, gave. The value `None` means that the test
  gave no type of aphasia.
- `wab_aq`: the **severity score** of the same test, from 0 to 100. It is *higher* when the aphasia is *milder*.
- `wab_days`: the days from the stroke to the test. Of the 244 people with a value in `wab_type`, 197 were tested a year or more after the
  stroke.

`scores` gives the severity scores of the people of one type, from low to high. The last lines print how many people have two of the
types, with their lowest and highest score.

```python
URL = ("https://raw.githubusercontent.com/OpenNeuroDatasets/ds004884/"
       "1.0.2/participants.tsv")
path = Path("/tmp/arc_participants.tsv")
if not path.exists():
    urllib.request.urlretrieve(URL, path)
rows = [line.split("\t") for line in path.read_text().splitlines()]
print(rows[0])
people = [(row[6], float(row[5])) for row in rows[1:] if row[6] != "n/a"]
print(len(rows) - 1, "people,", len(people), "of them with a value in wab_type")

def scores(kind):
    """The severity scores of the people with this type, from low to high."""
    return sorted(score for t, score in people if t == kind)

for kind in ["Broca", "Conduction"]:
    s = scores(kind)
    print(f"{kind:10} {len(s):3} people, from {s[0]} to {s[-1]}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
['participant_id', 'sex', 'age_at_stroke', 'race', 'wab_days', 'wab_aq', 'wab_type']
245 people, 244 of them with a value in wab_type
Broca       86 people, from 5.7 to 77.4
Conduction  26 people, from 39.8 to 89.2
~~~
</details>

Both ranges are wide, and they overlap: a person with a score of 60 could have either type.
<!-- #endregion -->

**(a)** Print the same line for `"Global"`, `"Wernicke"`, `"TranscorticalMotor"`, `"Anomic"` and `"None"`. Nobody here has the other two
types of the [concept page's table](l11_concept_language_aphasia_dyslexia.qmd#c2-types). Which of the seven values has the most people?

**(b)** How many people score from 60 to under 70, and of which types?

**(c)** Name two types whose ranges do not overlap.

**(d)** On this test a score of 93.8 or more counts as normal language. How many people with the type `Anomic` have such a score? How many
with `None` do not? What does that say about types and lines?

**(e)** Judge each claim: (1) "The type tells how severe the aphasia is." (2) "Broca's is the most common aphasia after a stroke."

**Hint for (b):** `people` is a list of pairs, a type and a score.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c), (d) and (e)</summary>

~~~python
for kind in ["Global", "Wernicke", "TranscorticalMotor", "Anomic", "None"]:
    s = scores(kind)
    print(f"{kind:18} {len(s):3} people, from {s[0]} to {s[-1]}")

between = [kind for kind, score in people if 60 <= score < 70]
print("from 60 to under 70:", len(between), "people")
for kind in ["Conduction", "Broca", "Wernicke", "Anomic"]:
    print(f"  {kind:10} {sum(k == kind for k in between):2}")

print("Anomic, 93.8 or more:", [s for s in scores("Anomic") if s >= 93.8])
print("None, under 93.8:    ", [s for s in scores("None") if s < 93.8])
~~~

~~~text
Global              16 people, from 5.0 to 31.3
Wernicke             7 people, from 19.8 to 69.2
TranscorticalMotor   4 people, from 51.6 to 78.2
Anomic              68 people, from 68.7 to 97.0
None                37 people, from 93.3 to 100.0
from 60 to under 70: 23 people
  Conduction 11
  Broca      10
  Wernicke    1
  Anomic      1
Anomic, 93.8 or more: [94.4, 94.6, 97.0]
None, under 93.8:     [93.3]
~~~

**(a)** The lines are above. Broca has the most people: 86.

**(b)** 23 people, of four types: 11 with conduction aphasia, 10 with Broca's, 1 with Wernicke's and 1 with anomic aphasia.

**(c)** For example global and conduction: the highest score with global aphasia is 31.3, and the lowest with conduction aphasia is 39.8.

**(d)** 3 people with the type `Anomic` have a normal score, and 1 person with `None` does not: 93.3. The type comes from one set of cuts,
and "normal" from another, so near a line the two can disagree. [An earlier
study](https://doi.org/10.4103/0976-3147.193531) also met the first case, in three people.

**(e)** (1) Too strong. A version that fits: "Global aphasia is severe and anomic aphasia mild here, and most scores lie in the ranges of
several types." (2) Too strong. A version that fits: "Broca's is the most common type in this cohort, of people who took part in studies,
197 of the 244 a year or more after the stroke." Who is tested matters, and when. In [a study in
Copenhagen](https://doi.org/10.1159/000073896), of people with aphasia after a first stroke, global aphasia was the most common at
first, and anomic aphasia a year later.
</details>
<!-- #endregion -->

### Exercise 2: Two worlds with the same gap

A child reads less well than others of the same age, and has less skill with the sounds of words. Is the second the cause of the first?
The cell has two invented worlds. In both, **reading feeds the sounds**: who reads more gains more skill with them. They differ in what
holds the child back:

- **World A:** the sounds also feed reading. The child starts with less skill with sounds: `start=2`, where the others have 4.
- **World B:** the sounds do not feed reading: `use=0`. The child starts like the others and is taught the same, but gains less
  reading each year for another reason. `teach` is how much reading a year of that teaching gives: `teach=1` for the child, where the
  others have 2.

`grow` gives the reading and the sounds after some years of school. `three` prints both for the child, after 5 years; for others of
the **same age**; and for the **same reading**, younger children of the same world at the age when they read as well as the child. The
last lines run world A.

```python
def grow(years, start=4, use=0.4, teach=0, extra=0):
    """Reading, and skill with sounds, after some years of school."""
    reading = 0
    for step in range(round(10 * years)):
        sounds = start + extra + reading / 2       # reading feeds the sounds
        reading += (teach + use * sounds) / 10     # do the sounds feed reading?
    return reading, start + extra + reading / 2

def three(child, others, years=5):
    """A child, one of the same age, and a younger one who reads the same."""
    own = grow(years, **child)
    ages = [step / 10 for step in range(1, 10 * years + 1)]
    same = min(ages, key=lambda y: abs(grow(y, **others)[0] - own[0]))
    for who, (reading, sounds) in [("the child", own),
                                   ("same age", grow(years, **others)),
                                   ("same reading", grow(same, **others))]:
        print(f"{who:12} reading {reading:4.1f}, sounds {sounds:4.1f}")

print("world A")
three(dict(start=2), dict(start=4))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
world A
the child    reading  6.8, sounds  5.4
same age     reading 13.5, sounds 10.8
same reading reading  6.8, sounds  7.4
~~~
</details>

The child has less skill with sounds than others of the same age. The child also has less than the younger ones who read as well.
<!-- #endregion -->

**(a)** Run world B: complete `three(dict(use=0, teach=____), dict(use=0, teach=____))`, the child first and then the others.

**(b)** In each world, compute the child's gap in sounds against the same age, and against the same reading. Which of the two gaps tells
the worlds apart?

**(c)** Now train the sounds: `extra=1` adds 1 to the child's skill with sounds from the start. In each world, run `grow(5, ...)` for the
child without the training and with it. In which world does reading rise?

**(d)** Judge each claim: (1) "The child has less skill with sounds than others of the same age, so that is why reading is hard." (2) "A
gap against the same reading proves that the sounds are the cause."

**Hint for (c):** in world A, with the training, the call is `grow(5, start=2, extra=1)`. It returns two numbers, and reading is the first.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Answers to (a), (b), (c) and (d)</summary>

~~~python
print("world B")
three(dict(use=0, teach=1), dict(use=0, teach=2))

print("reading of the child, without and with the training")
for name, child in [("A", dict(start=2)), ("B", dict(use=0, teach=1))]:
    before, after = grow(5, **child)[0], grow(5, extra=1, **child)[0]
    print(f"  world {name}: {before:4.1f}, {after:4.1f}")
~~~

~~~text
world B
the child    reading  5.0, sounds  6.5
same age     reading 10.0, sounds  9.0
same reading reading  5.0, sounds  6.5
reading of the child, without and with the training
  world A:  6.8, 10.1
  world B:  5.0,  5.0
~~~

**(a)** The child has `teach=1`, and the others `teach=2`.

**(b)** Each gap is the child's sounds minus the other group's:

| World | Against the same age | Against the same reading |
|---|---|---|
| A | $-5.4$ | $-2$ |
| B | $-2.5$ | $0$ |

The gap against the same reading tells them apart. In world B it is 0: there, all of the gap against the same age comes from having read
less.

**(c)** In world A reading rises, from 6.8 to 10.1. In world B it stays at 5: the training raises the sounds, but there they do not feed
reading.

**(d)** (1) Not supported. Both worlds have that gap, and in world B the sounds are not why reading is hard. (2) Too strong. A version
that fits: "Having read less does not explain it alone." A third world, where something else lowers both the sounds at the start and the
reading gained each year, has this gap too. That is why (c) matters: train the skill, and see whether reading rises. [Section 4 of the
concept page](l11_concept_language_aphasia_dyslexia.qmd#c4-match) has the published gaps.
</details>
<!-- #endregion -->

## Summary

- A task works if one of its ways has no broken part, so a cut link can stay hidden when a task has a second way. The same results can
  come from more than one damage.
- In the model of two routes, irregular words test the store, and invented words test the rules. Regular words do not
  say which route was used.
- When chance has a part in the scores, children picked because they were under a line do better, on average, in a second test, even if
  nothing was done.
- The type of an aphasia does not settle how severe it is: in the cohort, most scores lie in the ranges of several types.
- A gap against children of the same age can come from having read less. Children who read as well are the second comparison.
- To practice by hand, go to the [exercise page](l11_exercises_language_aphasia_dyslexia.qmd). Lesson 12 goes on to neurodevelopment.
