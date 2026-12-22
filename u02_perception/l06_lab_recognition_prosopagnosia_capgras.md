---
title: "Lab: Recognition, Prosopagnosia, and Capgras: Knowing Who, Feeling Who"
unit: "II"
lesson: 6
type: lab
tags: [recognition, faces, prosopagnosia, Capgras delusion, matching, odds, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Recognition, Prosopagnosia, and Capgras: Knowing Who, Feeling Who

**Goal:** build a small memory for faces, damage it in several ways and read what is lost, and compute how probable an impostor
is when a feeling is missing. This lab goes with the concept page
[Recognition, Prosopagnosia, and Capgras: Knowing Who, Feeling Who](l06_concept_recognition_prosopagnosia_capgras.qmd),
which has the sources of what is said here about real people.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: some use what the cells above them made. Setup and Steps 1 and 2 go with the class; Steps 3 to 5 and the two exercises of *Your Turn* are for later. Where a question says "before you run", write your answer down first.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u02_perception/l06_lab_recognition_prosopagnosia_capgras.ipynb)

## Setup

The lab builds a memory for faces and then damages it. The people, their features, the scores and the odds are **invented**. The
faces are rows of numbers: no photograph of a person is used.

- **There is nothing to install or download.** The lab uses NumPy, SciPy and scikit-learn, which Colab has.
- **Two photographs come with scikit-learn:** [`china.jpg`](https://www.flickr.com/photos/danielbuechele/6061409035/) and
  [`flower.jpg`](https://www.flickr.com/photos/vultilion/6056698931/), both under the license Creative Commons
  Attribution 2.0. In Step 4 they give the places to recognize.

The next cell loads both and takes the mean of red, green and blue, so that each point has one number, its light.

```python
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.datasets import load_sample_image

photos = [load_sample_image("china.jpg").mean(axis=2),     # light, 0 to 255
          load_sample_image("flower.jpg").mean(axis=2)]
print("rows and columns:", photos[0].shape, photos[1].shape)
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
rows and columns: (427, 640) (427, 640)
~~~
</details>

Each photograph is now a table of light, with 427 rows and 640 columns.
<!-- #endregion -->

## Step 1: Who is it?

A toy face has six features, in this order: eyes apart, nose long, mouth wide, forehead high, chin round, eyebrows thick. Each one
is $+1$, more than in the average face, or $-1$, less. The **match** of two faces is the number of features that agree minus the
number that differ ([section 1 of the concept page](l06_concept_recognition_prosopagnosia_capgras.qmd#c1-match)).

The next cell stores three known people, Ana, Ben and Cruz. `who` gives the stored face with the best match, if that match reaches
a criterion of 4; if not, it says "nobody". We try two faces: Ana in a new view, with her chin turned from $+$ to $-$, and Dora, a
stranger.

```python
# eyes apart, nose long, mouth wide, forehead high, chin round, eyebrows thick
KNOWN = {"Ana": [1, 1, -1, -1, 1, -1],
         "Ben": [-1, -1, 1, 1, 1, -1],
         "Cruz": [1, 1, 1, 1, -1, 1]}

def match(face, stored):
    """Features that agree minus features that differ."""
    return int(np.dot(face, stored))

def who(face, criterion=4):
    """The best match, if it is good enough."""
    best = max(KNOWN, key=lambda name: match(face, KNOWN[name]))
    return best if match(face, KNOWN[best]) >= criterion else "nobody"

looks = {"Ana, new view": [1, 1, -1, -1, -1, -1], "Dora": [1, 1, 1, -1, 1, 1]}
for name, face in looks.items():
    print(f"{name:14}", [match(face, stored) for stored in KNOWN.values()],
          "->", who(face))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
Ana, new view  [4, -4, 0] -> Ana
Dora           [2, -2, 2] -> nobody
~~~
</details>

The three numbers are the matches with Ana, Ben and Cruz. The new view is not a copy of Ana's stored face, but at 4 it is close
enough. Dora is somewhat like Ana and somewhat like Cruz, 2 with each, and the criterion keeps her a stranger.
<!-- #endregion -->

**(a) Before you run:** take Ben with his mouth and his chin turned, $(-, -, -, +, -, -)$. What is his match with Ben? Who is it,
with the criterion at 4, and at 2? Then check.

**(b)** How many of the six features can change before a known face is missed, with the criterion at 4?

**(c)** Take the opposite of Ana, every feature turned. What is her match with Ana? Is it "nobody"?

```python
# Complete the blanks, then uncomment the lines.
# turned = [-1, -1, ____, 1, ____, -1]
# print("Ben, turned: ", match(turned, KNOWN["Ben"]),
#       who(turned), who(turned, criterion=____))
# opposite = [____ for x in KNOWN["Ana"]]
# print("opposite Ana:", [match(opposite, s) for s in KNOWN.values()],
#       who(opposite))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
turned = [-1, -1, -1, 1, -1, -1]
print("Ben, turned: ", match(turned, KNOWN["Ben"]),
      who(turned), who(turned, criterion=2))
opposite = [-x for x in KNOWN["Ana"]]
print("opposite Ana:", [match(opposite, s) for s in KNOWN.values()],
      who(opposite))
~~~

~~~text
Ben, turned:  2 nobody Ben
opposite Ana: [-6, 2, 2] nobody
~~~

**(a)** Four features agree and two differ, so the match is $4 - 2 = 2$. With the criterion at 4 he is nobody; at 2 he is Ben.

**(b)** One. A face matches itself with 6, and each change costs 2: one feature that agreed now differs. After one change the
match is 4, just enough; after two it is 2.

**(c)** Her match with Ana is $-6$, as far from Ana as a face can be. And `who` says "nobody", since her best match, 2, is under 4.
</details>
<!-- #endregion -->

## Step 2: Cut the road

Now the steps from a face to a person ([section 1 of the concept page](l06_concept_recognition_prosopagnosia_capgras.qmd#c1-steps)).
In the lesson's simplified model a face percept is built and matched in the face store. From the store, one link leads to the
person, that is, the facts and the name, and another to the feeling, the body's response to someone known. The voice store leads
straight to both.

The next cell lists the model's seven places and what each of five abilities needs. "Names" stands for the name and the facts.
`lost` gives the abilities that stop when some places are cut. We cut the person link first.

```python
PLACES = ["face percept", "face store", "person link", "feeling link",
          "person", "feeling", "voice store"]
NEEDS = {
    "tells strangers apart": ["face percept"],
    "names from the face": ["face percept", "face store", "person link", "person"],
    "feeling from the face": ["face percept", "face store", "feeling link",
                              "feeling"],
    "names from the voice": ["voice store", "person"],
    "feeling from the voice": ["voice store", "feeling"]}

def lost(*cuts):
    """The abilities that these cuts stop."""
    return [a for a, places in NEEDS.items() if any(p in cuts for p in places)]

print("person link cut:", lost("person link"))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
person link cut: ['names from the face']
~~~
</details>

In the model, this person sees a known face, has the feeling, and cannot say who it is. The voice still gives the name: the facts
are there, and only the road from the face to them is cut.
<!-- #endregion -->

**(a) Before you run:** what does cutting the `"face store"` cost? And the `"person"`? Then check.

**(b)** Someone has lost the name and the feeling from the voice, and nothing else. Go through `PLACES` and print each place whose
cut alone gives exactly that.

**(c)** Compare `lost("person link", "feeling link")` with `lost("face store")`. What can the abilities alone not tell?

```python
# Complete the blanks, then uncomment the lines.
# print("face store cut:", lost(____))
# print("person cut:", lost(____))
#
# for place in PLACES:
#     if lost(place) == [____, ____]:
#         print("fits:", place)
#
# links = lost("person link", "feeling link")
# print("the same abilities:", links == lost(____))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
print("face store cut:", lost("face store"))
print("person cut:", lost("person"))

for place in PLACES:
    if lost(place) == ["names from the voice", "feeling from the voice"]:
        print("fits:", place)

links = lost("person link", "feeling link")
print("the same abilities:", links == lost("face store"))
~~~

~~~text
face store cut: ['names from the face', 'feeling from the face']
person cut: ['names from the face', 'names from the voice']
fits: voice store
the same abilities: True
~~~

**(a)** Without the face store, the name and the feeling from the face are lost; the voice still gives both. Without the person,
the name is lost from the face and from the voice, and the feeling stays.

**(b)** Of the seven places, one fits: the voice store.

**(c)** The abilities lost are the same. From them alone one cannot tell one damaged store from two damaged links.
</details>
<!-- #endregion -->

## Step 3: One weakened road

Two people with prosopagnosia had large skin responses to faces they had known and could no longer recognize, and not to strangers'
([section 3 of the concept page](l06_concept_recognition_prosopagnosia_capgras.qmd#c3-hidden)). Does that take two routes? Here we
build **one**, and weaken it.

- **The faces:** 40 known and 40 strangers, each with 60 features.
- **The store:** one row of weights for each known face. Damage leaves a share `kept` of the weights and sets the others to 0.
- **The response:** the best match of a face with the store, plus noise of standard deviation 3. This one number does two jobs. From
  54 up the face counts as named, and the response itself stands for the skin's. As in all this lesson's toys, a face that gets no
  name is also called not known.

The next cell gives the responses of a healthy store, with every weight kept.

```python
rng = np.random.default_rng(1)
known = rng.choice([-1, 1], size=(40, 60))                 # 40 faces, 60 features
strangers = rng.choice([-1, 1], size=(40, 60))

def respond(faces, kept, seed=2):
    """Best match of each face when a share `kept` of the weights is left."""
    rng = np.random.default_rng(seed)
    weights = known * (rng.random(known.shape) < kept)
    return (faces @ weights.T).max(axis=1) + rng.normal(0, 3, len(faces))

a, b = respond(known, kept=1), respond(strangers, kept=1)
print("named, from 54 up: known", (a >= 54).sum(), " strangers", (b >= 54).sum())
print("mean response:     known", round(a.mean(), 1),
      " strangers", round(b.mean(), 1))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
named, from 54 up: known 39  strangers 0
mean response:     known 59.6  strangers 15.8
~~~
</details>

A known face matches its own stored row with 60, so its response lies near 60, and the noise takes one of the 40 under 54. A
stranger's best match is far lower. The difference of the two means, $59.6 - 15.8 = 43.8$, is the toy's skin difference.
<!-- #endregion -->

To read a damaged store we need norms, invented like the rest. Healthy people name 39 of the 40 known faces on average, with a
standard deviation of 2; their difference is 44 on average, with a standard deviation of 12. The rule is Lesson 3's
([section 2 of its concept page](../u01_foundations/l03_concept_brain_networks_methods.qmd#c2-norms)): lost at $z \le -2$, preserved
at $z \ge -1$, undecided between them. Recognition is **hidden** when the names are lost and the difference is preserved, and
**absent** when both are lost.

**(a) Before you run:** with `kept=0.8`, about how many of the 40 known faces are named? Is the difference preserved? Then check.

**(b)** Print the names, the difference and both $z$ for kept 1, 0.8, 0.6, 0.4 and 0.2. In which rows is recognition hidden, and in
which absent? Is there a row with the opposite pattern, names preserved and the difference lost?

**(c)** Judge: "The skin tells known faces from strangers and the names are gone, so there are two routes." The verdicts are
Lesson 3's: it **fits the evidence**, it claims no more than the evidence shows; it is **too strong**, a weaker version of the same
claim fits; or it is **not supported**, the evidence goes against it, or is no evidence for it, and no such version is left. If it
is too strong, rewrite it.

```python
# Complete the blanks, then uncomment the lines.
# a, b = respond(known, kept=____), respond(strangers, kept=____)
# print("kept 0.8: named", (a >= 54).sum(),
#       " means", round(a.mean(), 1), round(b.mean(), 1))
#
# print("kept  names  difference  z names  z difference")
# for kept in [1, 0.8, 0.6, 0.4, 0.2]:
#     a, b = respond(known, kept), respond(strangers, kept)
#     names, difference = (a >= 54).sum(), ____
#     z_names = (names - 39) / 2
#     z_difference = (difference - ____) / ____
#     print(f"{kept:4} {names:6} {difference:11.1f}",      # + 0.0: no "-0.0"
#           f"{round(z_names, 1) + 0.0:8.1f} {round(z_difference, 1) + 0.0:13.1f}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
a, b = respond(known, kept=0.8), respond(strangers, kept=0.8)
print("kept 0.8: named", (a >= 54).sum(),
      " means", round(a.mean(), 1), round(b.mean(), 1))

print("kept  names  difference  z names  z difference")
for kept in [1, 0.8, 0.6, 0.4, 0.2]:
    a, b = respond(known, kept), respond(strangers, kept)
    names, difference = (a >= 54).sum(), a.mean() - b.mean()
    z_names = (names - 39) / 2
    z_difference = (difference - 44) / 12
    print(f"{kept:4} {names:6} {difference:11.1f}",      # + 0.0: no "-0.0"
          f"{round(z_names, 1) + 0.0:8.1f} {round(z_difference, 1) + 0.0:13.1f}")
~~~

~~~text
kept 0.8: named 2  means 47.3 14.3
kept  names  difference  z names  z difference
   1     39        43.8      0.0           0.0
 0.8      2        33.0    -18.5          -0.9
 0.6      0        23.3    -19.5          -1.7
 0.4      0        14.0    -19.5          -2.5
 0.2      0         5.1    -19.5          -3.2
~~~

**(a)** Two of the 40. With a fifth of the weights gone, the mean response to known faces falls from 59.6 to 47.3, under the 54 a
name needs. Strangers' mean is 14.3, so the difference is still 33.0, with $z = -0.9$: preserved.

**(b)** Hidden at 0.8. Absent at 0.4 and 0.2. At 0.6 the names are lost and the difference, at $z = -1.7$, is undecided. No row has
the opposite pattern. Absent does not mean that nothing is left: at 0.2 the mean response to known faces is still above
strangers', but the difference is far below healthy people's.

**(c)** Too strong. The row at 0.8 has names lost and the difference preserved, and this model has a single route. A version that
fits: "One weakened route is enough for this pattern." A name needs a strong response, and a difference between the two kinds of
face can survive a weaker one. The opposite pattern does not appear in this model at any of these shares
([section 3 of the concept page](l06_concept_recognition_prosopagnosia_capgras.qmd#c3-routes) says what it would tell us).
</details>
<!-- #endregion -->

## Step 4: Recognize a place in a photograph

Our toy faces came as ready-made features. In an image there is only light, so what should be matched? We store 108 square places cut
from the two photographs, 48 by 48 points each, and ask for each view which stored place matches it best.

- `views` cuts the places, and can move the camera some points to the right.
- `unit` takes the mean light away from each view, and then divides the view by the root of the sum of its squares. Every view then
  has the same length, 1, so a view with strong contrast does not win by its size.
- `found` gives the share of the places whose best match is their own stored one.

The next cell tries the plain match, on the light as it is, and then the match with `unit`: first with nothing moved, then with the
camera moved by 2 points.

```python
SIZE = 48
SPOTS = [(p, r, c) for p in range(2)
         for r in range(40, 341, 60) for c in range(40, 541, 60)]

def views(photos, moved=0):
    """Each place as one row of light, cut `moved` points to the right."""
    return np.array([photos[p][r:r + SIZE, c + moved:c + moved + SIZE].ravel()
                     for p, r, c in SPOTS])

def unit(v):
    """The same rows, with mean 0 and length 1."""
    v = v - v.mean(axis=1, keepdims=True)
    return v / np.sqrt((v**2).sum(axis=1, keepdims=True))

def found(seen, stored):
    """Share of the places whose best match is their own stored one."""
    best = (seen @ stored.T).argmax(axis=1)
    return round(float((best == np.arange(len(stored))).mean()), 2)

stored = views(photos)
print("places:", len(stored))
print("nothing moved, plain match:", found(stored, stored))
print("nothing moved, unit:       ", found(unit(stored), unit(stored)))
print("moved 2 points, unit:      ", found(unit(views(photos, 2)), unit(stored)))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
places: 108
nothing moved, plain match: 0.01
nothing moved, unit:        1.0
moved 2 points, unit:       0.89
~~~
</details>

The plain match finds 0.01 of the places, one of the 108, even though each view is an exact copy of its stored one. With `unit` it
finds them all, and most of them after a small move of the camera.
<!-- #endregion -->

**(a) Before you run:** the camera moves by 8 points to the side, `views(photos, 8)`. What share is still found, with `unit`? And by
16 points? Then check.

**(b)** Blur both the stored and the seen photographs, `[uniform_filter(p, 9) for p in photos]`, which gives each point the mean of
the 9 by 9 points around it, and move by 8 again. Is it better or worse? Why?

**(c)** Why does the plain match almost always fail, even when nothing has moved? Find which stored places win, and compare the
mean light of the first winner with that of the brightest place. (`set(best.tolist())` gives the winners, each one once.)

```python
# Complete the blanks, then uncomment the lines.
# print("moved 8, unit: ", found(unit(views(photos, ____)), unit(stored)))
# print("moved 16, unit:", found(unit(views(photos, ____)), unit(stored)))
#
# soft = [uniform_filter(p, 9) for p in photos]
# print("blurred, moved 8, unit:", found(unit(views(____, 8)), unit(views(____))))
#
# best = (stored @ stored.T).argmax(axis=1)
# light = ____                                           # mean light of each place
# print(____, light[best[0]].round(1), light.max().round(1))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
print("moved 8, unit: ", found(unit(views(photos, 8)), unit(stored)))
print("moved 16, unit:", found(unit(views(photos, 16)), unit(stored)))

soft = [uniform_filter(p, 9) for p in photos]
print("blurred, moved 8, unit:", found(unit(views(soft, 8)), unit(views(soft))))

best = (stored @ stored.T).argmax(axis=1)
light = stored.mean(axis=1)
print(set(best.tolist()), light[best[0]].round(1), light.max().round(1))
~~~

~~~text
moved 8, unit:  0.52
moved 16, unit: 0.23
blurred, moved 8, unit: 0.75
{17} 248.6 248.6
~~~

**(a)** At 8 points, 0.52 of the places; at 16 points, 0.23.

**(b)** Better, 0.75 against 0.52. When the view moves, fine detail no longer lies on itself. Coarse light and dark mostly does, and
the blur leaves the coarse part.

**(c)** One place, number 17, wins every time, and it is the brightest of all, with a mean light of 248.6. The plain match adds up
products of light, so light alone makes that place's sum large, whatever the view shows. `unit` takes this advantage away,
and the advantage of strong contrast too.
</details>
<!-- #endregion -->

## Step 5: How probable is an impostor?

A man looks at his wife's face, knows whose face it is, and the feeling he expects does not come. How probable is an impostor?
([Section 4 of the concept page](l06_concept_recognition_prosopagnosia_capgras.qmd#c4-belief) does this by hand.) All the numbers are
invented.

- **Before he looks,** the odds of an impostor against his real wife are 1 to 10,000, which is generous to the impostor.
- **The evidence:** no feeling comes in 90% of looks at an impostor, and in 1% of looks at the real wife. The ratio is $0.90/0.01 =
  90$.

The next cell multiplies the odds by the ratio and turns them into a probability. Then it does the same with a weakened prior, 1 to
10.

```python
def chance(odds, *ratios):
    """Probability after multiplying the odds before by each ratio."""
    for ratio in ratios:
        odds = odds * ratio
    return odds / (1 + odds)

no_feeling = 0.90 / 0.01                                   # impostor over real wife
print(f"prior in full, 1 to 10,000: {chance(1 / 10000, no_feeling):.4f}")
print(f"prior weakened, 1 to 10:    {chance(1 / 10, no_feeling):.4f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
prior in full, 1 to 10,000: 0.0089
prior weakened, 1 to 10:    0.9000
~~~
</details>

The same missing feeling gives 0.0089 with the prior in full and 0.90 with the weakened one. The evidence is strong in both cases;
what differs is how improbable an impostor was before.
<!-- #endregion -->

**(a) Before you run:** he looks three times, feels nothing three times, and counts each look as new evidence:
`chance(1 / 10000, 90, 90, 90)`. What is the probability? Which rule of Lesson 4 does he break?

**(b)** With the ratio of 90, how rare would impostors have to be, before, for an even chance?

**(c)** She speaks, and her voice brings the feeling. A voice does so in 5% of impostors and in 95% of real wives. Take the look and
the voice as independent. After one look and one voice, with the prior in full, what is the probability?

```python
# Complete the blanks, then uncomment the lines.
# print(f"three looks:           {chance(1 / 10000, 90, 90, 90):.2f}")
# print(f"an even chance:        {chance(1 / ____, no_feeling):.2f}")
# voice = ____ / ____                                      # impostor over real wife
# print(f"one look, one voice:   {chance(1 / 10000, no_feeling, voice):.5f}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
print(f"three looks:           {chance(1 / 10000, 90, 90, 90):.2f}")
print(f"an even chance:        {chance(1 / 90, no_feeling):.2f}")
voice = 0.05 / 0.95                                      # impostor over real wife
print(f"one look, one voice:   {chance(1 / 10000, no_feeling, voice):.5f}")
~~~

~~~text
three looks:           0.99
an even chance:        0.50
one look, one voice:   0.00047
~~~

**(a)** 0.99. But ratios can be multiplied only for independent evidence
([section 1 of Lesson 4's concept page](../u01_foundations/l04_concept_neural_coding_evidence.qmd#c1-copies)). One cause, a feeling
that no longer comes, explains all three looks, so the second and the third add nothing new.

**(b)** 1 to 90. Then the odds after the look are $90/90 = 1$, which is a probability of 0.50.

**(c)** 0.00047. The voice speaks for the real wife, and the probability falls below the 0.0089 that the look gave.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: A new hairstyle

Run Setup and Step 3 first: you need `known`. The 40 known people now also have a hairstyle and clothes, 20 more features. The
next cell is given. `named` damages the store for faces only, adds the match of the face and the match of what is worn, and gives
the share of the people who are named right.

```python
rng = np.random.default_rng(3)
hair = rng.choice([-1, 1], size=(40, 20))                  # hair and clothes, usual
new_hair = rng.choice([-1, 1], size=(40, 20))

def named(kept, worn, seed=2):
    """Share of the known people named right, by face and hair together."""
    rng = np.random.default_rng(seed)
    weights = known * (rng.random(known.shape) < kept)
    total = known @ weights.T + worn @ hair.T + rng.normal(0, 3, (40, 40))
    return round(float((total.argmax(axis=1) == np.arange(40)).mean()), 2)

print("healthy store, usual hair:", named(1, hair))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
healthy store, usual hair: 1.0
~~~
</details>

With a healthy store and the usual hair, all 40 are named right.
<!-- #endregion -->

**(a)** Compute `named(kept, worn)` for a healthy store, `kept` 1, and for a damaged one, `kept` 0.1: with the usual `hair`, with
`new_hair`, and with the hair covered, `np.zeros((40, 20))`. Make the table.

**(b)** Judge, with the verdicts of Step 3: "She greets everyone at the office by name, so her recognition of faces is fine."

**(c)** Which of the three conditions would you put in a test of face recognition, and why?

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
covered = np.zeros((40, 20))
print("kept  usual   new  covered")
for kept in [1, 0.1]:
    usual, new, none = [named(kept, worn) for worn in (hair, new_hair, covered)]
    print(f"{kept:4} {usual:6.2f} {new:5.2f} {none:8.2f}")
~~~

~~~text
kept  usual   new  covered
   1   1.00  1.00     1.00
 0.1   1.00  0.12     0.17
~~~

**(a)** The healthy store names everyone in the three conditions. The damaged one names everyone with the usual hair, and few with
new hair, 0.12, or with the hair covered, 0.17.

**(b)** Not supported. With the usual hair both stores name everyone, so her greetings do not tell a healthy store from a damaged
one. Hair, clothes and place may be doing the work.

**(c)** The hair covered, or new. In this table, only there do the two stores differ. Real people with prosopagnosia also use such cues,
and make mistakes when they change ([section 2 of the concept page](l06_concept_recognition_prosopagnosia_capgras.qmd#c2-proso)).
</details>
<!-- #endregion -->

### Exercise 2: Two changes, or one?

Run Step 5 first: you need `chance` and `no_feeling`. Suppose an observer trusts the prior only in part, and counts it as
`1 / 10000**trust`. With trust 1 it counts in full; with trust 0 it does not count at all, and the odds before are even.

**(a)** With no feeling, a ratio of 90, compute the probability of an impostor for trust 1, 0.8, 0.6, 0.4 and 0.2. From which one on
does the impostor win, that is, pass 0.50?

**(b)** Do the same with the feeling present. It is present in 10% of looks at an impostor and in 99% of looks at the real wife, so
the ratio is $0.10/0.99$.

**(c)** Judge, with the verdicts of Step 3, and rewrite the claim if it is too strong: "The model shows that people with the Capgras
delusion have two damages."

**Hint:** one loop over the trusts can print both columns.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
SOME = 0.10 / 0.99                                       # the feeling is present
print("trust  no feeling  feeling")
for trust in [1, 0.8, 0.6, 0.4, 0.2]:
    prior = 1 / 10000**trust
    print(f"{trust:5} {chance(prior, no_feeling):11.4f} {chance(prior, SOME):9.6f}")
~~~

~~~text
trust  no feeling  feeling
    1      0.0089  0.000010
  0.8      0.0537  0.000064
  0.6      0.2638  0.000402
  0.4      0.6933  0.002531
  0.2      0.9345  0.015757
~~~

**(a)** Rounded: 0.0089, 0.05, 0.26, 0.69 and 0.93. The impostor wins from trust 0.4 down.

**(b)** Rounded: 0.000010, 0.000064, 0.00040, 0.0025 and 0.02. The impostor never wins: a feeling that is present speaks for the
real wife, however little the prior counts.

**(c)** Too strong. A version that fits: "In this model neither change alone gives the belief, at these numbers, and both together
do." The two changes are the missing feeling and the weakened prior. The model measures nobody: its numbers are invented. And Step 5
showed another way to the belief: counting one cause as three looks gave 0.99 with the prior in full.
</details>
<!-- #endregion -->

## Summary

- A face is recognized when its best match with the stored faces reaches a criterion. A lower criterion accepts poorer views.
- From a cut in the model one can tell the loss. From a loss, one store or two links may fit equally well.
- One weakened route gave names lost with the difference preserved. That pattern alone does not show two routes.
- Matching raw light favors the brightest place. Taking the mean light away, giving every view the same length, and
  matching what is coarse helped here.
- A missing feeling makes an impostor more probable, but with the prior in full and one look the real wife stays far more probable.
- Good naming with the usual hair and clothes does not test the face alone.
- To practice by hand, go to the [exercise page](l06_exercises_recognition_prosopagnosia_capgras.qmd). Lesson 7 goes on to
  attention.
