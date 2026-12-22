---
title: "Lab: Visual Pathways and Constructed Perception: From Light to a Best Guess"
unit: "II"
lesson: 5
type: lab
tags: [vision, receptive field, visual pathway, orientation, Bayesian observer, pareidolia, numpy]
difficulty: introductory
duration: "60 mins"
---

# Lab: Visual Pathways and Constructed Perception: From Light to a Best Guess

**Goal:** build toy cells that compare, cut the wiring from the eyes to the cortex and read the loss, and test when a best
guess beats a bare measurement. This lab goes with the concept page
[Visual Pathways and Constructed Perception: From Light to a Best Guess](l05_concept_visual_pathways_perception.qmd),
which has the sources of what is said here about real eyes and brains.

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: each one uses what the cells above it made. Setup and Steps 1 and 3 go with the class; Steps 2, 4 and 5 and the two exercises of *Your Turn* are for later. Where a question says "before you run", write your answer down first.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u02_perception/l05_lab_visual_pathways_perception.ipynb)

## Setup

The lab builds small models of seeing: cells that compare a point with its neighbors, the wiring from two eyes to the cortex,
an observer that guesses a speed, and a detector of faces. The cells, the rows of light, the speeds and the detector are
**invented**. Light is in arbitrary units.

- **There is nothing to install or download.** The lab uses NumPy, Matplotlib and scikit-learn, which Colab has.
- **Two photographs come with scikit-learn:** [`china.jpg`](https://www.flickr.com/photos/danielbuechele/6061409035/) and
  [`flower.jpg`](https://www.flickr.com/photos/vultilion/6056698931/), both under the license Creative Commons
  Attribution 2.0.

The next cell loads the first one and takes the mean of its red, green and blue, so that each point has one number, its light.

```python
import itertools

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)     # mean of red, green, blue
print("rows and columns:", photo.shape)
print("darkest and lightest:", photo.min(), photo.max())
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
rows and columns: (427, 640)
darkest and lightest: 0.0 255.0
~~~
</details>

`photo` is a table of 427 rows and 640 columns. Its light goes from 0, black, to 255, white.
<!-- #endregion -->

## Step 1: More than around?

Suppose a cell does not report the light at its point, but how much it differs from the light around it
([section 1 of the concept page](l05_concept_visual_pathways_perception.qmd#c1-compare)). Our toy cell answers with the light
at its point minus the mean of its two neighbors. The two points at a row's ends lack a neighbor, so they get no answer.

The next cell tries three rows: a step from 20 to 60, and the same gray patch, of light 40, on a dark ground and on a bright
one.

```python
STEP = [20, 20, 20, 60, 60, 60]

def compare(light):
    """Each point minus the mean of its two neighbors; none at the ends."""
    light = np.array(light, dtype=float)
    return light[1:-1] - (light[:-2] + light[2:]) / 2

print("a step:         ", compare(STEP))
print("gray, on dark:  ", compare([20, 20, 40, 40, 40, 20, 20]))
print("gray, on bright:", compare([60, 60, 40, 40, 40, 60, 60]))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
a step:          [  0. -20.  20.   0.]
gray, on dark:   [-10.  10.   0.  10. -10.]
gray, on bright: [ 10. -10.   0. -10.  10.]
~~~
</details>

In the step, the cells inside the even parts answer 0. The two at the edge do not: $-20$ on its dark side, 20 on its bright
side. The gray patch has light 40 in both rows, yet the cells at its two ends answer 10 on the dark ground and $-10$ on the
bright one. They tell how the patch differs from its ground, not how much light it has.
<!-- #endregion -->

**(a) Before you run:** a lamp adds 100 to every point of the step. What changes in the answers? Then check.

**(b)** Now a slow ramp, a row of light $10, 20, 30, 40$. What are the answers? What does the cell miss?

**(c)** Another lamp doubles every light of the step. What are the answers?

```python
# Complete the blanks, then uncomment the lines.
# print("100 more:", compare([x + ____ for x in STEP]))
# print("a ramp:  ", compare(____))
# print("doubled: ", compare([____ for x in STEP]))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
print("100 more:", compare([x + 100 for x in STEP]))
print("a ramp:  ", compare([10, 20, 30, 40]))
print("doubled: ", compare([2 * x for x in STEP]))
~~~

~~~text
100 more: [  0. -20.  20.   0.]
a ramp:   [0. 0.]
doubled:  [  0. -40.  40.   0.]
~~~

**(a)** Nothing changes. The lamp adds 100 to a point and 100 to the mean of its neighbors, so the difference stays the same.

**(b)** The answers are $0, 0$. Along the row the light grows fourfold, and nothing is reported, since each point is the mean
of its neighbors. The cell misses a change that is slow and steady.

**(c)** They double: $0, -40, 40, 0$. The edge stays where it is.
</details>
<!-- #endregion -->

## Step 2: A photograph, compared

The same comparison works on a photograph. There a point has four neighbors: above, below, left and right. `answers` takes
each point minus the mean of those four, for all points at once, by moving the whole table one row or one column.

The next cell prints the **spread** (the standard deviation) of the light and of the answers, and the share of answers whose
size is under 5. Then it draws the photograph beside its answers.

```python
def answers(image):
    """Each point minus the mean of its four neighbors; none at the border."""
    around = (image[:-2, 1:-1] + image[2:, 1:-1]
              + image[1:-1, :-2] + image[1:-1, 2:]) / 4
    return image[1:-1, 1:-1] - around

a = answers(photo)
print("spread of the light:  ", round(photo.std(), 1))
print("spread of the answers:", round(a.std(), 1))
print("share under 5:        ", round((np.abs(a) < 5).mean(), 2))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].imshow(photo, cmap="gray")
axes[0].set_title("the light")
axes[1].imshow(a, cmap="gray", vmin=-50, vmax=50)
axes[1].set_title("the answers: gray is 0")
axes[0].set_axis_off()
axes[1].set_axis_off()
plt.show()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
spread of the light:   84.8
spread of the answers: 18.5
share under 5:         0.58
~~~
</details>

**Reading the figure.** On the left, a tower with tiled roofs stands among trees, before a lake and a pale sky. On the right,
the sky is gray all over, and so is most of the lake: there the answers are near 0. The roofs, the railings and the leaves show
up as fine light and dark lines: that is where a point differs from its neighbors.

The answers spread much less than the light, 18.5 against 84.8, and 0.58 of them are smaller than 5 in size.
<!-- #endregion -->

**(a) Before you run:** shuffle the points of the photograph, so that each value of the light lands at a random place. Will the
answers spread less than the light, as before? Then print both spreads and the share under 5.

**(b)** Compute the correlation between each point and its right neighbor, before and after the shuffle. What makes comparing
worth it?

In the code, `photo.ravel()` puts all the points in one long row, `rng.permutation` shuffles them, and `reshape` makes a table
of them again. `np.corrcoef` gives a small table of correlations; the one we want is at `[0, 1]`.

```python
# Complete the blanks, then uncomment the lines.
# rng = np.random.default_rng(1)
# shuffled = rng.permutation(photo.ravel()).reshape(photo.shape)
# b = answers(____)
# print("spread of the light:  ", round(shuffled.std(), 1))
# print("spread of the answers:", round(____, 1))
# print("share under 5:        ", round((np.abs(b) < 5).mean(), 2))
# for name, image in [("photograph", photo), ("shuffled", shuffled)]:
#     here, right = image[:, :-1], image[:, ____]
#     r = np.corrcoef(here.ravel(), right.ravel())[0, 1]
#     print(f"{name:10} size of the correlation {abs(r):.2f}")
```

<!-- #region -->
<details><summary>Answers to (a) and (b)</summary>

~~~python
rng = np.random.default_rng(1)
shuffled = rng.permutation(photo.ravel()).reshape(photo.shape)
b = answers(shuffled)
print("spread of the light:  ", round(shuffled.std(), 1))
print("spread of the answers:", round(b.std(), 1))
print("share under 5:        ", round((np.abs(b) < 5).mean(), 2))
for name, image in [("photograph", photo), ("shuffled", shuffled)]:
    here, right = image[:, :-1], image[:, 1:]
    r = np.corrcoef(here.ravel(), right.ravel())[0, 1]
    print(f"{name:10} size of the correlation {abs(r):.2f}")
~~~

~~~text
spread of the light:   84.8
spread of the answers: 95.1
share under 5:         0.03
photograph size of the correlation 0.95
shuffled   size of the correlation 0.00
~~~

**(a)** No. The answers now spread more than the light, 95.1 against 84.8, and only 0.03 of them are under 5; in the photograph
it was 18.5, and 0.58 under 5. The shuffle keeps every value of the light, so the light's own spread is the same.

**(b)** The correlation is 0.95 in the photograph and 0.00 after the shuffle. In the photograph neighbors are alike, so the
difference is small and says what is new at that point. After the shuffle the neighbors tell nothing about the point, and
taking away their mean only adds more spread.
</details>
<!-- #endregion -->

## Step 3: Cut the wiring

Now the way from the eyes to the cortex ([section 2 of the concept page](l05_concept_visual_pathways_perception.qmd#c2-path)). We
follow eight signals: two eyes, two halves of the field, and in each half an upper and a lower part. The field is always as the
person sees it: its left half is to the person's left. `itertools.product` writes the eight combinations.

- `route` lists the places that one signal passes.
- `lost` lists the signals that some cuts stop: those with a cut place on their way.
- `chart` draws both eyes' fields, with `#` for a quarter that is lost and `.` for one that is seen.

It is a simplified model: a real lesion is seldom a whole place. The cell cuts the left optic tract. Before you
run it, which half will be lost, and in which eyes?

```python
SIDES = ["left", "right"]
# a signal: eye, side of the field, height in it
SIGNALS = list(itertools.product(SIDES, SIDES, ["upper", "lower"]))

def route(eye, side, height):
    """The places that one signal passes, from the eye to V1."""
    half = "right" if side == "left" else "left"           # the opposite hemisphere
    up = height == "upper"
    lobe, bank = ("temporal", "lower") if up else ("parietal", "upper")
    crossing = ["chiasm crossing"] if eye == side else []  # the outer half
    return ([f"{eye} optic nerve"] + crossing
            + [f"{half} optic tract", f"{half} geniculate",
               f"{half} {lobe} radiation", f"{half} {bank} bank of V1"])

PLACES = sorted({place for s in SIGNALS for place in route(*s)})

def lost(*cuts):
    """The signals that these cuts stop."""
    return [s for s in SIGNALS if any(place in cuts for place in route(*s))]

def chart(*cuts):
    """Both eyes' fields as the person sees them: # is lost, . is seen."""
    gone = lost(*cuts)
    print("cut:", ", ".join(cuts))
    for height in ["upper", "lower"]:
        rows = ["".join("#" if (eye, side, height) in gone else "."
                        for side in SIDES) for eye in SIDES]
        print(f"   {height}   left eye {rows[0]}   right eye {rows[1]}")

chart("left optic tract")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
cut: left optic tract
   upper   left eye .#   right eye .#
   lower   left eye .#   right eye .#
~~~
</details>

In each pair of marks, the first is the left half of that eye's field and the second is the right half. Both eyes lose the
right half, upper and lower. The left tract carries the right half of the field, from the two eyes: the signals from the left
eye's right half stay on their side, and those from the right eye's right half have crossed at the chiasm.
<!-- #endregion -->

**(a) Before you run,** draw the chart of a cut at `"right temporal radiation"`. Then check.

**(b)** Someone loses the upper right quarter in both eyes. Go through `PLACES`, the list of all the places, and print each
place whose cut gives exactly that loss.

**(c)** Compare what is lost with cuts at both `"left lower bank of V1"` and `"left upper bank of V1"` with what is lost with a
cut at `"left optic tract"`. What can the field alone not tell?

```python
# Complete the blanks, then uncomment the lines.
# chart("right temporal radiation")
#
# loss = [("left", ____, ____), ("right", ____, ____)]   # eye, side, height
# for place in PLACES:
#     if lost(place) == ____:
#         print("fits:", place)
#
# banks = lost("left lower bank of V1", "left upper bank of V1")
# print("the same signals:", banks == lost(____))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
chart("right temporal radiation")

loss = [("left", "right", "upper"), ("right", "right", "upper")]
for place in PLACES:
    if lost(place) == loss:
        print("fits:", place)

banks = lost("left lower bank of V1", "left upper bank of V1")
print("the same signals:", banks == lost("left optic tract"))
~~~

~~~text
cut: right temporal radiation
   upper   left eye #.   right eye #.
   lower   left eye ..   right eye ..
fits: left lower bank of V1
fits: left temporal radiation
the same signals: True
~~~

**(a)** The upper left quarter is lost in both eyes. The right hemisphere has the left half of the field, and the temporal
radiation carries its upper part.

**(b)** Two places fit: the left temporal radiation and the left lower bank of V1. The upper part of the field passes both, one
after the other, so this loss alone does not say which of them is damaged.

**(c)** They stop the same signals. A half lost in both eyes, the same half, says "after the chiasm", not how far after it.
</details>
<!-- #endregion -->

## Step 4: A cell for a line

Many cells of V1 answer best to a line or an edge of one orientation at one spot
([section 2 of the concept page](l05_concept_visual_pathways_perception.qmd#c2-lines)). A toy cell can do it with weights, like the
unit of Lesson 4: multiply the light at each point by a weight and add. A sum below 0 becomes 0.

Our cell looks at a patch of 3 by 3 points. `UPRIGHT` has the weights $-1, 2, -1$ in each row, and `LEVEL` is the same table
turned, with `.T`. The next cell gives both of them five patches.

```python
UPRIGHT = np.array([[-1, 2, -1]] * 3)
LEVEL = UPRIGHT.T

def answer(weights, patch):
    """The weighted sum of the light, or 0 if it is negative."""
    return max(0, (weights * patch).sum())

line = np.array([[0, 1, 0]] * 3)
edge = np.array([[0, 1, 1]] * 3)
patches = {"upright line": line, "level line": line.T,
           "even light": np.ones((3, 3)),
           "upright edge": edge, "line, light 1/2": line / 2}
for name, patch in patches.items():
    print(f"{name:16} upright cell {answer(UPRIGHT, patch):4.1f}"
          f"   level cell {answer(LEVEL, patch):4.1f}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
upright line     upright cell  6.0   level cell  0.0
level line       upright cell  0.0   level cell  6.0
even light       upright cell  0.0   level cell  0.0
upright edge     upright cell  3.0   level cell  0.0
line, light 1/2  upright cell  3.0   level cell  0.0
~~~
</details>

Each cell answers 6 to the line of its own orientation and 0 to the other one. Even light gives 0 in both, since each cell's
weights add up to 0. But look at the last two rows: the upright cell answers 3 to an edge, and also 3 to a line of half the
light. Its answer alone does not say which of the two is there.
<!-- #endregion -->

**(a)** Write the weights of a cell for the diagonal from the upper left to the lower right: 2 on it, and $-1$ elsewhere.
**Before you run,** what will it answer to that diagonal, `np.eye(3)`, and to the upright line?

**(b)** `UPRIGHT` gives the edge and the line of light 1/2 the same answer. Try a third cell, with weights $-1, 0, 1$ in each
row, on both.

```python
# Complete the blanks, then uncomment the lines.
# DIAGONAL = np.array([[2, -1, -1], [____], [____]])
# print(f"diagonal cell, diagonal line:  {answer(DIAGONAL, np.eye(3)):.1f}")
# print(f"diagonal cell, upright line:   {answer(DIAGONAL, line):.1f}")
# THIRD = np.array([[____]] * 3)
# print(f"third cell, upright edge:      {answer(THIRD, edge):.1f}")
# print(f"third cell, line of light 1/2: {answer(THIRD, line / 2):.1f}")
```

<!-- #region -->
<details><summary>Answers to (a) and (b)</summary>

~~~python
DIAGONAL = np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]])
print(f"diagonal cell, diagonal line:  {answer(DIAGONAL, np.eye(3)):.1f}")
print(f"diagonal cell, upright line:   {answer(DIAGONAL, line):.1f}")
THIRD = np.array([[-1, 0, 1]] * 3)
print(f"third cell, upright edge:      {answer(THIRD, edge):.1f}")
print(f"third cell, line of light 1/2: {answer(THIRD, line / 2):.1f}")
~~~

~~~text
diagonal cell, diagonal line:  6.0
diagonal cell, upright line:   0.0
third cell, upright edge:      3.0
third cell, line of light 1/2: 0.0
~~~

**(a)** 6 to the diagonal: its three points of light all have weight 2. It answers 0 to the upright line, which has one point
on the diagonal and two off it: $2 - 1 - 1 = 0$.

**(b)** 3 to the edge and 0 to the line. The third cell compares the right column with the left one, and in the line those two
have the same light. Two cells together tell what one does not: an answer of 3 from both says "edge", and 3 with 0 says "line".
That holds for these two patches.
</details>
<!-- #endregion -->

## Step 5: When does the best guess win?

Something moves, and an observer measures its speed with some error. What is **usual** can help: here speeds are around 0,
with a standard deviation (SD) of 6 degrees a second, and a negative speed is one to the left. The estimate averages the
measurement and the usual speed, each weighted by $1/\text{SD}^2$
([section 3 of the concept page](l05_concept_visual_pathways_perception.qmd#c3-guess)).

The next cell has two functions:

- `estimate` gives the best guess for one measurement. Its `noise` is the SD of the measurement: 3 in clear air, 6 in haze, 12
  in thick fog.
- `miss` invents 20000 speeds, measures each one with error, and gives two **typical errors**, of the bare measurement and of
  the estimate. A typical error is the root of the mean of the squared errors.

```python
def estimate(measured, noise, usual=0, spread=6):
    """The average of measured and usual, each weighted by 1 / SD**2."""
    w = (1 / noise**2) / (1 / noise**2 + 1 / spread**2)
    return w * measured + (1 - w) * usual

def miss(noise, world=0, n=20000, seed=1):
    """Typical error: the measurement, the estimate; speeds around `world`."""
    rng = np.random.default_rng(seed)
    speed = rng.normal(world, 6, n)
    measured = speed + rng.normal(0, noise, n)
    guess = estimate(measured, noise)                      # it always expects 0
    return [round(float(np.sqrt(np.mean((x - speed)**2))), 1)
            for x in (measured, guess)]

for air, noise in [("clear", 3), ("haze", 6), ("thick fog", 12)]:
    print(f"{air:10} measured 10, estimate {estimate(10, noise):.1f}")
print("typical error, measurement and estimate:", miss(noise=6))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
clear      measured 10, estimate 8.0
haze       measured 10, estimate 5.0
thick fog  measured 10, estimate 2.0
typical error, measurement and estimate: [6.0, 4.2]
~~~
</details>

The same measurement, 10, gives a lower estimate the thicker the air: 8, then 5, then 2. The worse the measurement, the more the
estimate leans to the usual speed, 0. The last line is for haze. Over the 20000 speeds the estimate's typical error is
4.2, against 6.0 for the bare measurement.
<!-- #endregion -->

**(a) Before you run:** in the same world, the measurement now has an SD of 12. Which has the smaller typical error, the
measurement or the estimate? Check with `miss(noise=12)`.

**(b)** On a road the speeds are around 20, with an SD of 6, and the observer still expects 0. Run `miss(noise=6, world=20)`.

**(c)** Judge: "An estimate that leans to what is usual is always better than the bare measurement." Use one of three verdicts,
and rewrite the claim if it is too strong:

- **fits the evidence:** it claims no more than the evidence shows;
- **too strong:** a weaker version of the same claim fits the evidence;
- **not supported:** the evidence goes against it, or is no evidence for it, and no such version is left.

```python
# Complete the blanks, then uncomment the lines.
# print("thick fog, measurement and estimate:", miss(noise=____))
# print("the road, measurement and estimate: ", miss(noise=____, world=____))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

~~~python
print("thick fog, measurement and estimate:", miss(noise=12))
print("the road, measurement and estimate: ", miss(noise=6, world=20))
~~~

~~~text
thick fog, measurement and estimate: [11.9, 5.3]
the road, measurement and estimate:  [6.0, 10.8]
~~~

**(a)** The estimate: its typical error is 5.3, against 11.9 for the measurement. The worse the measurement, the more there is to
gain from knowing what is usual.

**(b)** Now the estimate is the worse one, 10.8 against 6. The observer pulls every measurement halfway to 0, in a world where
speeds are around 20.

**(c)** Too strong. The road goes against "always". A version that fits: "It is better on average in the world its prior comes
from." The prior is what the observer takes as usual before it measures. And "on average" matters: for one single speed, even in
that world, the bare measurement can be the closer one.
</details>
<!-- #endregion -->

## Your Turn

### Exercise 1: Faces in pure noise

A detector looks for faces in 20000 images of 7 by 7 points. The images are pure noise: each point is a random number, and no
image holds a face. The detector has its own drawing of a face, `FACE`. For each image it computes `match`: the light at each
point times the drawing's weight there, added up. It says "face" when the match is above a **criterion**
([section 3 of the concept page](l05_concept_visual_pathways_perception.qmd#c3-faces)). In the code, `.sum(axis=(1, 2))` adds over
the rows and the columns of each image, so it gives one number an image. First run this cell; it needs only Setup.

```python
FACE = [".......",
        ".##.##.",
        ".##.##.",
        ".......",
        "...#...",
        ".#...#.",
        "..###.."]
face = np.array([[c == "#" for c in row] for row in FACE]).astype(float)
face = (face - face.mean()) / np.sqrt(((face - face.mean())**2).sum())

rng = np.random.default_rng(1)
noise = rng.normal(size=(20000, 7, 7))                     # no face was put in
match = (noise * face).sum(axis=(1, 2))                    # how face-like is each
print("best match:", round(match.max(), 1), " mean match:", round(match.mean(), 2))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
best match: 3.9  mean match: 0.01
~~~
</details>

On average the match is about 0, so noise is not face-like. But among 20000 images some match the drawing by chance, and the
best one reaches 3.9.
<!-- #endregion -->

**(a)** With the criterion at 0.4, at 1 and at 2, what share of the images does the detector call faces? How many of those are
hits?

**(b)** Take the first criterion, 0.4. Compute the mean of the images it called faces minus the mean of the others. Print it as 7
rows, with `#` where it is over half its largest value and `.` elsewhere, and print its correlation with `face`. What do you
see, and where does it come from?

**(c)** Judge, with the verdicts of Step 5: "The mean of the images the detector called faces looks like a face, so there were
faces in the noise." And what does this say about someone who sees a face in a cloud?

**Hint:** `said = match > 0.4` marks the images called faces. Then `noise[said].mean(axis=0)` is their mean, point by point, and
`noise[~said]` has the others.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
for criterion in [0.4, 1, 2]:
    print("criterion", criterion, "share called faces:",
          round((match > criterion).mean(), 2))

said = match > 0.4
picture = noise[said].mean(axis=0) - noise[~said].mean(axis=0)
for row in picture > picture.max() / 2:
    print("".join("#" if point else "." for point in row))
r = np.corrcoef(picture.ravel(), face.ravel())[0, 1]
print("correlation with face:", round(r, 3))
~~~

~~~text
criterion 0.4 share called faces: 0.35
criterion 1 share called faces: 0.16
criterion 2 share called faces: 0.02
.......
.##.##.
.##.##.
.......
...#...
.#...#.
..###..
correlation with face: 0.998
~~~

**(a)** Shares of 0.35, 0.16 and 0.02. None of them is a hit: no image holds a face, so all are false alarms. A stricter
criterion makes fewer of them.

**(b)** You see a face: two eyes, a nose and a mouth. It is the detector's own drawing, point for point, and the correlation with
`face` is 0.998. It comes from the choice of images. The detector kept those that by chance were a little like its drawing, and
the mean keeps what they share.

**(c)** Not supported. The noise was made without faces. The mean shows what the observer looks for, not what was in the images. In
a real experiment, too, an image computed from people's answers to noise resembled a face
([section 3 of the concept page](l05_concept_visual_pathways_perception.qmd#c3-faces)).

The face in the cloud can be such a false alarm. Seeing one is a common experience, in healthy people too, and no sign of
illness by itself (the same section has the source).
</details>
<!-- #endregion -->

### Exercise 2: Is it any image?

In Step 2, comparing gave mostly small numbers for one photograph. Does it do so for any image? Run Setup and Step 2 first: you need
`answers`. The second photograph, `flower.jpg`, loads like the first one, with `load_sample_image`.

**(a)** For `flower.jpg`, print the spread of its light and of its answers, and the share of answers under 5 in size.

**(b)** Do the same after shuffling its points, with the seed of Step 2.

**(c)** Judge, with the verdicts of Step 5, and rewrite the claim if it is too strong: "Comparing each point with its neighbors
makes any image cheaper to send." Take "cheaper" to mean that the answers spread less than the light.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
flower = load_sample_image("flower.jpg").mean(axis=2)
rng = np.random.default_rng(1)
mixed = rng.permutation(flower.ravel()).reshape(flower.shape)

for name, image in [("flower", flower), ("shuffled", mixed)]:
    c = answers(image)
    print(name)
    print("  spread of the light:  ", round(image.std(), 1))
    print("  spread of the answers:", round(c.std(), 1))
    print("  share under 5:        ", round((np.abs(c) < 5).mean(), 2))
~~~

~~~text
flower
  spread of the light:   49.6
  spread of the answers: 4.7
  share under 5:         0.92
shuffled
  spread of the light:   49.6
  spread of the answers: 55.4
  share under 5:         0.09
~~~

**(a)** The light spreads by 49.6 and the answers by only 4.7. Of the answers, 0.92 are under 5.

**(b)** The answers spread by 55.4, more than the light, and 0.09 of them are under 5.

**(c)** Too strong. In both photographs the answers spread less than the light. But shuffled points are an image too, and there
the answers spread more than the light. A version that fits: "In these two photographs, where neighbors are alike, the answers spread less than the light and are mostly small."
</details>
<!-- #endregion -->

## Summary

- A cell that compares a point with its neighbors reports edges. It says nothing of a lamp that adds the same light everywhere,
  or of a slow ramp.
- In a photograph neighbors are alike, so most differences are small. In shuffled points they are not.
- Each half of the field goes to the opposite hemisphere. From a cut one can tell the loss; from a loss, only the places where one
  cut would fit.
- One toy line cell can answer the same to two different patches, and a second cell can tell them apart.
- An estimate that leans to what is usual is better on average in the world its prior comes from, and can be worse in another.
- A detector finds "faces" in pure noise, and the mean of what it picks shows its own drawing.
- To practice by hand, go to the [exercise page](l05_exercises_visual_pathways_perception.qmd). Lesson 6 goes on to faces and
  recognition.
