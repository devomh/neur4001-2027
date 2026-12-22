---
title: "Lab: Functional Neuroanatomy: Where a Lesion Is, from What Was Lost"
unit: "I"
lesson: 1
type: lab
tags: [neuroanatomy, brain atlas, anatomical directions, pathways, lesion localization, numpy, matplotlib]
difficulty: introductory
duration: "60 mins"
---

# Lab: Functional Neuroanatomy: Where a Lesion Is, from What Was Lost

**Goal:** say where structures are from their coordinates, then build a model of six wires, damage it one place at a
time, and run it backward, from what a person lost to where the lesion can be. This lab goes with the concept page
[Functional Neuroanatomy: Where a Lesion Is, from What Was Lost](l01_concept_functional_neuroanatomy.qmd).

> **How to use this lab:** on the course site this page is a read-only view: it shows the code together with what it printed. To run it, open it in Google Colab and use *File, Save a copy in Drive* before you work. Run the cells in order, from top to bottom: each one uses what the cells above it made. Setup and Steps 1 to 4 go with the class; Step 5 and the two exercises of *Your Turn* are for later. Where a question says "before you run", write your answer down first.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/neur4001-2027/blob/main/u01_foundations/l01_lab_functional_neuroanatomy.ipynb)

## Setup

The data are a **brain atlas**: a map that gives each structure a name, a place and a boundary. It is the one that draws
the brain explorers of this course, made from the Allen Human Reference Atlas - 3D, 2020 (RRID:SCR_017764; Ding et al.,
Allen Institute for Brain Science; license CC BY 4.0). For each structure the file holds its center, its volume and the
points of its surface.

- **The coordinates** are MNI millimeters: `x` grows to the person's right, `y` to the front, `z` upward. Left and right
  are always the person's own, here and in the rest of the lab.
- **Only the left half is in the file,** so every center has a negative `x`. The explorer draws the right half as a
  mirror image of the left one, so this atlas cannot show a difference between the halves.

There is nothing to install. The cell loads the two files of the atlas, and defines `surface`, which gives the points of
one structure's surface.

```python
import itertools
import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

URL = "https://raw.githubusercontent.com/devomh/neur4001-2027/main/assets/brain"            # on Colab: the course's site
folder = Path("../assets/brain")               # in the course's folder
if not (folder / "atlas.bin").exists():
    folder = Path("/tmp/brain")
    folder.mkdir(exist_ok=True)
    for name in ["atlas.json", "atlas.bin"]:
        urllib.request.urlretrieve(f"{URL}/{name}", folder / name)
atlas = json.loads((folder / "atlas.json").read_text())
raw = (folder / "atlas.bin").read_bytes()
parts = {s["id"]: s for s in atlas["structures"]}
groups = {c["id"]: c["parts"] for c in atlas["composites"]}

def surface(i):
    """The points of structure i's surface, in mm (stored as hundredths)."""
    offset, count = parts[i]["v"]
    return np.frombuffer(raw, "<i2", count * 3, offset).reshape(-1, 3) / 100

print(len(parts), "structures,", len(groups), "larger regions, left half")
print("the pons is made of:", [parts[i]["name"] for i in groups["pons"]])
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
141 structures, 23 larger regions, left half
the pons is made of: ['basilar part of pons', 'pontine tegmentum']
~~~
</details>

A larger region is a list of structures: here the pons is two of them. The four lobes, the midbrain and the cerebellum
are made in the same way, and the steps below call them by the region's name.
<!-- #endregion -->

## Step 1: Where is it, seen from there

A position is a comparison between two structures ([section 2 of the concept page](l01_concept_functional_neuroanatomy.qmd#c2-directions)).
The cell turns two centers into words:

- `center` gives the center of a structure. For a larger region it is the mean of its parts' centers, weighted by
  their volumes.
- `compare` subtracts the two centers, one axis at a time, and says a term only when the difference is **5 mm or more**.
  For lateral and medial it compares distances to the midline, which is why it takes `abs` of each `x`.

**(a) Before you run the cell,** look at the brain explorer of the deep structures on the concept page: is the thalamus
medial or lateral to the putamen?

```python
def center(name):
    """The center of a structure or a larger region: (x, y, z) in mm."""
    ids = groups.get(name, [name])
    return np.average([parts[i]["c"] for i in ids], axis=0,
                      weights=[parts[i]["mm3"] for i in ids])

def compare(a, b, least=5):
    """Where a is, seen from b: the terms that differ by `least` mm or more."""
    (xa, ya, za), (xb, yb, zb) = center(a), center(b)
    terms = []
    for gap, more, less in [(abs(xa) - abs(xb), "lateral", "medial"),
                            (ya - yb, "anterior", "posterior"),
                            (za - zb, "superior", "inferior")]:
        if abs(gap) >= least:
            terms.append(more if gap > 0 else less)
    return terms

for a, b in [("hippocampus", "amygdala"), ("thalamus", "putamen")]:
    print(f"{a:12} {center(a).round(1)}   {b:9} {center(b).round(1)}")
    print(f"   the {a}, seen from the {b}: {', '.join(compare(a, b))}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
hippocampus  [-23.7 -23.1 -13.8]   amygdala  [-23.7  -4.5 -19.4]
   the hippocampus, seen from the amygdala: posterior, superior
thalamus     [-11.5 -19.1   5.7]   putamen   [-26.1  -0.1  -0.1]
   the thalamus, seen from the putamen: medial, posterior, superior
~~~
</details>

The amygdala and the hippocampus have the same `x` to one decimal, so the first pair gets no lateral or medial term: a
missing term means "about level on that axis", not "unknown". In the second pair all three differences pass 5 mm, the
vertical one by less than 1 mm. With a stricter rule, say `least=6`, "superior" would disappear. The words depend on
the rule, so a page that uses them has to say which rule it follows.
<!-- #endregion -->

**(b)** In the next cell, describe the hypothalamus twice: seen from the thalamus, then from the cerebellum.

**(c)** A textbook says that the hypothalamus is "inferior and slightly anterior to the thalamus"
([OpenStax, *Anatomy and Physiology 2e*, 13.2](https://openstax.org/books/anatomy-and-physiology-2e/pages/13-2-the-central-nervous-system)).
Does the atlas agree?

```python
# (b) Complete the blanks, then uncomment the lines.
# for a, b in [("hypothalamus", "____"), ("hypothalamus", "____")]:
#     print(f"the {a}, seen from the {b}: {', '.join(compare(a, b))}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

**(a)** Medial: the thalamus is nearer to the midline than the putamen.

**(b)**

~~~python
for a, b in [("hypothalamus", "thalamus"), ("hypothalamus", "cerebellum")]:
    print(f"the {a}, seen from the {b}: {', '.join(compare(a, b))}")
~~~

~~~text
the hypothalamus, seen from the thalamus: medial, anterior, inferior
the hypothalamus, seen from the cerebellum: medial, anterior, superior
~~~

The hypothalamus did not move, and one of its three terms changed: it is inferior to the thalamus and superior to the
cerebellum.

**(c)** Yes, on both terms. The atlas adds a third, medial, since the hypothalamus lies at the midline.
</details>
<!-- #endregion -->

## Step 2: Three slices

A slice fixes one coordinate: a sagittal slice fixes `x`, a coronal one `y`, an axial one `z`
([section 2 of the concept page](l01_concept_functional_neuroanatomy.qmd#c2-planes)). The atlas holds surfaces, so a slice of it
is a set of outlines: `slab` keeps the surface points that lie within 1.5 mm of a plane. `regions_in` says which of the
eleven regions of `SHOW` have a point there. The figure draws one slice of each kind, every structure in light gray and
the regions of `SHOW` in color.

**(a) Before you run the cell:** which panels will show both the front of the brain and the back?

```python
SHOW = {"frontal-lobe": "tab:blue", "parietal-lobe": "tab:green",
        "temporal-lobe": "tab:orange", "occipital-lobe": "tab:red",
        "thalamus": "black", "hippocampus": "tab:purple",
        "amygdala": "tab:brown", "putamen": "tab:cyan",
        "midbrain": "tab:pink", "pons": "tab:olive", "cerebellum": "gold"}
CUTS = {"sagittal": (0, -24), "coronal": (1, -20), "axial": (2, -14)}

def slab(axis, value):
    """The surface points within 1.5 mm of a plane, structure by structure."""
    found = {}
    for i in parts:
        points = surface(i)
        close = points[abs(points[:, axis] - value) <= 1.5]
        if len(close):
            found[i] = close
    return found

def regions_in(axis, value):
    cut = slab(axis, value)
    return [g for g in SHOW if any(i in cut for i in groups[g])]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
for ax, (plane, (axis, value)) in zip(axes, CUTS.items()):
    across, up = [k for k in range(3) if k != axis]
    cut = slab(axis, value)
    everything = np.vstack(list(cut.values()))
    ax.scatter(everything[:, across], everything[:, up], s=3, color="lightgray")
    for g in regions_in(axis, value):
        points = np.vstack([cut[i] for i in groups[g] if i in cut])
        ax.scatter(points[:, across], points[:, up], s=5, color=SHOW[g], label=g)
    title = f"{plane}, {'xyz'[axis]} = {value} mm (left half only)"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("xyz"[across] + " (mm)")
    ax.set_ylabel("xyz"[up] + " (mm)")
    ax.set_aspect("equal")
    print(f"{plane:9} meets {len(regions_in(axis, value))} of {len(SHOW)} regions")
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=g)
           for g, c in SHOW.items()]
fig.legend(handles=handles, ncol=6, loc="lower center", fontsize=9)
fig.tight_layout(rect=(0, 0.13, 1, 1))
plt.show()
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
sagittal  meets 9 of 11 regions
coronal   meets 8 of 11 regions
axial     meets 9 of 11 regions
~~~
</details>

**Reading the figure.** First find the two letters on the axes of a panel: the third letter is the one its slice fixes.
In the sagittal panel the front of the brain is on the right, where `y` is larger; in the axial panel it is at the top.
In the coronal and the axial panels the midline is at the right edge, near `x = 0`, and the brain stops there because the
file holds the left half only. The coronal panel is drawn as seen from behind, with the person's left at your left; a
view from the front, as the concept page describes this plane, has it at your right. Each slice misses some of the eleven regions. The sagittal one, 24 mm from the midline,
passes to the side of the midbrain and the pons, and meets the hippocampus, the amygdala and the putamen.
<!-- #endregion -->

**(b)** In the next cell, list the regions that a coronal slice meets at `y = -5`, then at `y = -60`.

**(c)** Why does no slice of one plane show everything that the atlas holds?

```python
# (b) Complete the blanks (a list of two values, then an axis number),
# then uncomment the lines.
# for y in ____:
#     print(f"y = {y} meets")
#     print("  ", ", ".join(regions_in(____, y)))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

**(a)** The sagittal and the axial ones: `y`, which runs from back to front, is on their axes. The coronal slice fixes
`y`, so all of it lies at one distance from the front.

**(b)**

~~~python
for y in [-5, -60]:
    print(f"y = {y} meets")
    print("  ", ", ".join(regions_in(1, y)))
~~~

~~~text
y = -5 meets
   frontal-lobe, parietal-lobe, temporal-lobe, thalamus, amygdala, putamen
y = -60 meets
   parietal-lobe, temporal-lobe, occipital-lobe, cerebellum
~~~

The two slices share the parietal and the temporal lobe. The thalamus, the amygdala and the
putamen appear only in the first, and the cerebellum only in the second.

**(c)** Each slice fixes one coordinate, and the regions spread along all three. Whatever lies away from the fixed value
is not in the slice. A sagittal slice at `x = -20` does touch all eleven regions of `SHOW`, but it misses many of the
atlas's 141 structures, and of a region that it meets it shows one outline, not the whole.
</details>
<!-- #endregion -->

## Step 3: Damage one half of one level

Now the wires. The model of [section 3 of the concept page](l01_concept_functional_neuroanatomy.qmd#c3-wires), which gives the
sources, has six levels, from the cortex down to the cord (the neck, above the nerves of the arms), and six wires:

- **three tracts,** `movement`, `touch` and `pain`. Each crosses the midline once. `TRACTS` holds the lowest level where
  the tract is still opposite to the side of the body it serves. Movement and touch cross between the medulla and the
  cord; pain crosses below the level "cord".
- **three nerves,** `eye`, `face` and `tongue`. Each serves its own side, and `NERVES` holds the level where it leaves.

A lesion damages one half of one level, whole or in part, so `lost` gives what it **can** cost, not what every such lesion
does cost.

**(a) Before you run the cell:** what can a lesion of the left pons cost, and on which side?

```python
LEVELS = ["cortex", "deep", "midbrain", "pons", "medulla", "cord"]
OTHER = {"left": "right", "right": "left"}
# the lowest level where the tract is still opposite to the side it serves
TRACTS = {"movement": "medulla", "touch": "medulla", "pain": "cord"}
# the level where the nerve leaves, on its own side
NERVES = {"eye": "midbrain", "face": "pons", "tongue": "medulla"}

def lost(level, side):
    """What a lesion of one half of one level can cost: (wire, body side)."""
    found = set()
    for wire, last in TRACTS.items():
        opposite = LEVELS.index(level) <= LEVELS.index(last)
        found.add((wire, OTHER[side] if opposite else side))
    for wire, home in NERVES.items():
        if level == home:
            found.add((wire, side))
    return found

def words(findings):
    order = [*TRACTS, *NERVES]
    ranked = sorted(findings, key=lambda f: order.index(f[0]))
    return ", ".join(f"{wire} {side}" for wire, side in ranked)

print("a lesion of the left half can cost:")
for level in LEVELS:
    print(f"  {level:9} {words(lost(level, 'left'))}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
a lesion of the left half can cost:
  cortex    movement right, touch right, pain right
  deep      movement right, touch right, pain right
  midbrain  movement right, touch right, pain right, eye left
  pons      movement right, touch right, pain right, face left
  medulla   movement right, touch right, pain right, tongue left
  cord      movement left, touch left, pain right
~~~
</details>

Read the table by columns. The movement, touch and pain columns say "right" for five levels; at the cord, below their
crossing, movement and touch change to "left"; pain, which crossed where it entered, below this level, stays "right". The nerves add
one entry each, on the side of the lesion. The cortex and the deep level have the same row: with these six wires, the model
cannot tell them apart.
<!-- #endregion -->

**(b)** In the next cell, print the same table for the right half. What changes?

**(c)** At which levels can one lesion cost a nerve on one side and a tract on the other?

```python
# (b) Complete the blank, then uncomment the lines.
# print("a lesion of the right half can cost:")
# for level in LEVELS:
#     print(f"  {level:9} {words(lost(level, ____))}")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

**(a)** Movement right, touch right, pain right, face left. The three tracts serve the opposite side at that level, and
the facial nerve its own.

**(b)**

~~~python
print("a lesion of the right half can cost:")
for level in LEVELS:
    print(f"  {level:9} {words(lost(level, 'right'))}")
~~~

~~~text
a lesion of the right half can cost:
  cortex    movement left, touch left, pain left
  deep      movement left, touch left, pain left
  midbrain  movement left, touch left, pain left, eye right
  pons      movement left, touch left, pain left, face right
  medulla   movement left, touch left, pain left, tongue right
  cord      movement right, touch right, pain left
~~~

Every side is swapped, and nothing else changes.

**(c)** At the midbrain, the pons and the medulla: the brainstem. Those are the levels where one of the model's nerves
leaves, and there the three tracts still serve the opposite side.
</details>
<!-- #endregion -->

## Step 4: Read it backward

An examiner has the findings and wants the place. `locate` tries the twelve places, six levels on two sides, and keeps
those where one lesion can cost **all** the findings: `set(findings) <= lost(level, side)` asks whether the first set is
contained in the second. The cell runs the invented patient that opens the concept page, first each finding alone, then
the two together. The concept page traces the same patient by hand in
[section 3 of the concept page](l01_concept_functional_neuroanatomy.qmd#c3-locate).

**(a) Before you run the cell:** the finding "touch left" allows one place on the left half of the model. Which, and why?

```python
def locate(findings):
    """The places where one lesion can cost all the findings."""
    return [(level, side) for level in LEVELS for side in OTHER
            if set(findings) <= lost(level, side)]

patient = [("movement", "right"), ("face", "left")]
for findings in [patient[:1], patient[1:], patient]:
    places = locate(findings)
    print(f"{words(findings)}: {len(places)} of {2 * len(LEVELS)} places")
    print("  ", ", ".join(f"{side} {level}" for level, side in places))
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
movement right: 6 of 12 places
   left cortex, left deep, left midbrain, left pons, left medulla, right cord
face left: 1 of 12 places
   left pons
movement right, face left: 1 of 12 places
   left pons
~~~
</details>

"Movement right" alone leaves half of the twelve places, and they are not all on one side: a lesion of the right cord is
among them. "Face left" leaves one place, the left pons, which is also on the first list, so it is what the two lists
share. This answer rests on two assumptions: that there is one lesion, and that the model has the wires that matter.
<!-- #endregion -->

**(b)** In the next cell, locate movement left and pain right, each alone and then together.

**(c)** Add a fourth case, movement right with pain right. How many places are left, and which further finding would tell
the medulla from the pons?

```python
# (b) and (c) Complete the blanks, then uncomment the lines.
# one, other = ("movement", "left"), ("pain", "right")
# for findings in [[one], ____, ____, [("movement", "right"), other]]:
#     places = locate(findings)
#     print(f"{words(findings)}: {len(places)} of {2 * len(LEVELS)} places")
#     print("  ", ", ".join(f"{side} {level}" for level, side in places))
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

**(a)** The left cord. Touch crosses just below the model's "medulla", so the cord is the one level between that crossing
and the body. There the tract is on the side it serves; at the five levels above, a lesion of the left half costs touch
on the right.

**(b) and (c)**

~~~python
one, other = ("movement", "left"), ("pain", "right")
for findings in [[one], [other], [one, other], [("movement", "right"), other]]:
    places = locate(findings)
    print(f"{words(findings)}: {len(places)} of {2 * len(LEVELS)} places")
    print("  ", ", ".join(f"{side} {level}" for level, side in places))
~~~

~~~text
movement left: 6 of 12 places
   right cortex, right deep, right midbrain, right pons, right medulla, left cord
pain right: 6 of 12 places
   left cortex, left deep, left midbrain, left pons, left medulla, left cord
movement left, pain right: 1 of 12 places
   left cord
movement right, pain right: 5 of 12 places
   left cortex, left deep, left midbrain, left pons, left medulla
~~~

In (b) each finding alone leaves six places, and the two lists share one, the left cord: the one level that is below
movement's crossing and still above pain's. In (c) five places are left. Loss of the tongue on the left would point to the medulla, and
loss of the left half of the face to the pons. If neither is found, neither level is ruled out: a lesion may damage only
part of a level.
</details>
<!-- #endregion -->

## Step 5: A real lesion has neighbors

The model's levels are empty but for the wires. In a brain, a lesion a few millimeters wide lies among many
structures. The cell puts a ball of 5 mm radius at two points of the atlas, one in the left midbrain and one in the left
superior frontal gyrus. `near` lists the structures with a surface point inside the ball. The last line of each case
compares the ball's volume with the whole region's.

Two cautions about `near`. Its distances are to the drawn surface, which is simplified, so a name at the edge may come or
go. And it sees surfaces only: a structure that held the whole ball inside it, its surface out of reach, would be missed.

**(a) Before you run the cell:** which ball meets more structures?

```python
MIDBRAIN = (-10, -17, -14)
FRONTAL = (-15, 31, 44)

def near(point, r):
    """The structures with a surface point within r mm of `point`."""
    return [i for i in parts
            if np.linalg.norm(surface(i) - point, axis=1).min() <= r]

ball = 4 / 3 * np.pi * 5**3
for label, point, region in [("left midbrain", MIDBRAIN, "midbrain"),
                             ("left superior frontal gyrus", FRONTAL,
                              "frontal-lobe")]:
    names = [parts[i]["name"] for i in near(point, 5)]
    size = sum(parts[i]["mm3"] for i in groups[region])
    print(f"5 mm in the {label}: {len(names)} structures")
    for name in names:
        print("     ", name)
    print(f"   the ball is {100 * ball / size:.1f}% of the left {region}")
```

<!-- #region -->
<details><summary>Expected output</summary>

~~~text
5 mm in the left midbrain: 5 structures
      subthalamic nucleus
      midbrain tegmentum
      red nucleus
      substantia nigra
      cerebral peduncle (crus cerebri)
   the ball is 9.4% of the left midbrain
5 mm in the left superior frontal gyrus: 2 structures
      white matter of forebrain
      superior frontal gyrus
   the ball is 0.3% of the left frontal-lobe
~~~
</details>

The two balls have the same size and very different company. The left frontal lobe has about 28 times the volume of the
left midbrain, so the same ball is a much larger share of the midbrain. The percentage compares volumes; it does not say
how much of the region is destroyed, since part of a ball can lie outside the region (the subthalamic nucleus, on the first
list, is not one of the midbrain's parts in this atlas).
<!-- #endregion -->

**(b)** In the next cell, count the structures again at the same two points, with a radius of 10 mm.

**(c)** After the midbrain lesion, a person cannot move the right hand. Someone concludes: "the red nucleus is the center
of hand movement". Judge that sentence with the first list.

```python
# (b) Complete the blank, then uncomment the lines.
# for label, point in [("left midbrain", MIDBRAIN),
#                      ("left superior frontal gyrus", FRONTAL)]:
#     print(f"10 mm in the {label}: {len(____)} structures")
```

<!-- #region -->
<details><summary>Answers to (a), (b) and (c)</summary>

**(a)** The one in the midbrain: 5 structures against 2.

**(b)**

~~~python
for label, point in [("left midbrain", MIDBRAIN),
                     ("left superior frontal gyrus", FRONTAL)]:
    print(f"10 mm in the {label}: {len(near(point, 10))} structures")
~~~

~~~text
10 mm in the left midbrain: 15 structures
10 mm in the left superior frontal gyrus: 4 structures
~~~

Twice the radius adds ten structures in the midbrain and two in the frontal lobe.

**(c)** The lesion does not show it. The ball met five structures: the subthalamic nucleus, the midbrain tegmentum, the red
nucleus, the substantia nigra and the cerebral peduncle. The movement tract passes through the midbrain in the cerebral
peduncle ([OpenStax, *Anatomy and Physiology 2e*, 14.3](https://openstax.org/books/anatomy-and-physiology-2e/pages/14-3-motor-responses)),
so damage there can cost the right hand whatever the red nucleus does. A lesion that meets several structures cannot say
which one mattered. A sentence that fits the evidence: "after a lesion of the left midbrain that met five structures, this
person could not move the right hand". [Section 4 of the concept page](l01_concept_functional_neuroanatomy.qmd#c4-center)
goes further into this kind of sentence.
</details>
<!-- #endregion -->

## Your Turn

Both exercises use the functions of Steps 3 and 4: `lost`, `locate` and `words`.

### Exercise 1: A seventh wire, three patients

The abducens nerve turns the eye outward. It leaves the pons and serves its own side: a lesion there can weaken that
movement in the eye of the same side
([a published case and its introduction](https://doi.org/10.7759/cureus.34869)).

1. Add it to the model as the wire `outward`, in `NERVES`.
2. Print what a lesion of the right pons can cost now.
3. Localize three invented patients, each with one lesion:
   - **A:** touch left and eye right;
   - **B:** touch left and pain right;
   - **C:** movement left and `outward` right.

For each patient, give the place and say which finding narrowed the list most.

**Hint:** `lost` and `words` read `NERVES` each time they run, so the new wire takes one line. To see which finding
narrows the list, locate each one alone first, as in Step 4.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
NERVES["outward"] = "pons"
print("the right pons can cost:")
print("  ", words(lost("pons", "right")))

patients = {"A": [("touch", "left"), ("eye", "right")],
            "B": [("touch", "left"), ("pain", "right")],
            "C": [("movement", "left"), ("outward", "right")]}
for name, findings in patients.items():
    for some in [findings[:1], findings[1:], findings]:
        places = locate(some)
        print(f"{name}  {words(some)}: {len(places)} of {2 * len(LEVELS)} places")
    print("     ", ", ".join(f"{side} {level}" for level, side in places))
~~~

~~~text
the right pons can cost:
   movement left, touch left, pain left, face right, outward right
A  touch left: 6 of 12 places
A  eye right: 1 of 12 places
A  touch left, eye right: 1 of 12 places
      right midbrain
B  touch left: 6 of 12 places
B  pain right: 6 of 12 places
B  touch left, pain right: 1 of 12 places
      left cord
C  movement left: 6 of 12 places
C  outward right: 1 of 12 places
C  movement left, outward right: 1 of 12 places
      right pons
~~~

- **A:** the right midbrain. The nerve narrowed the list most: "eye right" allows one place alone.
- **B:** the left cord. Neither finding did it alone, since each leaves six places; only the two sides together leave one.
- **C:** the right pons. Again the nerve: "outward right" allows one place alone.

In A and C the tract agrees with the nerve's place and adds no precision. It is still worth having: had it been on the
other side, no single place would have explained the two findings.
</details>
<!-- #endregion -->

### Exercise 2: Break the model: two lesions

So far each patient had one lesion. Now allow two.

1. List all the pairs of different places with `itertools.combinations`, and count them.
2. Count the pairs whose two lesions together can cost each of these sets of findings, and beside each count put the number
   of single places that can:
   - movement right and face left, the findings of the invented patient of Step 4;
   - movement on both sides.
3. Write two or three sentences: what does "one lesion" assume for the first set? What real single lesion could give the
   second, that the model cannot hold?

**Hint:** two lesions together can cost whatever either one can: `lost(*a) | lost(*b)`.

```python
# TODO: your code here
```

<!-- #region -->
<details><summary>Solution</summary>

~~~python
everywhere = [(level, side) for level in LEVELS for side in OTHER]
pairs = list(itertools.combinations(everywhere, 2))
print(len(pairs), "pairs of different places")
for findings in [[("movement", "right"), ("face", "left")],
                 [("movement", "right"), ("movement", "left")]]:
    both = [(a, b) for a, b in pairs
            if set(findings) <= lost(*a) | lost(*b)]
    single = locate(findings)
    print(f"{words(findings)}: single places {len(single)}, pairs {len(both)}")
~~~

~~~text
66 pairs of different places
movement right, face left: single places 1, pairs 11
movement right, movement left: single places 0, pairs 36
~~~

**The first set.** The 11 pairs are the pairs with the left pons in them: it can cost both findings by itself, so the other
lesion can be anywhere. The findings do not exclude a second lesion. "One lesion" is an assumption, the simpler account,
and not something that the findings show.

**The second set.** No single place of the model gives it, since one place can cost a given wire on one side only. With
two lesions there are 36 ways: one of the 6 places that can cost movement on the right, with one of the 6 for the left.
But a real lesion can cross the midline, or damage both halves of the cord, and cost movement on both sides by itself.
The model has no such lesion. There the model fails, not the person: "no single place" means no single place **of the
model**.
</details>
<!-- #endregion -->

## Summary

- A position is a comparison: two centers in millimeters give the terms, and a rule (here 5 mm or more) says when a
  difference counts.
- A slice fixes one coordinate, so it shows only what lies near that value.
- In the six-wire model, a lesion can cost the opposite side for a tract above its crossing, the same side for a tract below it,
  and the same side for a nerve.
- To localize one lesion, list the places that each finding allows and keep the ones that all the lists share. "One lesion" is
  an assumption.
- A real lesion can meet several structures at once, so a lost function does not say by itself which one mattered.
- To practice by hand, go to the [exercise page](l01_exercises_functional_neuroanatomy.qmd).
