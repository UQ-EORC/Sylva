# Quantitative structure models

```python
from sylva import qsm
tree = cloud[labels == 7]                       # one segmented tree
wood = qsm.wood_points(tree)                    # leaf/wood separation (shortest paths + anisotropy), thin to 2 cm
model = qsm.build_qsm(wood, base_xy=(t.x, t.y), max_radius=0.6 * t.dbh)
print(model.summary())                          # volume, length, branch orders, DBH
model.to_csv("tree7.csv")                       # cylinder table
model.to_obj("tree7.obj")                       # 3-D mesh (Blender / MeshLab / CloudCompare)
model.to_ply("tree7.ply")                       # binary mesh, faces coloured by branch order
```

`wood_points` uses topology as well as local anisotropy, the path-frequency
cue of [Vicari et al. (2019)](../references.md) measured as a length. Over
the tree of shortest paths from the base on a kNN graph, the *support* of a
point is the length of path from it to the farthest point whose path runs
through it, and points that support at least 30 cm are wood. A leaf, or a
bark point where a path ends, supports nothing; a sparsely scanned trunk,
neither planar nor linear at the neighbourhood scale, is kept because the
paths to the crown run up it. Being a length, the measure does not depend
on how densely the tree was sampled. The graph joins the pieces of the
cloud wherever two come within `max_edge` (1 m) of each other, so a trunk
cut off from its crown by an occluded stretch still carries the crown's
paths. From that wood the filter grows over the same graph, a step of at
most 5 cm at a time, through the points whose neighbourhood is planar or
linear (bark and branch surfaces), and then one step further whatever the
neighbourhood, for twigs too thin to have a surface. Wood-like points the
paths never reach (a leaf is planar too) stay out.

In the cylinder stage, points are binned into 12.5 cm shells of path
length from the base, over a graph that joins the cloud's pieces in the
same way, and each shell is split into its connected pieces: the
level-set skeleton of [Verroust and Lazarus (2000)](../references.md) and
[Xu et al. (2007)](../references.md). A piece hangs from the nearest piece
of a lower shell that its points' shortest paths come through. At each
fork the child whose subtree holds the most points continues the axis.
Each node's radius is a RANSAC circle in the plane perpendicular to the
skeleton, refitted in a radius-relative band.

A circle is a measurement when it stands clear of the noise. Wood is a
surface, so the points of a branch lie on its circle to within the scan's
noise; the points of a leaf cluster, or of several twigs that fell into one
section, are spread across theirs. The *scatter* of a section is the larger
of two figures: the root mean square distance from the circle of the points
within its band, and 1.4826 times the median distance of all the section's
points from it. The two agree for a clean ring; the second is far larger
when the ring holds under half the section's points, which the first cannot
see. Three tests follow:

- the radius is at least `min_snr` (5) times the scatter, or the ring is
  not resolved: with 5 mm of scatter, radii under 2.5 cm are left to the
  taper;
- an arc under half the circle needs more. A circle through an arc is fixed
  by the arc's chord and its rise above the chord, and the noise acts on
  the rise: an error `e` in it moves the radius by
  `e (1 + cos(a/2)) / (2 (1 − cos(a/2)))` for an arc of angle `a`. That is
  half the error for a half circle, 1.1 times it at 135°, 2.9 times at 90°
  and 7 times at 60°, so `min_snr` is multiplied by the same factor relative
  to the half circle (2.2, 5.8 and 14). With 5 mm of scatter a ring seen
  over 135° is measured from 5.6 cm of radius and one seen over 90° from
  15 cm: a thick limb seen from below is measured from the part of its ring
  that the scanner saw, and a twig is not. `min_arc_deg` adds a fixed floor
  on the arc (0, none; versions up to 2.1 asked for 180°);
- on a branch, the scatter within the band is at most `noise_ratio` (1.4)
  times the median scatter on the tree's own stem, which is the scan's
  noise as that tree shows it (range noise, registration and bark
  together). The stem needs four sections for the test to apply.

A section also needs `fit_min_points` (30) points, at any point spacing.
Without these tests a few wide circles around foliage set the radius of
every unmeasured node beyond them, and a leafy branch comes out several
times too thick.

A fluted or lobed trunk has no circle (`outline_sections`). A robust fit
finds nothing in its section, or takes the flank between two lobes for an
arc of a wider stem, and since radii may not increase up an axis one such
circle widens all the trunk below it. What a cylinder model needs from the
section is its area, and where the section is seen all round the points
give it without a model of the shape. The plane is cut into sectors about
the centre, 2° wide, or wider where points are few (six to a sector, 15° at
most, so 144 points at the least). The outline's distance in a sector is the
median distance of its points, an empty sector takes it from its
neighbours, and no run of empty sectors may span more than 15°. The area
inside is `½ Σ r² Δθ`; the centre moves to its centroid and the sectors are
read again until it rests. The section's radius is that of the circle of
equal area.

The outline is used on the stem axis only, and only where three things
hold:

- the points lie on it as wood lies on a surface: the radius is `min_snr`
  times their scatter about the outline, and that scatter is within
  `noise_ratio` of the scatter about the stem's circles. The points of a
  fork, of a clump of foliage or of two stems fill what they surround;
- the stem has the four circles that give that noise. A stem with no
  circle at all gets no outlines;
- no accepted circle describes it: fewer than half of the outline's sectors
  lie within the band the circle was fitted in. Where a circle does, the
  circle stands, so a round stem is fitted as before.

Taking the radius of the circle with the area inside a polar outline of
the section is not new. [Wang et al. (2017)](../references.md) fit a Fourier
series to the radius about the centre of a stem section,
[Arbor](https://github.com/r-lidar/arbor) fits one to sections of thick
stems and takes the equal-area radius about the outline's centroid, as
here, and TreeQSM can model the lower stem from boundary curves of its
sections ([Raumonen et al. 2013](../references.md)). What differs here is
how the outline is read and when it counts: sector medians with no series
or curve, held to the noise the stem's circles show, and only where no
circle describes it.

On simulated trees with three to six lobes of 12 to 35 % depth, scanned
from two to four positions at 1 cm, the fluted part of the stem reads 0.57
to 1.01 of its true volume from circles, and 1.01 to 1.02 from outlines on
five trees of six. The sixth, with bark fissured 1.5 cm deep and seen from
two positions, stays at 0.82: its points scatter about the outline by more
than the noise allows, and the circles stand. Seen from one position there
is no outline at all (1.35 of the true volume, from circles)
([QSM benchmark](../benchmarks/qsm.md)). The outline is single-valued in
direction, so it holds for sections that are star-shaped about their
centroid, as flutes and lobes are, and a notch too narrow for the scanner
to see into reads as filled. Thin flanges at the ground are better served
by the [buttress mesh](#buttresses).

Each axis then gets a taper of its own, `r = k x^b`, fitted to its accepted
sections by the median of pairwise slopes in log-log space (Theil–Sen), with
`x` the longest way from the node to a tip, times the share of the
cross-section that its length claimed at every fork on the way up, as
raycloudtools shares a fork
([Lowe and Stepanas 2021](../references.md); [Devereux et al. 2026](../references.md)).
Sections more than `outlier_sigma` (3) robust standard deviations off
their own axis's taper are set aside. Between the rest the axis is made
non-increasing and its gaps are interpolated; below the lowest section the
stem follows its taper, up to `butt_swell` times that section. A measured
DBH (`base_radius`) ties the stem's taper down when the stem has fewer than
four sections.

### What is not measured

Most of a tree's length is too thin, too hidden or too leafy to be measured,
and takes its radius from what it carries. The *load* of a node is the
length of branch beyond it, its own cylinder included. Beyond an axis's last
section, and on an axis with none, the cross-section **area** is in
proportion to the load, from the last measured node or from the node the
axis hangs from:

    r = r0 · sqrt(load / load0)

This is the pipe model of [Shinozaki et al. 1964](../references.md), in
which a cross-section is the sum of the pipes that feed the foliage beyond
it, with that foliage taken as spread evenly along the wood. The load is
the growth length of SimpleForest
([Hackenberg and Bontemps 2023](../references.md)), which fits a power of it
to all of a tree's radii; here the power is the pipe model's and the scale
comes from the nearest measured section. Areas then add
up at every fork, as Leonardo's rule has them, and a branch thins towards
its tip as the square root of what is left of it. Versions up to 2.1 gave a
radius in proportion to length, as raycloudtools does; on trees whose radii
are known that gives a side branch a fifth to a half of its true radius,
and the exponent that fits them is 0.44 to 0.52
([QSM benchmark](../benchmarks/qsm.md)).

Two checks use the load and the points:

- **Sections with nothing to be judged by.** A section on an axis with
  fewer than four has no taper of its own. It is set aside when its radius
  is more than `pipe_excess` (3) times what its load gives it from the
  nearest section kept on the way to the root. Foliage that sleeves a twig
  makes a ring as clean as a branch's, and nothing in the ring tells them
  apart; what the twig carries does.
- **The width of the points.** Points spread on a ring of radius `r` have a
  variance of `r²/2` along any line across it, and so do the points on the
  half of a ring that one scan position sees, along the line across the
  view. The *width* of a section, `sqrt(2 (v − noise²))` with `v` the
  largest variance of its points across the axis, is therefore the radius
  of a branch seen from one side or from all round (up to 10 % more in
  between), and more than the radius where leaves or twigs share the
  section. It takes no fit and holds down to a radius of twice the noise.
  No unmeasured radius is more than `width_slack` (1.5) times it, which
  never cuts a branch seen over 100° or more; a section needs
  `fit_min_points` for its width to count.

At forks the children's summed cross-section is also held to at most
`pipe_slack` times the parent's; the excess is taken from the unmeasured
children that start an axis of their own, and a measured child and the child
continuing its parent's axis keep their radius.

Positions come last (`place_axes`). The mean of a node's points is not the
centre of its section: of a ring seen from one side it lies up to a radius
towards the scanner, and a model whose nodes sit there steps sideways and
back along every stem that is partly seen.

- A node with an accepted circle sits on the circle's centre.
- Any other node wide enough to be resolved (a radius of `min_snr` times
  the stem's scatter) has a radius by now, from its axis. A ring of known
  radius is located by far less of an arc than one whose radius is unknown
  too, because the trade between a wide circle far away and a narrow one
  close by is gone: the centre is the point that puts the most of the
  node's points on a circle of that radius, refined by least squares with
  the radius held, and taken when the arc those points cover rises clear of
  the band they are counted in.
- A resolved node with neither lies between the nearest placed nodes of its
  axis, no further from the mean of its points than its radius, which is as
  far as the centre of a ring can be from the mean of points on it.
- Each resolved node then moves onto a line fitted through the nodes within
  two radii of it along the axis (two nodes either way at the least): an
  axis does not bend within its own width, while the centres of neighbouring
  sections err independently.
- Below its lowest accepted section the stem is the straight line through
  the sections above it, each node at its own height. The shells there
  follow root flare and what is left of the ground, not the stem.

The placement runs twice, because the plane a section is seen in is the one
across its axis and the axes are only right once the nodes are placed.
Nodes too thin to be resolved stay at the mean of their points, smoothed
towards their neighbours with the ends pinned; that mean is within a radius
of the centre, which for them is within the noise.

Last, sections that came apart are looked for again (`ring_sections`). A
node of the skeleton holds one connected piece of a shell of the graph, and
where a stem is thinly or unevenly sampled its ring falls into several
pieces: each is a strip of bark, none is a section, and a stem that was seen
all round goes unmeasured in stripes. By now every such node has a place and
a radius from its axis, and so the ring it should lie on. The points of the
cloud within the node's slab and within a quarter of a radius of that ring
are taken as its section, whichever piece of the shell they fell in, and a
circle is fitted to them by the tests above. It counts as a measurement when
its centre is within half a radius of the node and its radius within
`relative_tolerance` (8 %) of the expected one, or within the scan's noise;
the radii and positions are then worked out again with those sections in.
Only nodes wide enough to be resolved are looked at, and not the foot of the
stem below its lowest measured section, where the rings to be found are
those of root spurs and flanges. On the 72 felled trees of the benchmark
this measures 61 % of the length of wood over 10 cm in radius instead of
58 %, and on a tree scanned at 3 cm spacing 78 % of the stem instead of
68 %. It does not change the agreement with the felled volumes on any of
the reference sets (within 0.5 % of rRMSE either way), so what it adds is
radii that were measured where they were inferred before, not accuracy.
A fifth of that length has fewer than 30 points on its ring and stays
unmeasured whatever is done with them.

Accuracy against felled trees and against raycloudtools is on the
[QSM benchmark](../benchmarks/qsm.md) page.

## Meshes

`QSM.mesh`, `to_obj` and `to_ply` build one closed tube per cylinder, so a
branch of 50 cylinders is 50 tubes with 100 caps inside it. With
`contiguous=True` each branch is one continuous tube instead: consecutive
cylinders share a ring, the ring frame is carried along the branch so the
facets do not twist, and a shared ring has the radius of the cylinder that
starts at it.

```python
model.to_ply("tree.ply", contiguous=True)
```

The mesh is about half the size, and because nothing is double-covered it
encloses the volume the cylinders describe (within a few per cent, from the
taper between rings), which the per-cylinder mesh does not. Each
branch is still its own closed surface pushed into its parent, not welded to
it: welding them into a single solid would need a boolean union, which Sylva
does not do.

## Tree metrics

`QSM.metrics()` reads the tree's architecture off the cylinders:

```python
m = model.metrics()
m["height"], m["dbh"], m["stem_volume"], m["branch_volume"]
m["n_branches_by_order"], m["length_by_order"], m["volume_by_order"]
m["crown_base_height"], m["crown"]["projected_area"], m["crown"]["volume"]
m["lean"], m["sweep"], m["path_fraction"], m["median_insertion_angle"]
m["taper_heights"], m["taper_radii"]                # the stem profile
m["measured_volume_fraction"]                       # fitted to points vs filled in
b = model.branches()                                # one row per branch
b["order"], b["length"], b["base_radius"], b["insertion_angle"], b["zenith"]
```

- A branch is one `branch_id` chain. Its insertion angle is measured
  between its direction over the 0.5 m past its first cylinder and the
  parent's direction over 0.5 m either side of the junction. The first
  cylinder only joins the branch to its parent's axis, and at a fork the
  parent cylinder leans towards the branch. Its zenith is that of the chord
  from base to tip.
- The crown base is the lowest first-order branch at least
  `crown_branch_length` (1 m) long. The crown outline is drawn from points
  along every branch cylinder above it.
- `trees.crown_shape()` gives the same shape from any points (a tree's
  segmented points, say): projected area, stacked slice-hull volume and
  surface, and the crown's offset from the stem.
- `path_fraction` is the mean base-to-tip path length over the longest one
  ([Smith et al. 2014](../references.md)): 1 for a single stem or a perfectly symmetric
  tree, lower as the branching grows lopsided.
- `measured_volume_fraction` is the share of the volume in cylinders whose
  radius was fitted to points; the rest comes from the taper and pipe-model
  priors. It is a quality flag for the model itself.

`QSM.merchantable_volume(min_diameter)` gives the wood down to a small-end
diameter: the merchantable volume of an inventory, or the coarse wood of a
tree.

```python
m = model.merchantable_volume(0.09, min_length=1.0, stump_height=0.3)
m["total_volume"], m["stem_volume"], m["branch_volume"]   # m³
m["total_length"], m["stem_length"]                        # m; the stem from stump to limit
```

- The wood is followed along every path from the base to the last cylinder
  whose diameter still reaches the limit. A thin section with thick wood
  beyond it (a radius filled in low, a hollow) does not end a log.
- `stump_height` leaves out what lies below that height above the model's
  base; a cylinder across it counts by the share of its axis above. For a
  cloud that starts above the ground, take that off the stump height.
- `min_length` leaves out any branch with less than that length of wood
  counted, a piece too short to be a log.
- The diameter and length rules are those by which the merchantable volumes
  of the destructive set of [Vandendaele et al. (2026)](../references.md)
  were taken from cylinder models (9 cm, 1 m; `qsm_merchantable` of the R
  package arbor). On Sylva's models of that set's 98 trees the two
  implementations agree to 10⁻¹⁴ m³ without a stump. They differ at the
  stump, which the data set's script cuts by whole cylinders: there the
  volume comes out 1.5 % lower than with the cut at the stump height.
- Radii that were not measured come from the taper and from the length a
  section carries. Where a branch is near the limit and was not measured,
  the volume to the limit rests on that fill; `measured_volume_fraction`
  says how much of the model that is.

Against the 20 synthetic trees with exact wood meshes (simulated leaf-off
scans, eight positions; measured with version 1.1.0, before the cylinder
stage was rewritten):

| metric | median error | rRMSE |
|---|---|---|
| height | −2.1 % | 3.2 % |
| DBH (15 trees with a circular section at 1.3 m) | −1.1 % | 1.5 % |
| crown projected area | −3.2 % | 6.0 % |
| crown volume | −10.5 % | 14 % |
| branch-segment zenith (length-weighted median) | −0.2° bias | 3.2° MAE |

The crown volume is low for the same reason the wood volume is. The
QSMs recover only about a third of the length of twigs under 1 cm, and
those twigs mark the crown's outer edge.

## Precision from the beam

`measured_volume_fraction` says how much of a model was fitted to points.
It does not say how well the fitted part is pinned down. That depends on
the points: a return is uncertain across the beam by the width of the
footprint and along it by the ranging noise plus the footprint's reach
along a tilted surface ([Verhoeven et al. 2026](../references.md)):

```text
sigma_radial = (beam_diameter + range * tan(beam_divergence)) / 2
sigma_range  = range_sigma + sigma_radial * tan(incidence)
```

Three functions use this. All need the scanner position of every point:
one position for a single scan, a position per point, or a position per
scan with a `scan_id` attribute on the cloud (`registration.merge_scans`
adds one).

```python
s = qsm.beam_sigma(tree, scanners, model)           # per point: radial, range, incidence, normal, mean
r = qsm.radius_sigma(tree, scanners, model)         # per cylinder: radius uncertainty (m)

u = qsm.uncertainty(tree, scanners, n=25, registration_sigma=0.005)
u.sd["total_volume"], u.relative_sd["dbh"]          # spread over 25 refits
u.shift["total_volume"]                             # mean of the refits less the model
u.radius_sd                                         # per cylinder: spread of its radius over the refits
u.found                                             # per cylinder: share of the refits that have it
```

- `beam_sigma` reads each point's incidence angle from the cylinder it
  lies on. Angles past `max_incidence` (80 degrees), and points off the
  model, take `max_incidence`. Set `beam_diameter`, `beam_divergence` and
  `range_sigma` for the instrument; the defaults are near a RIEGL VZ-400i.
  The beam settings are the width that holds one standard deviation either
  side of the axis, which is half of a width quoted at 1/e2.
- `radius_sigma` carries the point uncertainties to a circle fitted to
  each cylinder's points. Points all round give about `sigma / sqrt(n)`.
  Points on one side give more, because a wider circle further back fits
  a partial arc nearly as well. A radius that came from a prior is NaN.
  Use it to rank cylinders, not as an error bar (see below).
- `uncertainty` moves every point by a draw from its own uncertainty,
  builds the model again, and repeats. The spread of a metric over the
  refits is its precision. `registration_sigma` also shifts each scan as a
  whole by a draw of that size, which is usually the larger term in a
  cloud merged from several positions. A cylinder that few of the refits
  have (`found` well under 1) is not a stable part of the model, even
  where its radius was fitted to points.

On a synthetic stem with two limbs, seen from three positions at 6 m with
3 mm ranging noise, the radius uncertainty from `radius_sigma` on the stem
was 0.16 mm (median) and the spread of the same radii over 25 refits
0.17 mm; from one position, 0.35 mm and 0.34 mm. The beam alone moved the
total volume by 0.1 % and the branch volume by 1.6 %. Adding 5 mm of
registration error moved them by 4.7 % and 13 %.

**Checked against known trees.** Synthetic trees with known cylinders
(`synthetic.tree_model`, 15 m, 0.30 m DBH, wood only) were scanned with the
VZ-400i beam model from 8 m, 16 times each with new ranging noise and the
scanner positions moved by about 5 cm, and `uncertainty` was run on the
first scan alone. Six setups: a broadleaf from one, three and six
positions, a eucalypt and a conifer from three, and the broadleaf from
three with 5 mm of real registration error.

- *The spread of the volumes is the repeatability, a little low.* The
  predicted spread of total, stem and branch volume was 0.60 to 0.90 of the
  spread over the rescans in 16 of 18 cases, over a range from 0.2 % to
  21 %. With the registration error, total volume spread by 8.3 % over the
  rescans and 5.8 % was predicted. The spread of DBH and of height is not
  reliable (0.3 to 7 times the real one).
- *The spread is not an error bar against the tree.* The eucalypt's volume
  was 3.1 % low with a predicted spread of 0.18 %, and total length was 19
  to 39 % short everywhere with a spread near 0.3 %.
- *`found` tells which cylinders to believe.* Cylinders fitted to points
  and found in at least 90 % of the refits (77 to 95 % of the volume) had a
  true cylinder in their place in 98 to 100 % of cases and a median radius
  error of 1 to 2 %. Fitted cylinders found less often had a median error
  of 8 to 24 %. Of the prior-filled cylinders, 14 to 16 % of those found
  in at least 90 % of the refits had no true cylinder in their place, and
  48 to 61 % of those found in under half.
- *`radius_sigma` and `radius_sd` rank cylinders; they are not error
  bars.* The true radius was within two `radius_sigma` for 4 to 65 % of
  the fitted cylinders and within two `radius_sd` for 32 to 89 %, where an
  error bar would give 95 %. The radii carry a bias the point noise does
  not explain (stem radii 0.3 to 0.4 mm small from three or six positions,
  against a `radius_sigma` near 0.1 mm). Both do order the cylinders by
  their error: rank correlation +0.42 to +0.66 for `radius_sigma` and
  +0.34 to +0.63 for `radius_sd`. So read a large value as a cylinder to
  doubt, and do not read a small one as an accuracy.

One tree of each kind, 16 rescans and 25 refits, without leaves, neighbours
or wind: each spread is itself known to 15 to 20 %.

These are measures of precision under the beam model, not of accuracy: a
model can be repeatable and wrong, and the benchmarks, not these numbers,
say how close the volumes are to felled trees. The redrawn clouds add noise
to points that already carry it, so the spread is somewhat wide. Bark
roughness, wind and occlusion are left out, and points are moved
independently. The cost is `n` model fits. Use wood points only for a tree
in leaf.

## A whole plot

`build_plot` is the loop around `build_qsm`: it takes a segmented cloud and
models every tree, thinning, filtering wood, catching the trees that cannot
be fitted and reporting progress as it goes.

```python
from sylva import ground, qsm, trees

cloud = ground.normalize_height(cloud, dtm)
stems = trees.detect_stems(cloud)
labels = trees.segment_trees(cloud, stems)
stems, labels = trees.prune_trees(stems, labels)

plot = qsm.build_plot(cloud, labels, stems)       # {tree_id: QSM}, and why any were skipped
print(len(plot), plot.total_volume, plot.skipped)
plot.to_csv("trees.csv")                          # a row per tree
plot.write_cylinders("qsms/")                     # tree<id>.csv each
plot.write_meshes("meshes/", contiguous=True)     # tree<id>.ply each, fused where buttressed
```

`stems` supplies the stem centre each model is built around and its DBH, which
anchors the taper prior (`base_radius`); without it the centre comes from the
tree's own points between 0.5 and 1.5 m. Trees with fewer than `min_points`
points, and trees whose fit fails, land in `plot.skipped` with the reason
rather than stopping the run.

The same DBH is a ceiling on the radius of every cylinder of the tree:
`max_radius_dbh=0.6` (the default) lowers `max_radius` to 0.6 times the DBH,
since circles fitted around foliage otherwise grow to `max_radius` (1 m). On a
savanna tile where stems had been found in low vegetation, 37 of 80 models
held cylinders over 0.3 m in radius without it and 8 with it, and the volume
fell from 332 to 48 m³. A tree whose DBH was measured too small is thinned
with it, so check the stems first; `max_radius_dbh=0` removes the ceiling.

**Foliage around the bole.** Epicormic regrowth after fire sheathes a stem in
leaves a metre wide, and the QSM fits its circles to the foliage rather than
the bark, while the stem detector's DBH stays on the bark.
`stem_radius_cap=1.5` sets aside every main-stem circle wider than 1.5 times
that DBH, strong or not, so the stem follows the taper there (and counts as
unmeasured). On 12 sheathed eucalypts at Tumbarumba it took the median QSM /
field DBH from 2.2 to 0.98 and their volume from 105 to 36 m³, and changed 8
clean trees by 2 %. It leaves foliage narrower than the cap, higher up the
stem, in place.

```python
plot = qsm.build_plot(cloud, labels, stems, stem_radius_cap=1.5)
```

In such a stand, drop shrubs fitted as stems before modelling with
`trees.prune_trees(..., min_slenderness=10)`.

`buttress=True` additionally looks for a flanged base on each tree and meshes
it, so `plot.volume(tree_id)` is the buttress mesh below its top plus the
cylinders above it (see below). It costs a slice-rasterising pass per tree.

`write_meshes` gives one surface per tree: a tree with a buttress is written
fused, so the flanged base and the cylinders above it are one file (named
objects `buttress` and `wood` in OBJ), and every other tree is its cylinder
mesh. `fmt="obj"` for text and named parts, the default `"ply"` for binary
with face colours.

From the command line, on a cloud that carries a `tree_id` attribute (what
`sylva trees --segment` writes):

```bash
sylva qsm-plot plot_trees.laz trees.csv --cylinders qsms/ --meshes meshes/
```

## Wood labels and wood weights

`build_plot` finds each tree's wood with `wood_points` unless told otherwise.
`wood=` also takes the wood per point of the plot, from any classifier or
from manual labels:

```python
from sylva import leaves, qsm

# Binary labels: each tree is fitted on its wood points only.
is_wood = leaves.classify_leaf_wood(cloud, method="gbs")
plot = qsm.build_plot(cloud, labels, stems, wood=is_wood)
plot = qsm.build_plot(cloud, labels, stems, wood="wood")       # attribute: 1 wood, 0 / -1 not

# Weights in [0, 1]: each tree is fitted on all its points, weighted.
_, confidence = leaves.classify_leaf_wood(cloud, method="paths", scale_radius=0.0,
                                          return_scores=True)
plot = qsm.build_plot(cloud, labels, stems, wood=confidence)
model = qsm.build_qsm(cloud[labels == 7], weights=confidence[labels == 7])   # one tree
```

A classifier that drops points makes a hard decision, and a trunk it misses
loses its measurements. With `weights=` nothing is dropped (unless it falls
below `min_weight`): every point builds the graph and the skeleton, and the
weight enters only where a radius is measured. RANSAC scores a candidate
circle by the summed weight of its inliers rather than their number, the
circle is refitted by weighted least squares, a section needs a summed
weight of `fit_min_points` to be fitted, and a circle whose inliers have a
mean weight below `min_mean_weight` (0.5) is not a measurement, so the
section takes its radius from the priors. The arc of a
section uses its confident points (weight at least 0.5), and a cylinder's
`n_points` counts its confident inliers. Weights of one everywhere give
exactly the unweighted model.

`classify_leaf_wood(..., return_scores=True)` gives a confidence to use as the
weight. For the path filter it is 1 where the filter keeps the point and
0.4 times the point's anisotropy where it drops it, so dropped points count a
little towards a circle but are never confident wood; for the graph-based
labeller it is half the label plus half the share of the shell scales at
which the point's piece was wood.

Measured with version 1.1.0, whose wood filter and cylinder stage have since
been replaced ("passage filter" below is that version's filter), on the
destructive-harvest trees (the 73 with a cloud at hand; the
[benchmark](../benchmarks/qsm.md) scores the 72 that every compared method
reconstructed; the same slice DBH and settings for every input; volume bias and
rRMSE, and per study bias / rRMSE):

| QSM input | bias | rRMSE | CCC | Momo (40) | GdtM (29) | Burt (4) |
|---|---|---|---|---|---|---|
| **passage filter (default)** | **−3.4 %** | **22.0 %** | **0.986** | −3.2 / 22.5 % | −4.4 / 23.1 % | +1.5 / 6.7 % |
| graph-based labels (`wood=` labels) | −6.2 % | 26.6 % | 0.980 | −7.8 / 27.2 % | −4.0 / 28.0 % | −7.3 / 8.5 % |
| every point, unweighted (`wood=False`) | −3.9 % | 25.6 % | 0.981 | −2.3 / 20.7 % | −7.1 / 32.5 % | +3.2 / 7.5 % |
| weighted, passage confidence | −4.3 % | 24.6 % | 0.983 | −2.2 / 19.3 % | −8.2 / 31.6 % | +2.4 / 6.6 % |
| weighted, graph-based confidence | −6.9 % | 25.0 % | 0.982 | −5.2 / 24.2 % | −9.3 / 27.9 % | −6.2 / 7.1 % |
| weighted, passage keep 1, dropped 0.45 if graph-based wood, else 0.1 | −4.3 % | 24.3 % | 0.983 | −1.9 / 18.6 % | −8.4 / 31.6 % | +2.3 / 6.5 % |
| passage filter's points, weighted by the graph-based confidence (at least 0.2) | −5.8 % | 22.6 % | 0.985 | −5.6 / 22.7 % | −6.8 / 24.4 % | −1.5 / 5.3 % |

The passage filter stays the default. Weighting all points helps the
Cameroon trees (Momo, 22.5 to 18.6-19.3 % rRMSE) and costs the leafy
Peruvian, Guyanese and Indonesian ones (GdtM, 23 to 28-32 %): the points the
filter drops rejoin the graph and change the skeleton, which limb the stem
follows and how long it is, and on those big trees most radii come from the
priors rather than from circles (1-2 % of the length and about half the
volume is measured), so the weights have little to act on. Keeping the filter's graph and
weighting its points by the graph-based confidence changes little (22.6 %).
Weights earn their place where foliage sheathes a well-scanned stem: on a
0.15 m stem wrapped to 7 m in leaves (weights 0.9 bark, 0.1 foliage) the
weighted model is within 10 % of the true volume where the unweighted one
is over 30 % above it. Binary labels are the way to bring in a better
classification than Sylva's, manual labels for instance; the graph-based
labels, though more accurate as labels, drop wood the QSM needs.

### Weights from reflectance and pulse deviation

A scanner records more than a position. At the wavelength of a
near-infrared instrument bark returns more than foliage, and an echo from
several small surfaces at once is misshapen (RIEGL's `deviation`) where one
from a single surface is not. `leaves.radiometric_weights` turns the two
attributes into a weight per point, to use as above:

```python
w = leaves.radiometric_weights(tree, reflectance=(-9.0, -4.5), floor=0.2)
model = qsm.build_qsm(tree, weights=w)

# Or beside the geometry: the classifier's confidence times the radiometric weight.
_, confidence = leaves.classify_leaf_wood(tree, method="paths", scale_radius=0.0, return_scores=True)
model = qsm.build_qsm(tree, weights=confidence * w)
```

The weight is 0 at or below the low end of the reflectance range, 1 at or
above the high end and linear between (for `deviation=(low, high)` the
other way round), and `floor` keeps the darkest point counting a little.
The use of the two attributes follows the forestry workflow of LIS Pro 3D
([references](../references.md)), which filters and weights by them.

The ranges have no default, because they belong to the instrument, the
export and the stand, and a range read off another plot can leave a model
with no measured stem (a circle needs a mean weight of 0.5,
`min_mean_weight`). On two TERN plots, joining each scan's attributes to
the geometric leaf/wood labels of the plot's trees:

| | Litchfield (savanna, fire-scarred stems; RIEGL VZ-2000i) | Wombat (wet eucalypt forest; VZ-400i) |
|---|---|---|
| reflectance of stem points, 0.5–3 m: lower quartile, median | −20.0, −16.7 dB | −4.6, −2.5 dB |
| reflectance of points labelled leaf: median | −20.6 dB | −8.8 dB |
| stem points against leaf-labelled points, AUC of the reflectance | 0.78 | 0.87 |
| the same for the deviation | 0.52 | 0.57 |
| kept at the stems' lower quartile: stem points, leaf-labelled points | 75 %, 39 % | 75 %, 8 % |

(Three scans at Litchfield and one at Wombat, 4.4 and 2.2 million tree
points. The labels are Sylva's own geometric ones and not a ground truth;
the stem points, below the crown, are close to one. The exports had already
been cut at a deviation of 12.) The threshold of −7 dB that suits one
published example would remove every tree point of the Litchfield scans,
and the two plots' stems are 14 dB apart. So:

- read the range off the plot: the reflectance of the points on the stems
  below the crown gives the high end (their lower quartile, say), that of
  the foliage the low end;
- expect the reflectance to help where bark is bright against the foliage
  (Wombat) and little where it is not (Litchfield);
- do not expect the deviation to add much to an export already filtered by
  it.

No destructive data set at hand carries these attributes, so what the
weights do to volume is not measured. The table above on weighting applies:
weights act where a radius is measured, and a QSM is hurt more by missing
wood than by stray leaves.

## How fine does the cloud have to be?

Fine enough that the rings are resolved. A radius is measured where a
section holds 30 points on a circle at least five times wider than their
scatter about it, and wider still for an arc under half the circle, so the
finer the cloud and the lower its noise, the thinner the branches that are
measured; everything else takes its radius from the taper of its axis and
from the length of branch it carries. On a cloud thinned to a few
centimetres the stem and the main limbs are still measured and the crown is
not.

Two settings follow the cloud's median point spacing (`spacing_scale`, 0 to
switch it off): the circle band is at least 1.5 spacings and the shells at
least four spacings long. Past 2.5 cm spacing the radius is a power mean of
the distances to the section's centre instead of a circle fit
(`radius_power`, after raycloudtools' `rayextract trees`;
[Devereux et al. 2026](../references.md)). The centre is that of the
least-squares circle through the section, which has to pass the tests
above, and the node moves onto it; a section without such a circle is not
measured.

The 72 destructively harvested trees of the [benchmark](../benchmarks/qsm.md),
with each cloud thinned before the wood filter:

| thinned to | volume bias | rRMSE | CCC | DBH rRMSE |
|---|---|---|---|---|
| 2 cm (the benchmark) | −0.2 % | 14.4 % | 0.994 | 11.4 % |
| 3 cm | −0.3 % | 15.2 % | 0.994 | 17.6 % |
| 5 cm | +0.6 % | 18.0 % | 0.991 | 12.8 % |

The DBH figure at 3 cm is one buttressed tree read 79 cm too wide (238 cm
against 160): below its lowest section a stem takes that section's radius,
and on a buttressed base the lowest section is a circle around the flanges.
The other 71 trees give 11 %. The volume figure at 3 cm holds one tree read
24 % low, whose trunk is fluted below and thinly sampled above
([benchmark](../benchmarks/qsm.md#sections-that-are-not-circles-and-sections-in-pieces)).

Those are large trees, whose volume is mostly trunk and limbs. On eight
simulated leafy trees of 9 to 30 m (`synthetic.tree_model`, scanned from
three positions with 5 mm of range noise), the total volume is within 6 %
(rRMSE) of the exact one at 1 cm and within 7 % at 3 cm. With the wood
points of the 1 cm cloud thinned to 5 cm the median tree is right (1.01 of
the truth) and the spread is wide (41 %): one small tree, with six of its
stem's 126 sections measured, reads twice its volume, because an unmeasured
stem thins as slowly as a branch does. With the cloud thinned to 5 cm before
the wood filter, which then keeps half as many points, three of the eight
(8 to 18 m tall, 25 to 30 cm DBH) have no measured section at all and so no
radius to start from: two come out with stems as thin as twigs and one at
`max_radius`. `measured_length` is zero for such a model; do not use it. On
eight more with elliptical, fissured and buttressed stems, scanned from one
to three positions and with ground left around the base, it is within 5 % at
1 cm and 13 % at 3 cm, with the axes of the wood over 5 cm in radius a
median 1 cm from the true ones.

It is still better to fit on the full-resolution points. `build_plot` warns
when the median model was hardly fitted at all, and `measured_length` (with
`measured_volume`) in `PlotQSMs.table` reports it per tree: values near 1
mean the cylinders follow the points, values near 0 mean they follow the
priors.

## Buttresses

A cylinder cannot follow a buttressed base. At 1.3 m a large tropical tree can
be a star of flanges that a circle explains only a fraction of, so the QSM
either misses the flanges or spans the gaps between them. Sylva finds
buttresses, then rebuilds them as a closed mesh (the
[buttress notebook](../examples/18_buttress.ipynb) runs all of this on two real
trees, one flanged and one round):

```python
from sylva import qsm, trees

b = trees.detect_buttress(tree)                 # tree: one tree's points with "height"
if b["buttressed"]:
    base = qsm.buttress_mesh(tree, b["centre"], top=b["top"])
    model = model.above(base.top_z)             # the cylinders start at the buttress top
    volume = base.total_volume(model)           # mesh below the top + cylinders above it
    base.fuse(model).to_ply("tree.ply")         # both as one mesh of the whole tree
```

Below the top the base is the mesh's, and the cylinders start where it ends.
Fitted from the ground, a stem's cylinders begin on a flange and follow it up
to the trunk: on 12 of 33 buttressed harvest trees they start more than a
stem radius from the trunk, by up to 1.7 m. Cut at the top (`QSM.above`),
they start within a tenth of a metre of the trunk's centre in the median, and
the model's DBH becomes the diameter 1.3 m above the buttress, which agrees
better with the field DBH of those trees (12 % rRMSE against 14 %).
`qsm.build_plot(..., buttress=True)` does all of this for every tree it
flags.

**Detection** (`trees.detect_buttress`) uses only bark-like points: locally
planar, with a near-horizontal normal. Flanges and round bark are both
vertical surfaces, while grass, shrubs and resprouts clumped around a stem are
not. Two signals then decide:

- how much of the base a circle explains, compared with the round stem higher
  up;
- how many ridges there are: angles around the stem where protrusions persist
  through the lowest metre. Neighbouring flanges are split where persistence
  dips between them.

The top is the lowest height from which a circle explains the stem again
and next to no bark stands out beyond it: thin flanges leave most of a slice
on the circle while they still reach out from it.
Some trunks are fluted or flanged as far up as is looked at (6 m), so that no
slice is round and there is nothing for a circle to explain again; on four of
the 33 buttressed harvest trees that put the top at 1.0 to 3.1 m while the
base went on narrowing to about 4 m. For such a trunk the top is the lowest
height from which the bark reaches no further from the centre than it does
over the highest metre, which is where the base stops narrowing.

On 97 harvest trees labelled by eye (Cameroon, Peru, Guyana, Indonesia and
Wytham), it finds 28 of 29 buttressed trees with no false alarms, whether the
points come at 1 or 2 cm. On the 40 largest trees of the Litchfield savanna,
which have no buttresses, it calls 2 buttressed. Both are dense shrub clumps
pressed against the stem.

**Meshing** (`qsm.buttress_mesh`) rebuilds the base volumetrically, so any
shape works:

- Thin slices are rasterised, and a morphological closing plus a flood fill
  gives the solid cross-section.
- Slices are built from the top down. The part of a slice kept is the part
  connected to the section above, and the section above stands in wherever
  the slice shows no bark, so the core carries down where near the ground
  only the outsides of the flanges were seen. Where the slice does show bark
  nearer the centre, the section above is not carried past it: a leaning
  stem moves on from slice to slice, and carried down whole its sections
  would pile up (a stem drifting 21 cm over 6 m came out 11 to 15 % too
  large).
- The outline is moved in from the outer edge of the band of points to its
  middle, where half the points lie on either side. Range noise, rough bark
  and a misfit between scan positions make that band wider than a raster
  cell, and its outer edge reads a round stem about 5 % large with 5 mm of
  noise.
- A section may widen by no more than `max_flare` metres per metre of drop
  (default 1.0, that is 45°). Flanges flare well within that. Without it, a
  single scan line lying on the ground and ringing the stem encloses
  everything inside it when the outline is filled, and the base comes out
  wearing a slab: on one tropical tree that was 6.6 m² of ground at the foot
  of a 3.2 m² base, 13 % of the buttress volume.
- Where an outline stays open, the seen bark is kept, thickened to the closing
  radius, plus a circle where the points form a good arc.

The stacked sections become a watertight surface (surface nets, [Gibson
1998](../references.md)), closed where
the solid meets the ground and the edge of its raster. A few edges are shared
by four faces where two voxels touch only corner to corner, which some tools
call non-manifold; the surface is still closed, and the volume it encloses
agrees with the reported one. The volume itself is the sum of the slice areas.

**Fusing** (`Buttress.fuse`) puts the base and the cylinders in one mesh of the
whole stem. The buttress replaces the wood below its top: `QSM.above(top_z)`
cuts the model at that plane, cutting through any cylinder that crosses it, and
the two surfaces meet there, so nothing is counted twice and the volume is the
one `total_volume` reports:

```python
fused = base.fuse(model, contiguous=True)
fused.volume, fused.buttress_volume, fused.wood_volume
fused.to_obj("tree.obj")        # objects "buttress" and "wood"
fused.to_ply("tree.ply")        # one mesh, the base in bark brown
```

The two parts stay watertight and separately labelled (`fused.part` per face)
rather than being welded into a single shell: a boolean union of a flanged base
and a few thousand tubes is not something a triangle mesh survives cleanly, and
the seam at the top plane is where the two volumes already meet.

**When to use it.** Only where `detect_buttress` says so, never on every
tree: on a round stem the mesh seldom finds a top, runs to `max_height` and
takes in the lowest branches (on 99 temperate and eucalypt trees without
buttresses, volume bias went from −5 % and −8 % to +34 % and +43 %).

On simulated trees whose base volume is exact, cylinders read a buttressed
base at 0.40 to 0.84 of its volume and the mesh at 1.02 to 1.03 where the
flanges are seen all round, so the whole tree goes from 0.73–0.96 of its
volume to 0.99–1.01. Bases with six and eight long flanges scanned from two
and four positions read 1.17 and 1.30: the notches between the flanges are
not seen, and are closed over. A round stem reads 1.02, leaning or not.

On the 33 of the 72 harvested tropical trees that the detector flags,
cylinders alone have a −1.4 % volume bias and 13.2 % rRMSE, and with the
mesh below the top +3.3 % and 13.2 %; on the 7 flagged of 26 in Guyana,
+9.4 % becomes +14.0 %, while the median absolute log ratio falls from 0.078
to 0.034. Against felled trees the mesh therefore does not improve on the
cylinders of version 2.2, whose lowest sections already ring the flanges.
Whether the published felled volumes include the stump below the cut is not
recorded, which bears on exactly this comparison. Use the mesh for the shape
of the base and for a tree whose flanges the cylinders visibly miss.
