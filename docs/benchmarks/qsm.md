# QSM benchmarks

## Destructive harvest

Single-tree QSMs are scored against felled-tree
volumes: the 72 trees that every compared method reconstructed, from [Momo Takoudjou et al. (2018)](../references.md), [Gonzalez de
Tanago et al. (2018)](../references.md) and [Burt et al. (2021)](../references.md), with wood density assigned per tree and agreement statistics computed
the same way for every method; rayextract is raycloudtools' tree
reconstruction ([Devereux et al. 2026](../references.md)):

| method | volume bias | rRMSE | CCC | DBH bias / rRMSE |
|---|---|---|---|---|
| rayextract | −11.8 % | 48.6 % | 0.920 | −23 % / 29 % |
| sylva | −0.2 % | 14.4 % | 0.994 | −1 % / 11 % |

The sylva row is the present code (version 2.3.0): by study, −1.4 % / 15.8 %
on the 40 Cameroon trees (Momo Takoudjou), +1.9 % / 13.6 % on the 28 of
Peru, Guyana and Indonesia (Gonzalez de Tanago) and −3.4 % / 6.3 % on the 4
of Burt et al. The median absolute log ratio of modelled to harvested volume
is 0.103. With the clouds thinned to 3 and 5 cm the volume rRMSE is 15.2 %
and 18.0 %
([QSM guide](../guide/qsm.md#how-fine-does-the-cloud-have-to-be)). Version
2.2.0 scored +0.5 % / 16.8 % / 0.992 on these trees; what moved it is one
fault found on a tree of this set, so the difference is not a test of
the fix ([below](#sections-that-are-not-circles-and-sections-in-pieces)).

### Trees that played no part in the rule for unmeasured radii

The rule for unmeasured radii (a cross-section area in proportion to the
length of branch carried, the width of a section's points as a ceiling, and
the test of sections that have no taper to be judged by;
[QSM guide](../guide/qsm.md#what-is-not-measured)) was chosen on simulated
trees and on the clouds of 34 felled eucalypts
([Calders et al. 2015](../references.md)), and the 72 trees above were scored
afterwards. Two further sets were scored once, after every choice was made:
65 trees of four species felled in Belgium, scanned leaf-off
([Demol et al. 2021](../references.md)), and 26 felled in Guyana
([Lau et al. 2019](../references.md)). The middle rows are the code as it
stood before that rule, with a radius in proportion to length; the rayextract
volumes are from the authors' own runs of raycloudtools on the same clouds.
The sylva rows are the present code. Version 2.2.0, for which the Belgian
and Guyanese trees were scored that one time, gave −5.1 % / 11.2 % / 0.981 /
0.076 and +9.5 % / 31.5 % / 0.962 / 0.080 on them, and −7.6 % / 18.4 % /
0.970 / 0.111 on the eucalypts. During the work on the two steps added in
2.3.0 all three sets were scored again, to see that neither step moved them,
and one variant was dropped because it inflated the volumes of every set,
these included. They are therefore no longer unseen, though no setting was
chosen on them.

| trees | method | volume bias | rRMSE | CCC | median abs. log ratio |
|---|---|---|---|---|---|
| Belgium, 65 | rayextract | −9.2 % | 15.8 % | 0.959 | 0.097 |
| | radius by length | −6.7 % | 22.4 % | 0.923 | 0.135 |
| | sylva | −4.6 % | 10.8 % | 0.983 | 0.073 |
| Guyana, 26 | rayextract | +6.3 % | 38.1 % | 0.944 | 0.104 |
| | radius by length | +6.7 % | 53.0 % | 0.903 | 0.130 |
| | sylva | +9.7 % | 31.4 % | 0.963 | 0.077 |
| Eucalypts, 34 (used in development) | rayextract | −29.4 % | 41.8 % | 0.825 | 0.296 |
| | radius by length | −17.5 % | 27.2 % | 0.933 | 0.184 |
| | sylva | −7.6 % | 17.9 % | 0.972 | 0.111 |

On the 72 large tropical trees the radius-by-length code scored −1.9 % /
16.9 %, as well as version 2.2.0 did. It did so by two errors that cancel in
trees whose volume is mostly trunk and limbs: side branches filled in at a
fifth to a half of their radius, and limbs near large forks and in foliage
filled in too thick. The smaller and finer trees of the table show the
difference.

Against the 20 simulated trees with exact wood meshes (99 leaf-off scans),
which share nothing with Sylva's own tree generator, the median volume
error is −2.8 % (radius by length: −10.1 %; rayextract on the same scans
−10.4 %). The 69 scans of trees
over 1 m³ give −2.7 % and 7.7 % rRMSE (−9.5 % and 11.0 %). Trees under 1 m³
read a median 12 % low (34 %) with a wide spread (50 %): one tree of
0.14 m³ reads twice its volume.

How the exponent was settled: on the simulated trees and on those meshes the
true radius of unmeasured wood, relative to the nearest measured section
towards the root, goes as the 0.44th to 0.52nd power of the length of branch
carried, whether that is counted as length, as tips or as points; a radius
in proportion to the longest path with an area share, the earlier rule,
gives a median 0.13 to 0.45 of the true radius. On scanned trees the same
can be asked of measured sections alone, by predicting each from a measured
section at least a metre nearer the root: the square root gives a median
0.92 to 1.00 of the measured radius on the eucalypts, the 72 tropical trees
and the simulated scans, the proportional rule 0.59 to 0.85.

Earlier versions in the same run: 2.2.0 scores +0.5 % / 16.8 % / 0.992,
2.1.0 −2.7 % / 18.4 % / 0.991 and
2.0.0 +0.1 % / 25.6 % / 0.982, and 1.1.0, before the cylinder stage and the
wood filter were rewritten, −2.0 % / 24.1 % / 0.984. **The last three figures
flatter the models.** Up to 2.1.0 a node without an accepted circle sat at
the mean of its points, and the skeleton began at the lowest patch of
points near the base, so the stems of large trees stepped sideways and back
and ran along the ground before turning up: the largest carried two to
four times their stem's real length in the lowest metre. That excess stood
in for the crown limbs, which are seen from below over less than half their
ring and were not measured at all. With the nodes placed as they are now
and the limbs still unmeasured (`min_arc_deg=180`), the same trees score
−18 % / 41 %; measuring the limbs from the arcs that were seen brings them
to the row above.

Against the points themselves, on 71 of the trees (the cylinders of 5 cm
radius and more, each against the points within its length): the surface
lies a median 1.2 to 1.6 cm from the points (2.1.0: 2.4 to 4.4 cm), the
axis 1.8 cm from the centre of the ring of points (2.6 to 5.2 cm),
and consecutive cylinders of 20 cm radius and more turn a median 0.7°
(6.5°). Of the turns between cylinders of 5 cm and more, 11 % exceed 20°
(17.5 %). Of the length of cylinders over 20 cm in radius 74 % is measured,
of those from 10 to 20 cm 55 %, and of those from 5 to 10 cm 30 % (2.2.0:
69, 50 and 25 %).

The settings were chosen on simulated trees and the eucalypts before these
trees were scored. On the 72 trees `noise_ratio` of 1.2 and 2 gives 14.4 and
15.7 % rRMSE and `min_snr` of 4 and 6 give 15.7 and 16.8 %, with the bias
moving from +2 % to −3 %; `width_slack` of 1 and 2 give 15.4 and 14.5 %
(16.6 % without the ceiling) and `pipe_excess` of 2 and 4 give 14.8 and
14.9 % (16.5 % without the test). The remaining scatter
is mostly in co-dominant Peruvian trees whose second limb is barely
sampled, where the radius of an unmeasured limb has to be inferred from
the length it carries. DBH reads with 11.4 % rRMSE (2.2.0: 13.3 %; 2.1.0:
11.8 %): on a buttressed base the lowest sections are circles around
the flanges, and the stem below them takes their radius. For single trees,
never cap or anchor stem radii on
a breast-height slice: at 1.3 m the big tropical trees are 3 m-wide
buttress stars where a circle explains 15 % of the points. (On plots the
cap and the stem table are what keep unanchored leafy stems to size; see
the [QSM guide](../guide/qsm.md).)

### Sections that are not circles, and sections in pieces

Version 2.3.0 adds two steps to the cylinder stage, both on by default
([QSM guide](../guide/qsm.md#what-is-not-measured)); with both switched off
the models are those of 2.2.0 to the last digit.

*Outlines* (`outline_sections`). One tree of the 72, MDD07_010, read 28 %
high in 2.2.0. Its trunk is three-lobed for 14 m, the few circles accepted
there run through the flat flank between two lobes, and they set the radius
of all the trunk below them. A stem section that is seen all round and is
not a circle now takes the radius of the circle with the area inside its
outline. **The fault was found on this benchmark, so the benchmark cannot
test the fix.** The rule and its constants were settled on eight simulated
trees with fluted trunks (three to six lobes, 12 to 35 % deep, one to four
scan positions), whose whole volume is read with 11 % rRMSE at 1 cm and
12 % at 3 cm where circles give 18 and 19 %; that set is a development
set too. Of the eight, one seen from a single position gets no outline and
reads 19 % high, and one with its surface fissured 1.5 cm deep, seen from two,
keeps its circles and reads 24 % low.

On the 72 trees the step moves ten by more than 1 %: −0.2 % bias and 14.4 %
rRMSE against +0.7 % and 17.0 % without it, DBH 11.4 % against 13.8 %. Most
of that is two Peruvian trees: MDD07_010 goes from +28 % to −8 %, and
MDD06_007 from −23 % to −14 %. Without MDD07_010 the other 71 give 14.6 %
with the step and 16.0 % without. With the clouds thinned to 3 cm the set
reads 15.2 % (14.5 % without the step) and at 5 cm 18.0 % (19.2 %): at 3 cm
MDD07_010 goes from +15 % to −24 %, because the round trunk above its
flutes is thinly sampled and read too thin, which the wide base had hidden.
The sets without fluted trunks hardly move: the Belgian trees −4.6 % and
10.8 % (−4.7 % and 10.8 % without the step), the Guyanese +9.7 % and 31.4 %
(+9.4 % and 31.7 %), the eucalypts −7.6 % and 17.9 % (−8.1 % and 18.2 %),
and the simulated trees with round stems 5.3 % at 1 cm and 6.5 % at 3 cm
either way. On eight more with elliptical, fissured and buttressed stems
the figure at 1 cm is 5.4 % either way and at 3 cm 12.6 % with the step
against 10.9 %: one small savanna tree reads 0.81 of its volume instead of
0.94, its stem read better and the excess that had stood in for branches
read too thin gone.

*Sections in pieces* (`ring_sections`). Looking again for the sections that
came apart into pieces measures 61 % of the length of wood over 10 cm in
radius on the 72 trees instead of 58 % (62 % with the outlines as well),
and leaves the agreement where it was: with the step and without outlines +0.7 % and 17.0 % rRMSE (2.2.0:
+0.5 % and 16.8 %), 14.5 and 19.2 % at 3 and 5 cm (15.0 and 19.4 %), −4.7 %
and 10.8 % on the Belgian trees, +9.4 % and 31.7 % on the Guyanese, −8.1 %
and 18.2 % on the eucalypts. What it adds is radii that are measured where
they were inferred before, not accuracy.

Fitting on other wood inputs (graph-based labels, and all points weighted by
a wood confidence) was scored the same way with version 1.1.0 on the 73 trees with a cloud at
hand (one more than above: that tree is left out of the method comparison
because rayextract did not reconstruct it); none beat
the passage filter (22.0 % rRMSE on that set, against 22.6-26.6 %); the
table is in the [QSM guide](../guide/qsm.md#wood-labels-and-wood-weights).

## CHERLET plots against raycloudtools

On the CHERLET plots, per matched tree, sylva / raycloudtools volume medians
(measured with version 1.0.0, before the cylinder stage and the wood filter
were replaced) are Wytham 0.78 (0.86 for trees over 20 cm DBH; plot totals 126 vs 126 m³),
Ofental 0.69 (totals 74 vs 60 m³), Litchfield 0.38 (0.85 over 20 cm; totals
17 vs 22 m³) and Robson 0.19. Against the earlier chain-prior model the
plots gained ten times as many cylinders per tree and branch orders 4–5
instead of 1–3. QSM DBH agrees with the detected DBH to within ~15 % on
the temperate plots; on the rainforest saplings the wood filter of that
version lowered it (Litchfield 0.72, Robson 0.49). The big Robson trees that sylva models at a
tenth of rayextract's volume are detection failures (a 0.08 m stem
candidate on a 0.8 m tree) and truncated segments, not QSM ones. Segmentation
leaves points below 0.5 m unassigned unless they sit within 1 m (1.5 DBH)
of their tree's base (`segment_trees(low_height=, low_radius=)`): the
graph otherwise reaches ground remnants, litter and understorey along the
surface and the QSM models them as fat horizontal cylinders (a Wytham oak
lost 0.4 of 2.7 m³ that way); the rule does not change the detection
scores. The Robson gap is the single-scan rainforest crowns and trunks:
where a trunk is sparsely sampled the anisotropy wood filter keeps few of
its points, the stem goes unmeasured and its radius comes from the prior.
