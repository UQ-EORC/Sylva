# Desktop viewer

`sylva-gui` is a desktop application over the Sylva core: point clouds are
opened as layers, viewed in 3-D, and processed from panels rather than from
Python or the command line. It is written in Rust and calls the core
directly, so its results are those of the library.

![The viewer with a segmented synthetic plot](img/gui.png)

## Running it

The viewer is built from the repository; it needs the Rust toolchain only:

```bash
cargo run --release -p sylva-gui -- plot.laz
cargo install --path crates/sylva-gui      # installs the sylva-gui command
sylva-gui --demo                            # a small synthetic plot
```

Files can also be opened from the File menu or dropped on the window.

## The window

- **Layers** (left): every cloud is a layer that can be hidden, selected or
  removed. The selected layer is the one the tools apply to.
- **Appearance and display** (left): colour by elevation, RGB or any
  attribute, as a colour ramp with a range or as labels (tree ids, classes);
  point size, eye-dome lighting and background.
- **Tools** (right): the processing steps, each with its main parameters.
- **Results** (below): the tree table, structure models, charts and coregistration of the selected layer. A click
  on a row turns the camera to the tree; the headings order the table.
- **Messages**: the last message is shown in the status bar, and a click on
  it opens the whole list.

| Action | Control |
|---|---|
| Turn | drag |
| Pan | right-drag, middle-drag or Shift-drag |
| Zoom | scroll or pinch |
| Set the pivot | double-click a point |
| Select a point | click |
| Fit everything, top view | `F`, `T` |
| Clear the selection | `Esc` |

A click on a point lists its coordinates and attributes; with *Measure* on,
two clicks give the distance between two points (3-D, horizontal and
vertical).

## Processing

The tools apply to the selected layer and call the functions described in
the other guides, with the same defaults. Steps run in the background, one
at a time, and the interface stays usable meanwhile.

| Tool | Result |
|---|---|
| Ground and heights | `classification` (2 for ground) and `height` attributes; a terrain model, which can be exported |
| Detect stems | stems with their diameters, drawn in the view and listed in the table |
| Segment trees | a `tree_id` attribute (0 for no tree) and the tree heights |
| Run all steps | the three above, one after another |
| Structure models (QSM) | a cylinder model of every segmented tree, or of the whole layer where it has no tree labels; drawn as meshes and listed with their volumes |
| Separate leaves and wood | a `wood` attribute (1 for wood), tree by tree |
| Leaf angle distribution | a chart of leaf inclination with its mean, beta parameters and nearest de Wit type |
| Plant area profile | a chart of plant area density against height, with the plant area index |
| Crown metrics | crown area, width and base height, added to the tree table |
| Place leaves on the models | leaves on the structure models, from the leaf points (`wood` = 0) and their angles; drawn, and exported as OBJ |
| Gap probability and plant area | charts of gap probability by zenith and of plant area volume density, with effective PAI (hinge, linear, weighted, Miller), clumping, cover and canopy height; needs pulse data |
| Hemispherical image | the image the scanner would have taken, saved as PNG; needs pulse data |
| Ray-traced voxels | the sampled voxels as a new layer (`pad_fpl`, `transmittance`, `num_beams`, `num_hits`), their mean profile, and the voxel file; needs pulse data |
| Tree change | survivors, deaths and recruits between this layer and a later epoch, increments with their uncertainty, the plot summary, and the change of the structure models where both layers have them |
| Align to target (ICP) | a new layer, moved onto the target layer; the two must already be roughly aligned |
| Apply matrix file, merge visible layers | a new layer; a merged layer carries a `scan_id` attribute |
| Cloud distance | a `c2c_distance` attribute: distance to the nearest point of another layer |
| M3C2 | `m3c2_distance`, `m3c2_lod` and `m3c2_significant` attributes between two epochs |
| Scan quality | a `stem_residual` attribute and a chart of the spread on the stems, with the offset of each scan where the layer has a `scan_id` |
| Voxel downsample, random subsample, remove outliers | a new layer |
| Crop to circle, filter | a new layer; the filter takes an attribute expression such as `height > 2 & classification != 2` |

See [Plot workflow](quickstart.md), [Trees and crowns](trees.md),
[QSMs](qsm.md), [Leaves on a QSM](leaves.md), [Change detection](change.md),
[Scan quality](quality.md) and [Masking](masking.md) for the methods.

The lower panel holds the results of the selected layer in tabs: the tree
table, the structure models, the charts and the coregistration. Layers are
saved as LAS, LAZ, PLY or text; tables and chart values as CSV; cylinders
and meshes of the structure models into a folder; terrain and canopy height
models as GeoTIFF or ASCII grids; the view as a PNG.

A cloud larger than the display budget (20 million points a layer by
default, set under *Display*) is thinned at random for display only:
processing always uses every point.

## Editing the segmentation

Everything after the segmentation (heights, crowns, structure models,
leaves, change) rests on the tree labels, so they can be corrected by hand.
*Edit segmentation* in the menu bar opens the editor on the selected layer,
which is then coloured by `tree_id`. A layer with no labels can be
segmented this way from nothing.

| Action | Control |
|---|---|
| Select points | draw round them with the left button; Shift adds to the selection |
| Turn, slide and zoom the view | right-drag, middle-drag (or Shift and right-drag), scroll |
| Take a tree as the target | Ctrl-click one of its points, or type its number; *New tree* takes the first free number |
| Restrict the lasso to one tree | click one of its points, and choose *tree* under *A lasso takes* |
| Give the selection to the target | Enter, or *Assign* |
| Give the selection to no tree | Delete, or *Unassign* |
| Merge one tree into the target | *Merge* |
| Undo, redo | Ctrl+Z, Ctrl+Y |
| Clear the selection | Esc |

A lasso takes every point under it whatever its depth, shown or not, so
the restriction to unassigned points or to one tree, and *Show only the
target and unassigned points*, are what keep an edit to the points meant.
The processing tools are off while editing.

*Finish editing* brings the tree table up to date: a tree left without
points is dropped, a new tree gets a stem position and, where the points
near breast height allow a circle, a diameter, and heights and point counts
are taken afresh. Structure models, leaves, crown metrics and tree change
computed from the old labels are cleared, to be computed again. The `wood`
attribute is kept but was separated tree by tree, so it should be computed
again as well. The labels are saved with the layer (*File > Save layer
as*).

## Pulse data

Gap probability, hemispherical images and ray-traced voxels need the
pulses, not only the points: where each pulse was fired from and which way
it went, including those that returned nothing. A shots file (`.parquet`)
opens as pulses; *File > Open ray cloud as pulses* reads a point file that
carries the start of every ray. A layer of pulses shows their echoes as
points, and the *Pulse data* tools appear for it. Heights for the echoes
come from *Ground and heights* on that layer.

*File > Read RIEGL scan as pulses* reads `.rxp` scans through RiVLib, which
must be installed (see [RIEGL formats](../install.md)). Every pulse fired is
kept with its echoes, and the pulses that returned nothing are recovered
from the timing and geometry of those that did. Three settings matter:

- *Sweep from zenith*: the first and last zenith of the mirror sweep, from
  the scan pattern (30 to 130 degrees is common). Left out, each line is
  taken to end at its outermost return, and the pulses into open sky beyond
  it are lost, which biases gap probability low near the zenith.
- *Keep every n-th pulse fired*: thins the scan, counting the pulses fired
  whether or not they returned.
- *Matrix file*: a 4x4 matrix that places the scan, such as its SOP from the
  project or the `.dat` of a coregistration. Without one the pulses stay in
  the scanner's own frame, which is level only if the scanner was; a scan
  taken on a tilt mount needs its matrix before heights mean anything.

The message written when the scan is read gives the mirror lines found, the
zenith limits and step, and how many pulses without a return were recovered
within the lines and beyond their ends. From the command line, `--pulses`
reads the files given as pulses:

```bash
sylva-gui ScanPos001/scan.rxp --pulses --sweep 30,130 --matrix ScanPos001.DAT --pulse-stride 4
```

The grid of *Ray-traced voxels* covers the echoes within a set range of the
scanner (50 m unless changed): a real scan has stray echoes hundreds of
metres away, and a grid stretched to them is mostly empty.

A layer of points alone can be turned into pulses in two ways, both from a
scanner position (typed, or 1.6 m above a selected point): *Treat as one
scan* takes every point as an echo of a pulse from there, which suits a
single scan in its scanner's frame but knows no pulse without a return, so
gap probabilities are biased low; *Simulate a scan* scans the cloud on an
angular grid and keeps the pulses that meet nothing, which suits trials
and teaching rather than measurement.

## Coregistration

*File > Coregister scans* registers the scan positions of a survey to one
another, as [`sylva coreg`](cli.md) does. The scans are chosen as a RiSCAN
PRO project or scanner `.PROJ` folder (which also supplies the levelling,
the reflective targets and rough positions it records), as one file per
scan position, or as a simulated survey for trying the tool. Progress is
written to the messages. The registered scans are merged into a new layer
coloured by scan, with the scanner positions marked and the pairs drawn
between them (green where accepted, red where rejected). The
*Coregistration* tab lists the scans and the report, and *Save transforms*
writes `transforms.json`, `report.txt` and one matrix per scan. *Save HTML
report* writes a single HTML file with a map of the survey, the scans, and
the pairs from worst to best, which needs no other file to read.

## Images without a window

`--render` draws the scene to a PNG and exits, with no window, which suits
remote machines and scripted figures. `--process` runs the plot workflow on
each cloud first, `--analyse` the analyses after it, and `--survey`
coregisters a project:

```bash
sylva-gui plot.laz --process --render plot.png --size 2400x1600 --view top --ortho --colour tree_id
sylva-gui plot.laz --analyse --models-only --render models.png
sylva-gui --survey 2024-05-01.PROJ --render survey.png --view top --ortho
```

## Scope

The viewer covers the terrestrial tools. Pooling the gap profiles of several
scan positions, occlusion change between epochs, and the airborne and
fusion tools are available from Python and the `sylva` command.
