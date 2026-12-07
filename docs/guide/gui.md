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
writes `transforms.json`, `report.txt` and one matrix per scan.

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

The viewer covers the terrestrial tools that work on point clouds. Pulse
data and what is computed from it (ray-traced voxels, gap fraction and the
indices derived from it, hemispherical images), tree-by-tree change between
epochs, leaves placed on a structure model, and the airborne and fusion
tools are available from Python and the `sylva` command.
