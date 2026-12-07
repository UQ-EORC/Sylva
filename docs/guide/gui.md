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
- **Trees** (below): the stems of the selected layer, once detected. A click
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

| Tool | Result |
|---|---|
| Ground and heights | `classification` (2 for ground) and `height` attributes; a terrain model, which can be exported |
| Detect stems | stems with their diameters, drawn in the view and listed in the table |
| Segment trees | a `tree_id` attribute (0 for no tree) and the tree heights |
| Run all steps | the three above, one after another |
| Voxel downsample, random subsample, remove outliers | a new layer |
| Crop to circle, filter | a new layer; the filter takes an attribute expression such as `height > 2 & classification != 2` |

These call the functions described in [Plot workflow](quickstart.md),
[Trees and crowns](trees.md) and [Masking](masking.md), with the same
defaults. Steps run in the background, one at a time, and the interface
stays usable meanwhile. Layers are saved as LAS, LAZ, PLY or text; the tree
table as CSV; terrain and canopy height models as GeoTIFF or ASCII grids;
the view as a PNG.

A cloud larger than the display budget (20 million points a layer by
default, set under *Display*) is thinned at random for display only:
processing always uses every point.

## Images without a window

`--render` draws the scene to a PNG and exits, with no window, which suits
remote machines and scripted figures. `--process` runs the plot workflow on
each cloud first:

```bash
sylva-gui plot.laz --process --render plot.png --size 2400x1600 --view top --ortho --colour tree_id
```

## Scope

The viewer covers single clouds and the plot workflow. Coregistration,
QSMs, voxels, change detection and the airborne tools are available from
Python and the `sylva` command.
