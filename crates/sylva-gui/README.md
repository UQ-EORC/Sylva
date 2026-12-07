# sylva-gui

A desktop viewer and processing interface for laser scanning point clouds,
built on [`sylva-rs`](https://crates.io/crates/sylva-rs). It is written in
Rust with [egui](https://github.com/emilk/egui) and
[wgpu](https://wgpu.rs), and calls the Sylva core directly, so every result
is the one the library and the `sylva` command give.

```bash
cargo run --release -p sylva-gui -- plot.laz      # from the repository
cargo install --path crates/sylva-gui             # or install the sylva-gui command
sylva-gui plot.laz other.ply
sylva-gui --demo                                   # a small synthetic plot
```

## What it does

- **View**: LAS, LAZ, PLY, text, and RIEGL `.rxp` and `.rdbx` clouds as
  layers; colour by elevation, RGB, or any attribute, as a ramp or as labels;
  eye-dome lighting; perspective and orthographic views; point picking with
  the attributes of the point; distance measurement.
- **Process**: ground classification (cloth simulation or progressive
  morphological filter) and heights above a terrain model; stem detection
  with diameters; tree segmentation with tree heights; voxel and random
  subsampling; outlier removal; cropping to a circle; filtering by an
  attribute expression. Steps run off the interface thread, one after
  another.
- **Results**: stems drawn in the view and listed in a table that can be
  ordered and exported as CSV; terrain and canopy height models exported as
  GeoTIFF or ASCII grids; layers saved as LAS, LAZ, PLY or text; the view
  exported as a PNG.

Clouds larger than the display budget (20 million points a layer by default)
are thinned at random for display only: processing always uses every point.

## Controls

| Action | Control |
|---|---|
| Turn | drag |
| Pan | right-drag, middle-drag or Shift-drag |
| Zoom | scroll or pinch |
| Set the pivot | double-click a point |
| Select a point | click |
| Fit everything, top view | `F`, `T` |
| Clear the selection | `Esc` |

## Without a window

`--render` draws the scene to an image and exits, which suits remote
machines and scripted figures; `--process` runs the plot workflow first:

```bash
sylva-gui plot.laz --process --render plot.png --size 2400x1600 --view top --ortho --colour tree_id
```

`sylva-gui --help` lists every option.

Licence: GPL-3.0-or-later. To cite Sylva, see the
[citation](https://github.com/UQ-EORC/Sylva#citation) in the repository.
