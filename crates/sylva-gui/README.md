# sylva-gui

A desktop viewer and processing interface for laser scanning point clouds,
built on [`sylva-rs`](https://crates.io/crates/sylva-rs). It is written in
Rust with [egui](https://github.com/emilk/egui) and
[wgpu](https://wgpu.rs), and calls the Sylva core directly, so every result
is the one the library and the `sylva` command give.

Each [release of Sylva](https://github.com/UQ-EORC/Sylva/releases) carries
the viewer as a binary for Linux, macOS and Windows; unpack it and run
`sylva-gui`. Or build it:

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
- **Products as layers**: the terrain model, trees, structure models,
  leaves, charts and images of a cloud are listed under it, to show, hide,
  select and remove one by one.
- **Tools of the view**, in a bar of their own: point picking, distance
  measurement, polygons drawn on the map and kept as layers (to crop to, to
  export as GeoJSON, read from shapefiles), a box to crop to, a section that
  leaves a slab of the scene in view, and a grid of tiles to cut a cloud
  into, as layers or files.
- **Distribution of a field**: a histogram of the value a layer is coloured
  by, over all its points; a range dragged out on it leaves only those
  points in view, and is made a layer of its own or splits the layer.
- **Thresholds on the tables**: the trees, structure models and tree change
  shown, counted and exported are those that pass the thresholds set (a
  diameter of at least 10 cm, a height of at most 30 m).
- **Projects**: the whole session saved to one file and opened again as it
  was left: the layers with their points, attributes and pulses, everything
  measured on them, the view, the settings of the tools and the steps that
  ran, every number bit for bit.
- **Parameter sets and debug bundles**: the settings of every tool are
  exported and imported as JSON; a debug bundle holds the steps that ran
  with their settings, the messages, the layers, their products and, if
  wanted, the points.
- **Every setting**: each tool shows its common settings and, under *All
  settings*, every setting of the library functions it calls, by the
  library's own names and with the library's explanation of each.
- **Plot workflow**: ground classification (cloth simulation or progressive
  morphological filter) and heights above a terrain model; stem detection
  with diameters, and stems added or deleted by hand; tree segmentation
  with tree heights; pruning of what is not a tree; crown metrics.
- **Coregistration**: a workspace in which the scan positions of a RiSCAN PRO
  project, a scanner `.PROJ` folder, a set of scan files or the layers shown
  are brought together: automatically from their stems and terrain, by
  reflectors and spheres found in the scans, by tie points picked in two
  views, or by hand with handles and keys, the scans moving in the view as
  they are registered. Every change can be undone. The placed scans are
  merged, the scanner positions and the accepted pairs drawn, and the
  transforms saved as `sylva coreg` writes them.
- **Structure models**: a cylinder model (QSM) of every segmented tree, or
  of a single-tree cloud, drawn as shaded meshes, with volumes in a table
  and cylinders and meshes exported.
- **Leaves, wood and canopy**: leaf and wood separation; the leaf
  inclination angle distribution; the plant area density profile.
- **Editing the segmentation**: the trees reviewed one at a time, each with
  its neighbours; points chosen with a lasso or by a click on a connected
  patch are added to the tree, moved into a neighbour, split off as a new
  tree, unassigned or dismissed as noise, with one key each, and every
  change undone or redone. The tree table follows and the results computed
  from the old labels are cleared.
- **Leaves on the models**: leaves placed on the structure models from the
  leaf points and their angles, drawn and exported.
- **Pulse data**: RIEGL `.rxp` scans read as pulses with those that
  returned nothing, shots files and ray clouds read as pulses, pulses made
  from a single scan or simulated, saved as shots files; gap probability by
  zenith and height with effective plant area, clumping and cover;
  hemispherical images; ray-traced voxels with their profile and voxel file.
- **Registration and change**: fine registration of one layer on another by
  ICP, matrix files applied, layers merged; cloud-to-cloud distance and
  M3C2 between two epochs; change tree by tree (survivors, deaths and
  recruits, increments with their uncertainty, the plot summary) and of
  the structure models; a self-contained HTML report of a coregistration.
- **Scanner positions**: those of a coregistration, of pulses, or read from
  a project folder, matrices or a table, marked and named in the view, with
  the view from each.
- **Scan quality**: range noise and the offset of each scan, from the stems.
- **Batch jobs**: the same steps on many files, from cropping, filtering and
  thinning to the structure models, one after another, each
  read, processed, written and closed before the next; a batch is saved
  with its settings as one file, run with `--batch`, or copied as a shell
  script of `sylva` commands.
- **Commands**: a *Command* button on each tool that has one copies the
  `sylva` command that does the same with the settings in use, and says
  which settings the command line cannot carry.
- **Cropping to a shape**: a box whose faces are dragged in the view, or a
  polygon drawn over it, keeping what is inside or what is outside.
- **Cleaning**: voxel and random subsampling; outlier removal; cropping to a
  circle; filtering by an attribute expression.
- **Results**: tables that can be ordered and exported as CSV; charts with
  their values exported; terrain and canopy height models as GeoTIFF or
  ASCII grids; layers saved as LAS, LAZ, PLY or text; the view as a PNG.

Steps run off the interface thread, one after another.

Clouds larger than the display budget (20 million points a layer by default)
are thinned at random for display only: processing always uses every point.
While the view moves, fewer points are drawn, as many as the graphics card
draws in good time; the whole cloud returns when the view rests.

## Controls

| Action | Control |
|---|---|
| Turn | drag |
| Pan | right-drag, middle-drag or Shift-drag |
| Zoom | scroll or pinch |
| Turn the view about a point | click it |
| See a point's coordinates and attributes | click it with the *Point* tool |
| Fit everything, top view | `F`, `T` |
| Put away what a tool has under way, then the tool | `Esc` |

## Without a window

`--render` draws the scene to an image and exits, which suits remote
machines and scripted figures. `--process` runs the plot workflow first,
`--analyse` the analyses after it (structure models included), and
`--survey` coregisters a project:

```bash
sylva-gui plot.laz --process --render plot.png --size 2400x1600 --view top --ortho --colour tree_id
sylva-gui plot.laz --analyse --models-only --render models.png
sylva-gui --survey 2024-05-01.PROJ --render survey.png --view top --ortho
```

`sylva-gui --help` lists every option.

Licence: GPL-3.0-or-later. To cite Sylva, see the
[citation](https://github.com/UQ-EORC/Sylva#citation) in the repository.
