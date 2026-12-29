# Desktop viewer

`sylva-gui` is a desktop application over the Sylva core: point clouds are
opened as layers, viewed in 3-D, and processed from panels rather than from
Python or the command line. It is written in Rust and calls the core
directly, so its results are those of the library.

![The viewer with a segmented synthetic plot](img/gui.png)

## Running it

Each [release](https://github.com/UQ-EORC/Sylva/releases) carries the viewer
as a binary for Linux (x86-64 and arm64), macOS (Intel and Apple silicon)
and Windows: `sylva-gui-X.Y.Z-<platform>.tar.gz` (`.zip` for Windows), with
a file of SHA-256 sums. Unpack it and run `sylva-gui`; nothing is installed.
The binaries are not signed: on macOS, lift the quarantine of a downloaded
binary with `xattr -d com.apple.quarantine sylva-gui`; on Windows,
SmartScreen asks before the first run. On Linux the binary needs glibc 2.35
or later and uses the machine's own window system and graphics driver
(Vulkan or OpenGL).

It is also built from the repository, which needs the Rust toolchain only:

```bash
cargo run --release -p sylva-gui -- plot.laz
cargo install --path crates/sylva-gui      # installs the sylva-gui command
sylva-gui --demo                            # a small synthetic plot
```

Files can also be opened from the File menu or dropped on the window.

## The window

- **Layers** (left): every cloud is a layer that can be hidden, selected or
  removed. The selected layer is the one the tools apply to.
  What a layer holds beside its points is listed under it: the terrain model,
  the trees, the structure models, the leaves, a coregistration, a tree
  change, and each chart and image. The box of a product shows or hides it
  in the view (the terrain model, drawn as a net of lines, starts hidden); a
  click on its name selects the layer and turns the results panel to it; its
  cross removes it. Removing a product leaves the points and the attributes
  written to them (`height`, `tree_id`, `wood`) as they are.
  A click in the view takes whatever is drawn under it and nearest the eye.
  On a point it makes that point the centre the view turns about, and no
  more; the coordinates and attributes of a point are shown with the *Point*
  tool ([Tools of the view](#tools-of-the-view)). On a stem or a structure
  model it selects the tree, in the view, where its model takes the colour of
  the selection, and in the table; on a leaf, a scan position or a line of
  the terrain net, that product of its layer; on the line between two scan
  positions, the pair, which is named in the status bar with its fitness and
  residual.
  Hide the points of a layer to reach what lies within them.
  `Delete` deletes what is selected: the tree where the trees are chosen,
  its structure model alone where the models are, and otherwise the product
  chosen in the list. Whatever is removed this way or with a cross comes
  back with `Ctrl+Z` (*Edit > Undo*), on the layer that is selected, until a
  tool makes that product anew. The points of a layer are removed only with
  the layer.
- **Appearance and display** (left): colour by elevation, RGB or any
  attribute, as a colour ramp with a range or as labels (tree ids, classes);
  point size, eye-dome lighting and background.
  Under the colour settings stands the **distribution** of the value the
  layer is coloured by: a histogram over all its points (not only those on
  display), each bar in the colour its points are drawn in, with marks at
  the two ends of the colour ramp; *log* draws the bars by the logarithm of
  the count, so that the thin ends show beside the peak. Drag across the
  histogram and only the points whose value lies in that range stay in
  view, the rest being neither drawn nor clicked; the two numbers under it
  set the range exactly, and a double click or *All* shows every point
  again. On a layer of more than five million points on display the view
  follows when the drag ends, not as it moves. *As a layer* makes a layer
  of the points in the range (its ends included), and *Split* two layers,
  those in it and the rest. A point with no value (not a number) is in no
  range. The range is for looking and for these two buttons: the tools
  still work on every point of the layer.
- **Tools** (right): the processing steps, each with its main parameters
  under a heading in its own colour.
- **Results** (below): the tree table, structure models, charts and coregistration of the selected layer. A click
  on a row turns the camera to the tree; the headings order the table.
  Over the tables of trees, structure models and tree change, *Show rows
  with* sets thresholds: choose a column, at least (≥) or at most (≤), a
  value, and *Add*. Only the rows that pass every threshold are shown; the
  count and the sums beside the table (mean diameter, basal area, wood
  volume) are of those rows, and so are the tree table and the model table
  when exported, which their export buttons say. A row with no value in a
  column passes no threshold on it. A click on a threshold takes it off.
- **Messages**: the last message is shown in the status bar, and a click on
  it opens the whole list. A step that fails is also said in a banner over
  the view, which stays until dismissed.
- **Over the view**: buttons for the usual directions to look from (*Fit*,
  *Top*, from the south, east, north and west, an oblique *3D* view) and
  for orthographic projection; a scale bar, which in perspective holds at
  the pivot; and the name of the step that is running.
- **Unsaved work**: a layer that holds anything in no file carries a `*`
  after its name, and the pointer resting on the name lists what that is:
  attributes computed or labels edited, the terrain model, the tree table
  with its crown metrics, structure models, leaves, tree change, a
  coregistration, charts and images. Removing such a layer, or closing the
  window while one is open, asks first. Saving the [project](#projects)
  writes all of it and clears the mark. *File > Save layer as* (`Ctrl+S`)
  writes the points and their attributes only; each of the others is
  written by its own export (for structure models the cylinders, not the
  table or the meshes; for the tree table all of its rows, not those left
  by a threshold; where a layer has several charts or images, the project
  alone).
- **The selected layer** stays selected when a step ends on another layer,
  and so do the results shown. A new layer is selected when it is made,
  unless another was chosen in the meantime.
- **A running step** is named in the status bar and over the view, with
  the share done where the computation counts it. *Cancel* ends it at once
  as far as the interface goes: the step is reported cancelled and the steps
  queued behind it are dropped. The computation itself lets go at its next
  checkpoint, and every step has checkpoints within its loops: on a plot of
  23 million points each let go within 0.3 s of being asked, most within
  0.1 s. What cannot be interrupted is one long call: the building of the
  search tree of a cloud (1.5 s for 23 million points), the decoding of a
  block of a compressed file, a read through RiVLib. A step started before
  the cancelled computation has let go waits for it, and the status bar
  says so. A LAS or LAZ file being written when its step is cancelled is
  removed, not left holding part of the cloud.
- **Parameters** are explained where they are: rest the pointer on a
  parameter or its label to read what it is and which way to move it.
- **Processor and memory** (right of the status bar): how busy the machine
  is and how much of its memory is in use, read once a second; the pointer
  held over it shows this program's own share. The memory figure turns amber
  at 80 % of the machine's memory and red at 92 %, since a long step on a
  large plot can fill it.

| Action | Control |
|---|---|
| Turn | drag |
| Pan | right-drag, middle-drag or Shift-drag |
| Zoom | scroll or pinch |
| Turn the view about a point | click it |
| Select a stem, a structure model or another drawn product | click it |
| See a point's coordinates and attributes | click it with the *Point* tool |
| Put away what a tool has under way, then the tool | `Esc` |
| Fit everything, top view | `F`, `T` |
| Fit the view to a layer | double-click it in the list |
| Open, save the selected layer | `Ctrl+O`, `Ctrl+S` |
| Save the project | `Ctrl+Shift+S` |

The display settings (point size, lighting, background, points shown per
layer, projection, what is drawn over the scene), the layout of the window
and the last ten files opened or saved are remembered from one run to the
next; the files are listed under *File > Open recent* and on the welcome.
Options given on the command line take precedence over what was remembered.

*Help > Controls and keys* lists every control, those of the segmentation
editor among them. Under *Plot workflow* a line says where the selected
layer stands: ground and heights, stems, trees.

## Tools of the view

The bar under the menu holds the tools of the view: what a click in the view
does. One is in hand at a time, and what it offers stands beside the
buttons. `Esc` puts away what the tool has under way, and again the tool.
Dragging and scrolling move the view whichever tool is in hand.

| Tool | A click | Beside the buttons |
|---|---|---|
| *Navigate* | on a point makes it the centre of rotation; on a stem, a model or another drawn product selects it | |
| *Point* | on a point shows its coordinates and attributes under the layers and selects its tree (before the trees are segmented, a point on a stem selects that stem). From there a stem is added by hand, and the point is used as the crop centre or the scan origin | the coordinates; *Clear* |
| *Measure* | two clicks give the distance between two points: 3-D, horizontal and vertical | the distance; *Clear* |
| *Polygon* | places a corner of a polygon on the map | the layer the polygon joins; *Close*, *Undo corner*, *Import* |
| *Box* | a box is placed by dragging the squares on its faces | *Crop to box*, *keep what is outside*, *Whole layer*, *Corners* |
| *Section* | two clicks place a section line | its thickness; steps across it; *Side view*, *As a layer*, *Clear* |
| *Tiles* | | the size of a tile and its buffer; *As layers*, *Write files* |

**Polygons.** A polygon is an outline on the map: it holds everything above
and below it, and the heights of its corners say only where it is drawn. A
corner falls on the point under the pointer, or, where there is none, on the
level of the corner before it (of the centre of rotation, for the first);
seen from above (*Top*, with *Ortho*) the corners fall where they are seen.
`Backspace` takes the last corner back; `Enter`, *Close* or a double click
on the last corner closes the polygon, which joins the layer of polygons
chosen, or a new one. The layers of polygons are listed under the clouds,
each to show, hide, choose and remove. The one chosen offers *Crop the
cloud*, which keeps the points of the selected point layer that lie within
its polygons (or, with *outside*, those within none) as a new layer, and
*Export*, which writes it as GeoJSON with the heights of the corners as the
third coordinate. *Import* reads the polygons of a shapefile or a GeoJSON
file as a layer, drawn at the foot of the selected cloud; their coordinates
are taken as they are, so the file must be in the frame of the clouds.

**Box.** A box appears round the selected layer, drawn in a little at the
sides, with a square on each face (red for x, green for y, blue for z). Drag
a square to move its face along its axis; a drag anywhere else turns the
view as usual. *Corners* holds the box in numbers, *Whole layer* sets it to
the bounds of the layer, and *Crop to box* makes a new layer of what is in
it, or with *keep what is outside* of what is not.

**Section.** Two clicks place the ends of a line, and only the upright slab
of the scene within half the *thickness* of that line, between its ends,
stays in view: points, structure models, leaves and the lines drawn over
them. What the section leaves out cannot be clicked. *<* and *>* move the
section across itself by its thickness, so that successive steps neither
overlap nor leave a gap; *Side view* looks square at it without
perspective; *As a layer* makes a layer of the points of the selected layer
that lie in it; *Clear* shows the whole scene again. The section stays when
another tool is taken, so that points in it can be measured.

**Tiles.** A grid of square tiles is drawn over the selected layer. The
grid stands on whole multiples of the tile size, so the tiles of two clouds,
or of one cloud cut twice, are the same tiles. With a *buffer*, each tile
also takes the points within that distance of it, marked 1 in a `buffer`
attribute, for work near a tile's edge that needs the neighbours. *As
layers* cuts the layer into its tiles, each a layer named by its lower left
corner (up to 64 tiles); *Write files* writes each to a folder as
`<x>_<y>.laz`. A tile that none of the layer's own points lies in is not
made.

## Processing

The tools apply to the selected layer and call the functions described in
the other guides, with the same defaults except where the table says
otherwise. Steps run in the background, one at a time, and the interface
stays usable meanwhile.

Each tool shows the few settings that are changed most often. Below them,
*All settings* opens every setting the tool has: those of the library's
functions under the names they have there (`min_slices`, `max_edge`,
`understorey_height`), so that they can be looked up in the other guides and
used unchanged in Python, and the arguments the tool passes beside them.
Hovering over a name gives what the library says of it. A value the library
leaves unset reads *not set* and takes a box or a button to give; *Reset*
puts the settings of that tool back to what the application starts with. The
settings of the tools are remembered from one run to the next; *View > Reset
all tool settings* puts them all back. *File > Export settings* writes
them as a JSON file, a parameter set to keep with the results or to use on
another plot, and *Import settings* reads one back. Where a circle is cropped, where a
scanner stands and the matrix of a scan belong to the data in hand and are
not carried over.

| Tool | Result |
|---|---|
| Ground and heights | `classification` (2 for ground) and `height` attributes; a terrain model, which can be exported |
| Detect stems | stems with their diameters, drawn in the view and listed in the table. A stem must be found in five slices (*Fewest slices*), where `trees.detect_stems` asks for three: shrubs and foliage seldom give that many, and a tree whose stem is occluded or cut by the edge of the cloud may not either, so lower it where trees are missed |
| Stems by hand | a stem the detection missed is added from a point clicked on its surface with the *Point* tool (*Add a stem here*, under the point's attributes): a circle is fitted to the points within the distance given, at breast height where the layer has heights, else at the height of the point. A stem that is not a tree is deleted from the tree table (*Delete tree*): its points belong to no tree and its structure model goes. Segment the trees again after adding stems. *Undo* and *Redo* beside the table (`Ctrl+Z`, `Ctrl+Shift+Z`) take back and repeat these edits and the deletion of a single structure model, a deleted tree returning with its points and its model; detecting, segmenting or pruning the trees again starts the list afresh. Where one of these steps, or *Run all steps*, would discard stems or labels edited by hand, trees marked done, structure models, leaves or tree change, it lists them and asks first; a batch does not ask |
| Segment trees | a `tree_id` attribute (0 for no tree) and the tree heights. *Understorey height* is 10 m here, where `trees.segment_trees` has it off: low vegetation away from every stem then keeps its own points instead of flowing into the nearest tree, which matters for the structure models; it can cost a small tree its crown, so set it to 0 where the tree list matters more |
| Prune trees | the trees that are too low (3 m), too squat (a stem over 0.2 m across that is under ten diameters tall) or duplicates are removed by `trees.prune_trees`, which has the squat rule off unless `min_slenderness` is set (10 here); the rest are renumbered from 1 by decreasing diameter, and `tree_id` follows. Models and crown metrics made before are dropped, since the numbers change |
| Trees made anew | detecting or segmenting again clears the structure models, leaves, crown metrics, tree change and done marks of the trees before, as pruning does, and the message says which. Detecting leaves the `tree_id` of the points as it was, naming the trees before. Until the trees are segmented again, the steps that work tree by tree (pruning, crown metrics, structure models, separating leaves and wood, placing leaves, tree change) and the editor of the segmentation are held back |
| Run all steps | the ground, stem, segmentation and pruning steps, one after another |
| Structure models (QSM) | a cylinder model of every segmented tree, or of the whole layer where it has no tree labels; drawn as meshes and listed with their volumes. Trees lower than *Lowest tree modelled* (4 m) are left out, since stems found in shrubs fit as short, very wide cylinders, and no cylinder is wider in radius than *Widest cylinder* (0.6) times the stem diameter |
| Separate leaves and wood | a `wood` attribute (1 for wood), tree by tree |
| Leaf angle distribution | a chart of leaf inclination with its mean, beta parameters and nearest de Wit type |
| Plant area profile | a chart of plant area density against height, with the plant area index |
| Classify understorey | an `understorey` attribute (1 for the low vegetation that is in no tree): points off the ground, between 0.1 m and the height given (5 m), that carry no tree label, and, where asked, the whole of every tree lower than a height. Before the trees are segmented the stems stand in for them, and the trees' low branches count as understorey. With *Write LAS classes too*, `classification` takes 3 for the understorey and 5 for the points of the trees. The result rests on the segmentation: segment with *Understorey height* on, so that the low vegetation is not given to the trees first |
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

While the view turns, pans or zooms, fewer points are drawn, and the whole
cloud returns a fifth of a second after the view comes to rest. How many are
drawn while moving is set from the time the frames take on the graphics card
of the machine, so that the motion stays smooth: several million on a
discrete card, one to two million on integrated graphics, and never fewer
than 250 000. Points one pixel across (set under *Display*) are the
cheapest to draw.

### Cropping to an outline over the view

Under *Crop and filter*, beside the crop to a circle, *Outline over the
view* crops the selected layer to an outline drawn over the view as it
stands, from any side. (A box, and a polygon on the map that is kept as a
layer, are [tools of the view](#tools-of-the-view).) Click in the view to
place the corners; Backspace takes the last one back, and Enter, a double
click or *Crop to outline* crops. The crop keeps everything behind the
outline as it is seen, at any depth, so turn the view first: a side view
gives a slice through the stand. It makes a new layer and leaves the old one
as it was; *keep what is outside* cuts the outline out of the cloud instead.
The view is held while an outline is being drawn, and the outline is dropped
if the view changes under it (the window or a panel resized). Escape puts
the tool away.

### The command for a tool

The tools that have a counterpart on the command line carry a small
*Command* button beside the button that runs them: ground and heights, the
canopy height model, the trees (one command for stems, segmentation and
pruning), the plant area profile, the structure models, the ray-traced
voxels, voxel downsampling, and coregistration. It copies to the clipboard
the [`sylva`](cli.md) command that does the same with the settings of the
panel on the file of the selected layer, and writes it to the messages.
The `trees` command also follows each stem's surface upwards and writes
`stem_surface_height` and `stem_surface_slabs`, which the application's tree table does not
have; and *Tree change* matches every detected stem, where
`change.match_trees(min_stem_surface_height=...)` can leave out those that are not
trunks.

The command line sets fewer things than the panels. Where a setting in use
differs from the library's value and the command has no option for it, the
command comes with a comment line that names it, for example:

```sh
# One command detects the stems, segments the trees and prunes them: the three steps of the Trees tool
# Tree settings not set by this command, which uses the library's values: stems.min_slices = 5, segment.understorey_height = 10, prune.min_slenderness = ...
sylva trees plot_norm.laz -o plot_trees.csv --segment plot_segmented.laz --min-dbh 0.03 --voxel 0.03 --min-height 3 ...
```

With such a comment the command is not the same run as the tool: use the
Python functions, which take every setting under the same names, to repeat
it exactly. The commands name their files as the command line does
(`plot_norm.laz`, `plot_trees.csv`, `plot_segmented.laz`), and a layer that
was not read from a file stands as `INPUT.laz`. The steps recorded in a
debug bundle carry their command too.

## Batch jobs

*File > Batch jobs* runs the same steps on many files, one after another.

1. **Files.** Add files, or every LAS, LAZ and PLY file of a folder.
2. **Steps.** Tick the steps to run: crop, filter, removal of outliers,
   voxel downsample, random subsample, ground and heights, a filter after
   the heights, stems, segmentation, pruning, crown metrics, understorey,
   leaf and wood separation, structure models. They run in that order, each
   with the settings of its tool as they stand in the panel on the right;
   the settings of cropping, filtering and thinning are also in the window.
   - *Crop* keeps a circle about the middle of each file or about one place
     for all, with limits of z if wanted, or the box or polygon placed with
     the crop tool (*the shape drawn in the view*). A box or a polygon cuts
     the same place from every file, so the files must share coordinates.
   - *Filter points* runs before the ground is found, on what the file
     holds. *Filter after heights* runs after *Ground and heights*, so that
     its expression can use `height`; the terrain model is kept. Both take
     the one expression.
3. **Outputs.** Choose what to write: the cloud with the attributes the
   steps gave it (`plot_processed.laz`, or LAS or PLY), the tree table
   (`plot_trees.csv`), the terrain model (`plot_dtm.tif`) and the structure
   models (`plot_qsm.csv` and `plot_cylinders/`); and where: beside each
   file, or in one folder.

*Run the batch* reads the first file as a layer, takes it through the steps,
writes its results, closes it and goes on to the next, so that memory holds
one cloud at a time (unless *Keep every file open* is ticked). The window
shows the file in hand and, for each file done, what was written or why it
failed. A file that fails (it cannot be read, a crop leaves no
points, no stems are found) is noted
and the batch goes on; *Stop* ends the batch after the step that is running.

*Save batch* writes the files, steps and outputs with the settings of every
tool as one JSON file, and *Load batch* takes them all back, so that the
file is the whole job. `sylva-gui --batch FILE` opens the window and runs
it. *Copy commands* gives a shell script of the `sylva` commands that do
what the batch does, for running where there is no display; the comments at
its head say which settings and steps the command line cannot carry.

## Projects

*File > Save project* (`Ctrl+Shift+S`) writes the whole session to one file
(`.sylva`), to close the window on and come back to. *File > Open project*
puts it in the place of what is open; a project also opens from the command
line (`sylva-gui plot.sylva`), from *Open recent*, from the welcome, and
when it is dropped on the window. If the session holds work that is in no
file, opening a project asks first.

A project holds:

- every layer with its points, all their attributes, and its pulses;
- what was measured on each layer: the terrain model, the trees and their
  crowns, the structure models, the leaves, the charts and images, a
  coregistration, a tree change and a voxel grid;
- how each layer is drawn (what it is coloured by, the ramp and its range,
  what is shown and hidden), the camera, and the selected layer and tree;
- the settings of every tool, the steps that ran and the messages.

What comes back is what was saved, bit for bit: numbers are stored as the
machine holds them, not as text, so a result read from a project is the
result that was computed and a step run on it gives what it would have
given before. The points are copied into the project, which therefore does
not need the files the layers were read from, and is about as large as the
session is in memory: 24 bytes a point for the coordinates, and from 1 to 8
for each attribute.

Once saved or opened, the session is that project: its name stands in the
title of the window and *Save project* writes to it again without asking.
*Save project as* asks for another file. The file is written beside its
destination and put in its place when complete, so a save that fails (a
full disk) leaves the project that was there. Saving waits for a running
step to finish.

Not kept are the lists for undoing edits and the scans chosen for a
coregistration that has not run. A project saved while a segmentation is
being edited by hand opens with the editor on that layer, the trees marked
done still marked. A project written by a later version of Sylva whose file
layout this version does not know is refused with a message that says so.

A project is for going on with the work; to hand results to other software,
export them (*Save layer as*, the export buttons of the results, or a debug
bundle, whose files are in open formats).

## Debug bundle

*File > Export debug bundle* writes a folder that describes the session, to
look into a problem or to send with a report:

| File | Holds |
|---|---|
| `environment.json` | the program version, the machine and the command line |
| `settings.json` | the settings of every tool as they stood; *Import settings* reads it |
| `history.json` | every step that ran, in order: when it finished, how long it took, its message or error, and the settings of the tools where they had changed since the step before |
| `messages.txt` | the messages of the session; errors begin with `!` |
| `layers.json` | every layer: its source file with its size and date, its points, bounds and attributes, and what was written for it |
| `NN_<layer>/` | the products of the layer: `trees.csv`, `terrain.tif`, `models.csv` and `cylinders/`, `leaves.obj`, `charts/`, `images/`, `coregistration/`, `tree_change/`, `voxels.vox` |
| `problems.txt` | what could not be written, if anything |

With *Include the points* ticked, each layer's folder also holds its points
with every attribute (`points.laz`) and its pulses (`pulses.parquet`), so
that the session can be repeated without the source files; large clouds make
a large bundle. The settings in the history are those in force when a step
finished, which differ from those it started under only if they were changed
while it ran.

## Editing the segmentation

Every result after the segmentation rests on it, so its mistakes are worth
putting right by hand. *Edit segmentation* in the menu bar opens the editor
on the selected layer, and its panel takes the place of the tools. The trees
are reviewed one at a time: the tree under review is shown in a box with the
trees whose points come near it and the unassigned points around it, and
nothing else, so a crowded plot stays readable. The workflow and the keys
follow [Segfix](https://github.com/UQ-EORC/Segfix). While the editor is open
every point shown stays in view as the camera moves (elsewhere a large
cloud is thinned while it moves and drawn in full when it rests), since a
tree is judged by its thin parts; and the tools of the view are put down.

1. Look at the tree. If it is right, press **Space**: it is marked done and
   the nearest tree not yet done becomes the one under review.
2. If it needs fixing, select points and say where they belong. The tree
   under review is always the implicit target.
3. *Finish editing* when the plot is done, or at any time.

| Key | What it does |
|-----|--------------|
| `Space` | Mark the tree done and move to the next one not done |
| `Z` / `V` | Previous / next tree, without marking anything |
| `Q` | Lasso: drag a loop round points to select them; Shift adds |
| `W` | Lasso that takes only points of the tree under review |
| `E` | Cluster: click a point to take the connected patch of its tree; click the same spot again to grow it |
| `R` / `T` | Tighten / loosen the cluster gap one step |
| `Esc` | Back to turning the view; pressed again, clears the selection |
| `A` | Add the selection to the tree under review |
| `1` to `5` | Move the selection into the first to fifth neighbouring tree, nearest first |
| `S` | Split the selection off as a new tree, which joins the queue not done |
| `D` | Unassign the selection, or the whole tree if nothing is selected |
| `X`, `Delete` | Mark the selection as noise, or the whole tree if nothing is selected |
| `B` | Invert the selection within what is on display |
| `F` | Show or hide the unassigned and noise points |
| `G` / `Shift+G` | Hide / fade every other loaded tree |
| `C` | Cross section on or off |
| `Shift+Q` / `Shift+C` | Draw a section outline / turn it on or off |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo |

With no tool in hand the mouse turns the view as usual, and a double click
on a point turns the view about it. With a tool in hand the left button
belongs to the tool and the right one turns the view.

The lasso takes every point under it whatever its depth, but only points on
display: a hidden tree, or whatever a section leaves out, is out of its
reach. A faded tree is drawn faintly and can still be selected. The cluster
tool takes the patch of one tree that is physically joined to the point
clicked. How wide a hole still counts as joined is the gap, in multiples of
the cloud's typical point spacing; it starts at one spacing, so a first
click is a small seed, and each further click on the same spot loosens it a
step (1, 1.5, 2, 3, 4, 6, 8, 12, 16).

The commonest fix, a patch of crown given to the wrong neighbour, is a lasso
and one key: the neighbours are listed as coloured buttons nearest first,
the first five on `1` to `5`. *Listed above: trees within* sets how near a
tree must come to count as a neighbour (1 m unless changed). A fragment
split from a tree is merged back by selecting it and pressing `A`. Leftover
unassigned points may hide a missed tree: select them and press `S`. Noise
is kept apart from the unassigned points (`tree_id` -1 rather than 0), so
that a bush or a wall dismissed once is not mistaken for a missed tree
later.

Two sections cut a crowded canopy down: a slab along X, Y or Z between two
values, and an outline drawn in the view, which is fixed to the points when
drawn so that the view can turn afterwards. Both go when another tree comes
under review.

On finishing, the tree table follows the labels: a tree with no points left
goes, a new tree gets a stem position and, where its points near breast
height allow a circle, a diameter, and heights and point counts are taken
afresh. Structure models, leaves, crown metrics and tree change computed
from the old labels are cleared, to be computed again. The `wood` attribute
is kept but was separated tree by tree, so it should be computed again as
well. The labels are saved with the layer (*File > Save layer as*). The
trees marked done are remembered while the layer stays open, but are not
written to the file.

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

*Coregister scans* in the menu bar opens a workspace that takes the place of
the layers and the tools, with a view of its own in which the scans are seen
to move. The scans can be brought together automatically, by targets, by tie
points or by hand, and these can be combined: a scan the automatic
registration could not place is put roughly in position and fitted from
there. *Back to layers* leaves the workspace, which keeps the survey to come
back to.

**The survey.** The scans are chosen as a RiSCAN PRO project or scanner
`.PROJ` folder (which also supplies the levelling, the reflective targets
and the scanner poses it records), as one file per scan position, as the
layers that are shown, or as a simulated survey for trying the tool. They are
listed on the left. The scan *in hand*, chosen there or by a double click in
the view, is the one that is moved. The *reference* stays where it is, as does
any scan marked *hold*, and the others are aligned to them. A right click on
a scan makes it the reference, or takes it as not placed.

**Opening a survey again.** A scan that was prepared is kept in the cache
folder of the user (`~/.cache/sylva/scans` on Linux, about 100 MB a scan), and
the targets found in it with it, so that a survey opened again is there at
once. A scan is prepared anew when its file, what the project says of it, or a
setting that bears on its preparation has changed. Under *1. Survey* the
keeping can be switched off, the room it may take up set (the scans that were
not opened for longest go first), and all that was kept deleted.

**Registering automatically.** *Register* matches the stems, the terrain and
the targets of the scans pair by pair, as [`sylva coreg`](cli.md) does, and
the scans move as pairs are accepted. With *Start from where the scans stand
now* a placed scan may not end far from its position. *Refine* fits all
placed scans to their neighbours together. A step that is cancelled puts the
scans back. The pairs are listed under the view, those refused with the
reason.

**Targets.** *Find targets* searches every point of every scan for

- *reflectors*: small patches that return at least the reflectance given.
  A scan that carries amplitude or intensity but no reflectance is searched
  among its brightest returns instead;
- *spheres* of the diameter given, found by their shape. A sphere partly
  hidden from the scanner may be missed: at least 75 % of the side that faces
  the scanner must be seen.

Flat printed targets, such as checkerboards, are not recognised; they can be
picked as tie points. Returns within half a metre of the scanner are taken to
come from the scanner itself. The targets found are listed under the view,
where a false one can be switched off. *Place by targets* finds which targets
are the same from the distances between them, wherever the scans stand, and
places the scans on them. *Tie those that coincide* makes tie points of the
targets that lie together already.

**Moving a scan by hand.** The scan in hand carries handles: an arrow moves
it along an axis, the middle over the ground, and a ring turns it. The keys
move it by steps, and its position and angles can be typed. The bar beneath
gives the share of its points above the ground that lie on the other scans,
and rises as the scan falls into place. *Fit from here* lets it settle onto
the scans round it by ICP. A *level slice* seen from above is the best view
for this: the stems of aligned scans make one circle each.

**Tie points.** With the *Tie points* tool the view is split, the placed
scans on the left and the scan in hand on the right. A click on the same
place in each makes a tie point. A click takes the point itself, the centre
of the sphere, or the middle of the reflector under it, and a target that was
found where there is one near. *Align the scan in hand* places it on two tie
points or more if the scans are level, and otherwise on three or more that do
not stand along one line. *Adjust all* solves all the scans that are not held
together. The distance of every observation from the mean of its tie point is
listed under the view, where a poor one can be switched off or picked again.

| Key | What it does |
|-----|--------------|
| Drag a handle | Move or turn the scan in hand; with `Shift` ten times finer |
| Arrows, `Page up`, `Page down` | Move it one step; with `Shift` a tenth of one |
| `Q` / `E` | Turn it one step about the vertical |
| `I` | Fit it to the scans round it |
| `Space`, held | Take it out of sight, to see what moves |
| `N` / `B` | Take the next scan in hand / the one before |
| `P` / `G` | Pick tie points / move |
| `Enter` | Align it by its tie points |
| `V` | One view or two |
| `F` / `T` | See everything / look straight down |
| `Esc` | Forget the pick under way; again, the tool |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo |

**Finishing.** *Merge into a layer* merges the placed scans into a new layer
coloured by scan, with the scanner positions marked and the pairs drawn
between them (green where accepted, red where rejected). The
*Coregistration* tab lists the scans and the report, and *Save transforms*,
there or in the workspace, writes `transforms.json`, `report.txt` and one
matrix per scan. *Save HTML report* writes a single HTML file with a map of
the survey, the scans, and the pairs from worst to best, which needs no other
file to read. Layers that were aligned are made into new layers instead.

## Scanner positions

The *Scanner positions* tool shows where the scanner stood. A coregistered
layer and a layer of pulses know their positions; for another layer they are
read:

- **From a folder**: a RiSCAN PRO project or scanner `.PROJ` folder whose
  scans are registered (the translation of each SOP, in the coordinates of
  the project; the POP is not applied), or the folder a coregistration was
  saved to.
- **From a file**: a table of x, y and z with or without names (separated by
  commas, semicolons, tabs or spaces), a `transforms.json`, or a 4x4 matrix.

Each position is marked in the view with a tripod, a dot that shows from any
distance, and its name. *Go to* brings the view to a position; *Look from*
stands where the scanner stood, looking level towards the middle of the
layer, and dragging then turns the head. *Export* writes the list as a CSV
file. The positions are listed under the layer, where they are hidden or
removed, and are saved with the project. If positions lie more than 100 m
outside the points the message says so, since the two are then likely in
different coordinates. Origins of pulses within 2 cm are one position, and pulses of
no length, which some ray clouds hold for points whose ray was lost, give
none. Of a moving scanner 2000 evenly chosen positions are
shown, without names above 200. A layer made from another by cropping or
thinning does not carry its positions over.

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
scan positions, occlusion change between epochs, the alignment of two epochs
on their stems and ground (`change.align_epochs`), the precision of a
structure model from the beam (`qsm.uncertainty`), and the airborne and
fusion tools are available from Python; the `sylva` command has the
airborne and fusion tools.
