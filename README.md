# Sylva

[![PyPI](https://img.shields.io/pypi/v/sylva-rs)](https://pypi.org/project/sylva-rs/)
[![crates.io](https://img.shields.io/crates/v/sylva-rs)](https://crates.io/crates/sylva-rs)
[![Documentation](https://img.shields.io/badge/docs-uq--eorc.github.io%2FSylva-blue)](https://uq-eorc.github.io/Sylva/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23718985.svg)](https://doi.org/10.5281/zenodo.23718985)

LiDAR processing for forest ecology and remote sensing research. A Rust core
holds every computation and file format, and three interfaces are built on
it: a Python package, a command-line tool and a desktop application.

| Part | What it is | How to get it |
|---|---|---|
| `sylva-rs` | The Rust library: every algorithm, reader and writer. The other three parts call it and compute nothing of their own, so a result is the same whichever one is used. | `cargo add sylva-rs` ([crates.io](https://crates.io/crates/sylva-rs), [API](https://docs.rs/sylva-rs)) |
| `sylva-py` | The Python bindings to the core (PyO3). It is not published on its own: it is the compiled module inside the Python package `sylva`, which adds a numpy-friendly API (`import sylva`), plots, reports and a `sylva` command. | `pip install sylva-rs` ([PyPI](https://pypi.org/project/sylva-rs/)) |
| `sylva-cli` | The `sylva` command as a single binary with no Python, for the commands that work on one cloud: file information and conversion, ground, trees, canopy height, plant area profiles, pulses, voxels and structure models. | `cargo install sylva-cli` ([crates.io](https://crates.io/crates/sylva-cli)) |
| `sylva-gui` | A desktop application: a point cloud viewer with the processing tools, hand editing of the tree segmentation, coregistration of surveys, projects and batch jobs. | Binaries attached to each [release](https://github.com/UQ-EORC/Sylva/releases), or `cargo run --release -p sylva-gui` from the repository |

The Python package and `sylva-cli` both install a command called `sylva`.
The Python one covers every stage, with coregistration, tiles, airborne
lidar, change and fusion among them; the Rust one covers the single-cloud
commands, and its options can differ in detail (see its
[README](https://github.com/UQ-EORC/Sylva/blob/main/crates/sylva-cli/README.md)).
The table of modules below is of the Python package; the same functions are
in `sylva-rs` under the same names.

Some parts of Sylva are ports of existing open-source software into Rust, see
[THIRD_PARTY_NOTICES.md](https://github.com/UQ-EORC/Sylva/blob/main/THIRD_PARTY_NOTICES.md)
for what was ported and from where.

| Module | What it does |
|---|---|
| `sylva.io` | LAS/LAZ (typed extra bytes, CRS from and to the WKT or GeoTIFF records), PLY (incl. raycloudtools ray clouds), XYZ/CSV/PTS, RIEGL `.rxp` via RiVLib and `.rdbx` (RDB 2) via librdb, RiSCAN project parsing |
| `sylva.geo.coords` | translation, rotation about any axis and point, recentring, reprojection between CRSs (EPSG codes, PROJ strings, WKT; pure Rust, no PROJ install), applying transform files (`transforms.json`, RiSCAN SOPs) to many scans |
| `sylva.filters` | voxel / random / Poisson-disk subsampling, box & cylinder crops, statistical & radius outlier removal, PCA normals, planarity, Euclidean clustering, kNN |
| `sylva.ground` | Cloth Simulation Filter and Progressive Morphological Filter ground classification, DTM (lowest point, or TIN, natural-neighbour or IDW), height normalisation, CHM |
| `sylva.geo.interpolate` | attributes carried between clouds (nearest, inverse distance, majority vote), grids from points (IDW, TIN, natural neighbour), rasters sampled onto points |
| `sylva.geo.masks` | point masks and crops by polygons (shapefile, GeoJSON, with holes), rasters, attribute expressions (`cloud.where("height > 2 & classification != 2")`) and distance to another cloud |
| `sylva.trees` | RANSAC circle fitting, stem detection & DBH, bark height (how far up a stem's surface is followed), basal area, taper profiles, graph-based tree segmentation, tree heights, crown metrics, crown shape (stacked-hull volume, asymmetry) |
| `sylva.canopy` | voxel grids, contact-frequency PAD profiles, zenith-ring gap fraction, hinge/Miller LAI, ray-traced density grids from pulse data, Jupp gap-probability profiles with hinge / linear / weighted PAI, clumping index and canopy height, synthetic hemispherical photographs from pulses or points |
| `sylva.voxels` | ray-traced voxels (after AMAPVox): echo-weighted free / potential path lengths, FPL / PPL / transmittance / Bailey attenuation, analytic or estimated leaf-angle `G`, PAD / LAD / WAD, occlusion, sub-voxel exploration, QSM wood volume, `.vox` export, occlusion profiles and per-tree sampling (is the top real?) |
| `sylva.registration` | Kabsch, point-to-point / point-to-plane (trimmed) ICP, scan merging, overlay and stem cross-section plots to check a registration by eye |
| `sylva.registration_report` | a self-contained HTML report on how well a set of scans agree: pair residuals, a map of the survey, the worst pairs up close |
| `sylva.coreg` | marker-free coregistration of scan positions from the trees: terrain model, stem maps, global stem-map and reflector matching, robust point-to-plane ICP, pose graph with outlier rejection, recovery of stragglers, joint multi-view refinement, stem agreement report; tilted scans levelled with the scanner attitude; scanner `.PROJ` projects |
| `sylva.qsm` | cylinder fitting, geodesic skeletonisation, cylinder QSMs with volumes and branch orders, a QSM for every tree of a plot anchored on its measured DBH, buttress meshes, `_trees.txt` export, tree metrics (branch table, taper, lean, sweep, crown, share of the model fitted to points), precision of a model from the beam that measured its points |
| `sylva.leaves` | leaf / wood labels, leaf angle distribution, leaf area density from points or voxels, leaf meshes placed on a QSM |
| `sylva.quality` | scan quality from stems: range noise with the stem shape removed, per-scan registration offsets, mixed-pixel tails |
| `sylva.change` | change between two epochs of a plot: epoch alignment on stems and ground, tree matching (trunks only, where asked) with increments and their uncertainty, plot summaries (growth, mortality, recruitment), point change (C2C, M3C2, DEM of difference, voxel occupancy with occlusion), QSM change by height and branch, each labelled trusted or not |
| `sylva.als` | airborne lidar over tiled areas: catalogues and buffered chunks, ground, DTM, CHM, normalisation, filtering, retiling and thinning over whole areas |
| `sylva.als.metrics` | area-based metrics (the standard height, intensity and return-number set, cover, gap fraction) as rasters or plot tables, or any user function |
| `sylva.als.trees` | tree tops from local maxima, crowns by watershed, Dalponte 2016 or Li 2012, crown outlines and labelled tiles, each tree once across tiles |
| `sylva.als.canopy` | ALS and UAV pulses from the flight trajectory (SBET or text, or estimated), gap-fraction and PAD profiles corrected for beam angle, ray-traced voxels |
| `sylva.fusion` | TLS and ALS together: a plot registered on a survey (canopy and terrain search, robust ICP, residuals and uncertainty), TLS stems linked to ALS trees with the trees under each crown, merged clouds and plant area profiles weighted by sampling, plot values upscaled by regression with leave-one-out checks |
| `sylva.waveform` | full waveforms: LAS 1.3/1.4 wave packets and PulseWaves read and written, Gaussian decomposition into echoes, waveforms to pulses |
| `sylva.Shots` | pulse-centric data (origin, direction, CSR echoes) for ray-based metrics, with a compact Parquet file format that stores misses without far points and streams into the voxeliser; pulses that returned nothing recovered in place from the pulse timing (or from the scan pattern, or the returns alone); scan-line images coloured by range or any field |
| `sylva.synthetic` | synthetic trees, plots, scans, repeat surveys, airborne flights and waveforms with known answers, for examples and tests |

## Contributing

If you notice anything strange, please raise an issue [here](https://github.com/UQ-EORC/Sylva/issues).

Feedback, issues, and PRs all welcome. For issues please use [GitHub issues](https://github.com/UQ-EORC/Sylva/issues) (not a personal message) so the community can benefit.

## Citation

If Sylva contributed to your work, please cite it. Every release is archived
on Zenodo, which gives it a DOI: https://doi.org/10.5281/zenodo.23718985
always resolves to the latest version, and each version has its own.

> Devereux, T., Rivory, J., Woodgate, W., Aryal, R. R., Eaton, G., & Phinn, S.
> (2026). *Sylva: terrestrial and airborne laser scanning
> processing for forest ecology* (version 3.0.0) [Computer software].
> The University of Queensland. https://doi.org/10.5281/zenodo.23718985

```bibtex
@software{sylva,
  author       = {Devereux, Tim and Rivory, Josh and Woodgate, Will and
                  Aryal, Raja Ram and Eaton, Glen and Phinn, Stuart},
  title        = {Sylva: terrestrial and airborne laser scanning processing
                  for forest ecology},
  year         = {2026},
  version      = {3.0.0},
  organization = {The University of Queensland},
  doi          = {10.5281/zenodo.23718985},
  url          = {https://github.com/UQ-EORC/Sylva}
}
```

## Install

Requires Python 3.10 or later. The package is on PyPI:
[pypi.org/project/sylva-rs](https://pypi.org/project/sylva-rs/).

```bash
pip install sylva-rs
```

The wheels carry the compiled core for Linux (x86-64 and arm64), macOS (Intel
and Apple silicon) and Windows. The distribution is called `sylva-rs` because
an unrelated project owns the name `sylva` on PyPI; the package you import is
`sylva`, and the two cannot be installed in the same environment.

Using a dedicated environment:

```bash
conda create -n sylva python=3.12
conda activate sylva
pip install sylva-rs
```

Optional extras: `pip install "sylva-rs[examples]"` for the notebooks. Reading RIEGL `.rxp`
files needs RIEGL's RiVLib, and `.rdbx` databases RIEGL's RDB SDK; both are
proprietary and loaded at run time; see
the [install guide](https://uq-eorc.github.io/Sylva/install/).

### Rust

The core is on crates.io as [sylva-rs](https://crates.io/crates/sylva-rs), and
the `sylva` command without Python as
[sylva-cli](https://crates.io/crates/sylva-cli):

```bash
cargo add sylva-rs               # the library: use sylva_rs::...
cargo install sylva-cli          # the sylva command
```

### Desktop application

`sylva-gui` is not on crates.io. Each
[release](https://github.com/UQ-EORC/Sylva/releases) from 3.0.0 carries its
binaries for Linux (x86-64 and arm64, glibc 2.35 or later), macOS (Intel and
Apple silicon) and Windows, as `sylva-gui-X.Y.Z-<target>.tar.gz` (`.zip` for
Windows) with a file of SHA-256 sums. Unpack the archive and run the binary:

```bash
./sylva-gui plot.laz
```

The binaries are not signed: macOS quarantines a downloaded binary (`xattr -d
com.apple.quarantine sylva-gui` lifts it) and Windows SmartScreen asks before
the first run. From the repository it is built with `cargo run --release -p
sylva-gui -- plot.laz`. See the
[guide to the application](https://uq-eorc.github.io/Sylva/guide/gui/).

### From source

For development, or to build the extension yourself. The Python side is
managed by [uv](https://docs.astral.sh/uv/); a conda environment only
supplies what uv cannot install, the Rust toolchain and the C linker:

```bash
git clone https://github.com/UQ-EORC/Sylva.git
cd Sylva
conda create -n sylva -c conda-forge rust c-compiler
conda activate sylva
uv sync --extra dev              # venv + Sylva + the dev extras (pytest, ruff, ...)
```

`c-compiler` matters: `rustc` links through a program called `cc`, which
conda's `rust` package does not provide, so without it the build stops at
``error: linker `cc` not found``. The repository's `environment.yml` has
the same toolchain plus Python and maturin (`conda env create -f
environment.yml`).

Without conda, uv provides the Python too; a Rust toolchain (`rustup`) and a
system C compiler (`gcc`, `build-essential`, or Xcode's command line tools)
are all the build needs, and `uv sync --extra dev` does the rest.

## A first look

```python
import sylva
from sylva import ground, trees, voxels

cloud = ground.classify_ground_csf(sylva.read("plot.laz"))
cloud = ground.normalize_height(cloud, ground.make_dtm(cloud, resolution=0.5))
stems = trees.detect_stems(cloud)                        # positions and DBH
labels = trees.segment_trees(cloud, stems)               # tree_id per point

shots = sylva.Shots.load("plot.parquet")                 # pulses, misses included
grid = voxels.ray_voxelize(shots, 0.25, ground_class=2)  # ray-traced plant area density
```

```python
from sylva.geo import coords, interpolate, masks

cloud = coords.reproject(cloud, "EPSG:7855")                  # to GDA2020 / MGA zone 55
trees_only = cloud.where("height > 1.3 & tree_id >= 0")       # attribute expression
plot = masks.crop_polygons(cloud, masks.read_polygons("plot.shp"))
full = interpolate.transfer_attributes(thinned, full, ["tree_id"], method="majority")
```

```bash
sylva ground plot.laz plot_norm.laz --dtm dtm.asc
sylva trees plot_norm.laz -o trees.csv --segment plot_trees.laz
sylva coreg survey.PROJ -o survey_coreg/ --merged survey.laz
sylva voxel plot.parquet plot.vox --voxel 0.25 --ground-class 2
sylva reproject plot.laz plot_mga55.laz --to EPSG:7855
sylva transform scan.laz scan_project.laz --matrix ScanPos001.DAT
sylva als-ground tiles/ ground/ --method csf                  # airborne tiles
sylva als-metrics ground/ metrics/ --resolution 20 --metrics zq95,zmean,cover
sylva als-trees ground/ trees.csv --crowns crowns.geojson
```

```python
from sylva import als, change

cat = als.catalog("ground/")                                  # ALS tiles
metrics = als.grid_metrics(cat, 20.0)                          # rasters, one per metric
found = als.find_trees(cat, method="dalponte2016")             # tops and crowns

m = change.match_trees(stems_2019, stems_2024)                 # two epochs of a plot
inc = change.tree_increments(m, cloud_2019, cloud_2024, labels_2019, labels_2024)
```

## Documentation

The documentation is at [uq-eorc.github.io/Sylva](https://uq-eorc.github.io/Sylva/); its sources are in [`docs/`](https://github.com/UQ-EORC/Sylva/blob/main/docs/index.md):

- Guides: [plot workflow](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/quickstart.md), [pulse data and shots files](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/pulses.md),
  [ray-traced voxels](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/voxels.md), [QSMs](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/qsm.md),
  [coordinates](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/coordinates.md), [interpolation](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/interpolation.md),
  [masking](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/masking.md), [change detection](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/change.md),
  [command line](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/cli.md)
- Airborne lidar: [tiles](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/als.md), [area-based metrics](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/als_metrics.md),
  [trees](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/als_trees.md), [canopy structure](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/als_canopy.md),
  [full waveforms](https://github.com/UQ-EORC/Sylva/blob/main/docs/guide/waveform.md)
- [Example notebooks](https://github.com/UQ-EORC/Sylva/blob/main/docs/examples/index.md), one per stage, on a tile of the TERN Litchfield plot and on synthetic data
- [Design notes](https://github.com/UQ-EORC/Sylva/blob/main/docs/dev/rust-core.md): the Rust core, the Python layer over it, and how changes are checked
- Benchmarks: [tree detection](https://github.com/UQ-EORC/Sylva/blob/main/docs/benchmarks/trees.md), [QSMs against felled trees](https://github.com/UQ-EORC/Sylva/blob/main/docs/benchmarks/qsm.md)
- API reference (generated from the docstrings), [development notes](https://github.com/UQ-EORC/Sylva/blob/main/docs/development.md),
  [references](https://github.com/UQ-EORC/Sylva/blob/main/docs/references.md)

Build the site with `pip install -e '.[docs]' && mkdocs serve`.

## Acknowledgements

Sylva builds on other people's software, and parts of it are adaptations of
their code. The airborne tree segmentation and area-based metrics are
adapted from [lidR](https://github.com/r-lidar/lidR) by Jean-Romain Roussel
(r-lidar), and the terrestrial tree segmentation takes the idea of seeding
a tree from the surface of its trunk from his
[Arbor](https://github.com/r-lidar/arbor). The voxel module follows
[AMAPVox](https://github.com/umr-amap/AMAPVox); other parts
follow [raycloudtools](https://github.com/csiro-robotics/raycloudtools)
(Lowe and Stepanas 2021; Devereux et al. 2026),
GBSeparation, the CSF reference implementation, the Point Cloud Library and
SciPy.
[THIRD_PARTY_NOTICES.md](https://github.com/UQ-EORC/Sylva/blob/main/THIRD_PARTY_NOTICES.md)
lists what was adapted from each, with their copyright and licence notices,
and the
[references](https://github.com/UQ-EORC/Sylva/blob/main/docs/references.md)
give the methods to cite.

## Licence

GNU General Public License v3.0 or later; see [LICENSE](LICENSE). Anything
distributed that builds on Sylva carries the same licence.
