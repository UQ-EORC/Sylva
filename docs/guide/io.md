# Point clouds and files

## PointCloud

A `PointCloud` holds an `(N, 3)` float64 array `xyz` and a dict `attrs` of
length-`N` arrays. Functions return new clouds and never change their inputs.
Indexing with a mask, integer array or slice subsets the points together with
their attributes.

```python
import numpy as np
import sylva

cloud = sylva.read("plot.laz")
cloud                                   # PointCloud(n=12,345,678, attrs=['classification', 'intensity', ...])
lo, hi = cloud.bounds
low = cloud[cloud.z < lo[2] + 2.0]      # mask indexing keeps every attribute
cloud = cloud.with_attrs(scan_id=np.zeros(len(cloud), np.int32))
cloud = cloud.without("user_data", "point_source_id")
merged = sylva.PointCloud.concatenate([a, b])     # keeps attributes common to both
```

Sylva writes and reads these attributes:

| Attribute | Set by | Meaning |
|---|---|---|
| `classification` | `ground.classify_ground_*` | ASPRS codes, 2 = ground, 1 = other |
| `height` | `ground.normalize_height` | height above the DTM (m) |
| `scan_id` | `registration.merge_scans` | index of the source scan |
| `tree_id` | written by you: `cloud.with_attrs(tree_id=labels)` | segmentation label, -1 unassigned |
| `nx`, `ny`, `nz` | ray-cloud PLY | vector from each point to its sensor |

Functions that need heights take `height_attr="height"` and fall back to z
when the attribute is missing. Only rely on that fallback for clouds that
are already flattened with `ground.flatten`.

## Formats

`sylva.read` and `sylva.write` choose the format from the extension:

| Extension | Read | Write | Notes |
|---|---|---|---|
| `.las` `.laz` | yes | yes | ASPRS LAS 1.4; LAZ is LASzip (Isenburg 2013). Every standard dimension, and the classification flags as `withheld`, `overlap`, `synthetic` and `key_point` where a file sets them. Extra bytes read and written with their types, so `height` and `tree_id` round-trip; a dimension stored with a scale or offset reads as the float64 values it stands for. `point_format` (default 6; a cloud with colour is written as 7 so that `red`, `green`, `blue` are kept) and `scale` (default 1 mm) on write. |
| `.ply` | yes | yes | ASCII or binary; every vertex property becomes an attribute. raycloudtools ray clouds (Lowe & Stepanas 2021) read as ordinary clouds with `nx ny nz`. |
| `.xyz` `.txt` `.asc` `.pts` `.csv` | yes | yes | Delimiter detected; header line gives names; PTS count line skipped; an empty field of a delimited file is NaN. Written with a header, one decimal more than `scale` has: 0.1 mm by default, eight decimals for longitude and latitude. |
| `.rxp` | yes | no | RIEGL, needs RiVLib (below). Points in the scanner frame. |
| `.rdbx` | yes | no | RIEGL RDB 2, the database RiSCAN PRO makes of an imported scan; needs librdb (below). Every attribute as a column; the processing settings as metadata. |
| `.parquet` | `Shots.load` | `Shots.save` | Pulse data, see [Pulse data](pulses.md). |

Rasters (DTM, CHM) are `sylva.Raster` objects, written with
`to_ascii_grid` (`.asc`, with the CRS as WKT in a `.prj` beside it, which
`from_ascii_grid` reads back) or `to_geotiff` (`.tif`, float32 with NaN as
nodata, written by Sylva itself). Row 0 of `Raster.data` is the southern
edge, and both writers flip it to north-up.

The format specifications are listed on the [references](../references.md)
page.

### Large clouds

A LAS/LAZ plot of a few hundred million points is mostly its attributes:
intensity, GPS time, the RIEGL extras and the rest are about two thirds of
what `read` holds, and most processing needs the coordinates and heights
alone. `read(path, attrs=["height"])` reads only the columns named, never
allocating the others, and `write_annotated` puts a result back into a
complete copy of the file without the cloud being held whole: it streams the
source past the new columns a million points at a time.

```python
cloud = sylva.read("plot.laz", attrs=["height"])        # coordinates and heights
labels = trees.segment_trees(cloud, stems)
sylva.io.write_annotated("plot.laz", "plot_trees.laz", {"tree_id": labels.astype("int32")},
                         origin=cloud.bounds[0])
```

The file is byte for byte the one `write(cloud.with_attrs(tree_id=...))`
gives from a full read. `write` itself streams LAS/LAZ output in the same
batches, so writing never costs a second copy of the cloud. `sylva trees
--segment` works this way.

## RIEGL data

RiVLib is proprietary, so Sylva loads RIEGL's `libscanifc` at run time
instead of shipping it. Download RiVLib from RIEGL and point `RIVLIB_PATH`
at the extracted folder; `sylva.io.find_rivlib()` shows what will be used.

```python
from sylva import io

pts = io.read_rxp("ScanPos001/SINGLESCANS/200101_120000.rxp",
                  min_range=0.5, echoes="all", shot_stride=4)
pts.attrs.keys()        # amplitude, reflectance, deviation, echo_type, gps_time
```

- `shot_stride=n` keeps every n-th pulse with all its echoes. This is the
  right way to thin data that will be used as pulses.
- `stride=n` keeps every n-th echo. It splits multi-echo pulses, so use it
  only for point work.
- `deviation` measures how distorted the returned pulse shape is. High values
  mark mixed pixels and edge hits. Filtering on it, for example
  `pts[pts.attrs["deviation"] < 20]`, is a common clean-up. The right
  threshold depends on the scanner, so look at the histogram first.

### RDB databases

When RiSCAN PRO imports a scan it writes an RDB 2 database
(`project.rdb/SCANS/ScanPos001/SINGLESCANS/<scan>/<scan>.rdbx`): the echoes
of the `.rxp` after the import's processing and filters, as typed columns,
with the settings used stored beside them as JSON metadata. Sylva reads these
through RIEGL's `librdb`, loaded at run time like RiVLib. Download the RDB SDK
("rdblib") from RIEGL, point `RDBLIB_PATH` at the extracted folder, and
`sylva.io.find_rdblib()` shows what will be used.

```python
path = "project.rdb/SCANS/ScanPos001/SINGLESCANS/200101_120000/200101_120000.rdbx"
info = io.rdbx_info(path)
info.point_count, list(info.attributes)       # 50_862_352, ['riegl.xyz', 'riegl.reflectance', ...]
info.json("riegl.device")                     # the scanner's record: type, serial number, ...

pts = io.read_rdbx(path, attributes=["reflectance", "deviation", "return_number", "gps_time"],
                   filter="riegl.deviation < 20")
sylva.write(io.read_rdbx(path), "ScanPos001.laz")   # everything, as a LAZ
```

Every attribute comes back as a column in the database's own type (`int16`
widened to `int32`, `uint64` to `int64`). The ones LAS has a place for take
the LAS names, so a written LAS/LAZ carries them as standard dimensions:
`riegl.target_index` is `return_number`, `riegl.target_count`
`number_of_returns`, `riegl.timestamp` `gps_time`, `riegl.class`
`classification`, `riegl.id` `id`. The rest keep their RDB names without the
`riegl.` namespace (`reflectance`, `amplitude`, `deviation`,
`dyntrig_uncertain_point`, ...), a vector attribute
as `name_0`, `name_1`, .... `sylva info scan.rdbx` prints the schema and the
metadata names from the index alone, and `sylva convert scan.rdbx scan.laz`
converts a whole database.

A RiSCAN PRO project gives the scan positions and their matrices:

```python
project = sylva.read_riscan_project("plot.RiSCAN")
project.names                            # ['ScanPos001', ...]
for pos in project.with_scans():         # positions with an .rxp and a SOP
    cloud = pos.read(shot_stride=4)      # project coordinates
    shots = pos.read_shots(fill_missing=True)   # pulses, misses reconstructed
```

The POP (project to global) is often a geocentric transform with offsets of
thousands of kilometres. It is only applied when you pass `pop=project.pop`.
Process in project coordinates and transform the final products (tree
positions, rasters). Many viewers and tools store coordinates as float32,
which at those offsets keeps only about half a metre.
