// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! What is placed in the scene beside the clouds: layers of polygons, a
//! section through the scene, and a grid of tiles; and what each does to a
//! cloud.
//!
//! A polygon is an outline on the map: it holds everything above and below
//! it, whatever the height of its corners, which only say where it is drawn.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use sylva_rs::geo::masks::{MultiPolygon, Polygon, PolygonIndex};
use sylva_rs::{Attr, PointCloud};

use crate::ops::{OpResult, Outcome};

/// One polygon: its corners in the clouds' frame, in order, the last joined
/// to the first, and any holes cut out of it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Outline {
    pub exterior: Vec<[f64; 3]>,
    pub holes: Vec<Vec<[f64; 3]>>,
}

fn ring_area(ring: &[[f64; 3]]) -> f64 {
    let n = ring.len();
    0.5 * (0..n).map(|k| ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1]).sum::<f64>().abs()
}

fn ring_length(ring: &[[f64; 3]]) -> f64 {
    let n = ring.len();
    (0..n).map(|k| (ring[(k + 1) % n][0] - ring[k][0]).hypot(ring[(k + 1) % n][1] - ring[k][1])).sum()
}

impl Outline {
    /// Area on the map (m²), the holes taken out.
    pub fn area(&self) -> f64 {
        (ring_area(&self.exterior) - self.holes.iter().map(|h| ring_area(h)).sum::<f64>()).max(0.0)
    }

    /// Length of the outer ring on the map (m).
    pub fn perimeter(&self) -> f64 {
        ring_length(&self.exterior)
    }

    fn polygon(&self) -> Polygon {
        let flat = |ring: &[[f64; 3]]| ring.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>();
        Polygon { exterior: flat(&self.exterior), holes: self.holes.iter().map(|h| flat(h)).collect() }
    }
}

/// A layer of polygons.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeLayer {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub colour: [u8; 3],
    pub polygons: Vec<Outline>,
    /// The file the layer was read from or written to, if any.
    pub path: Option<PathBuf>,
}

/// The colours polygon layers take in turn.
const COLOURS: [[u8; 3]; 6] = [[255, 200, 60], [90, 220, 250], [250, 120, 200], [150, 240, 120], [250, 150, 80], [190, 160, 255]];

impl ShapeLayer {
    pub fn new(id: u64, name: String) -> ShapeLayer {
        ShapeLayer { id, name, visible: true, colour: COLOURS[(id % COLOURS.len() as u64) as usize], polygons: Vec::new(), path: None }
    }

    /// Area of all the polygons (m²); where two overlap, the overlap counts twice.
    pub fn area(&self) -> f64 {
        self.polygons.iter().map(Outline::area).sum()
    }

    /// Corners of the box that holds every polygon; None for a layer without one.
    pub fn bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        let mut corners = self.polygons.iter().flat_map(|o| o.exterior.iter());
        let first = *corners.next()?;
        Some(corners.fold((first, first), |(lo, hi), p| (std::array::from_fn(|k| lo[k].min(p[k])), std::array::from_fn(|k| hi[k].max(p[k])))))
    }

    /// The layer as a GeoJSON feature collection, one feature a polygon,
    /// with the heights of the corners as their third coordinate.
    pub fn geojson(&self) -> String {
        let ring = |ring: &[[f64; 3]]| {
            let mut closed: Vec<serde_json::Value> = ring.iter().map(|p| serde_json::json!(p)).collect();
            closed.extend(ring.first().map(|p| serde_json::json!(p)));
            serde_json::Value::Array(closed)
        };
        let features: Vec<serde_json::Value> = self
            .polygons
            .iter()
            .enumerate()
            .map(|(k, o)| {
                let rings: Vec<serde_json::Value> = std::iter::once(ring(&o.exterior)).chain(o.holes.iter().map(|h| ring(h))).collect();
                serde_json::json!({ "type": "Feature", "properties": { "id": k + 1, "area_m2": o.area(), "perimeter_m": o.perimeter() }, "geometry": { "type": "Polygon", "coordinates": rings } })
            })
            .collect();
        serde_json::to_string_pretty(&serde_json::json!({ "type": "FeatureCollection", "name": self.name, "features": features })).unwrap_or_default() + "\n"
    }
}

/// Write a polygon layer as GeoJSON.
pub fn export(layer: &ShapeLayer, path: &Path) -> OpResult {
    std::fs::write(path, layer.geojson()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Outcome::Note(format!("Wrote {} polygons to {}", layer.polygons.len(), path.display())))
}

/// The polygons of a shapefile or a GeoJSON file, drawn at the height `z`
/// (the files hold outlines on the map only).
pub fn read(path: &Path, z: f64) -> Result<Vec<Outline>, String> {
    let layer = sylva_rs::geo::masks::read_polygons(path, None).map_err(|e| format!("{}: {e}", path.display()))?;
    // A ring is held open here: a file's repeat of the first corner at the end is dropped.
    let lift = |ring: &[[f64; 2]]| {
        let open = if ring.len() > 1 && ring.first() == ring.last() { &ring[..ring.len() - 1] } else { ring };
        open.iter().map(|p| [p[0], p[1], z]).collect::<Vec<_>>()
    };
    let polygons: Vec<Outline> = layer.features.iter().flat_map(|f| f.geometry.parts.iter()).filter(|p| p.exterior.len() >= 3).map(|p| Outline { exterior: lift(&p.exterior), holes: p.holes.iter().map(|h| lift(h)).collect() }).collect();
    if polygons.is_empty() {
        return Err(format!("{}: the file holds no polygon", path.display()));
    }
    Ok(polygons)
}

/// Keep the points that lie within any of `polygons` on the map, or with
/// `outside` those that lie within none.
pub fn crop(name: &str, cloud: &PointCloud, polygons: &[Outline], of: &str, outside: bool) -> OpResult {
    let features: Vec<MultiPolygon> = polygons.iter().filter(|o| o.exterior.len() >= 3).map(|o| o.polygon().into()).collect();
    if features.is_empty() {
        return Err(format!("{of} holds no polygon to crop to"));
    }
    let index = PolygonIndex::new(&features).map_err(|e| e.to_string())?;
    let mask: Vec<bool> = index.contains(&cloud.xyz).into_iter().map(|inside| inside != outside).collect();
    let kept = cloud.filter(&mask);
    let note = format!("{name}: {} {of} kept {} of {} points", if outside { "outside" } else { "inside" }, kept.len(), cloud.len());
    Ok(Outcome::Layer { name: format!("{name} ({}{of})", if outside { "outside " } else { "" }), path: None, cloud: kept, note })
}

/// A section through the scene: the upright slab of everything within half
/// the `thickness` of the line from `a` to `b` on the map, between its ends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Section {
    pub a: [f64; 2],
    pub b: [f64; 2],
    /// Thickness of the slab across the line (m).
    pub thickness: f64,
}

impl Section {
    /// Unit vector along the line, from `a` to `b`; along x for a line of no length.
    pub fn along(&self) -> [f64; 2] {
        let (dx, dy) = (self.b[0] - self.a[0], self.b[1] - self.a[1]);
        let length = dx.hypot(dy);
        if length > 0.0 {
            [dx / length, dy / length]
        } else {
            [1.0, 0.0]
        }
    }

    /// Unit vector across the line: to the left of one walking from `a` to `b`.
    pub fn across(&self) -> [f64; 2] {
        let t = self.along();
        [-t[1], t[0]]
    }

    pub fn centre(&self) -> [f64; 2] {
        [0.5 * (self.a[0] + self.b[0]), 0.5 * (self.a[1] + self.b[1])]
    }

    pub fn length(&self) -> f64 {
        (self.b[0] - self.a[0]).hypot(self.b[1] - self.a[1])
    }

    /// Whether a point lies in the slab.
    pub fn holds(&self, p: [f64; 3]) -> bool {
        let (c, t, n) = (self.centre(), self.along(), self.across());
        let d = [p[0] - c[0], p[1] - c[1]];
        (d[0] * n[0] + d[1] * n[1]).abs() <= 0.5 * self.thickness && (d[0] * t[0] + d[1] * t[1]).abs() <= 0.5 * self.length()
    }

    /// The section moved across itself by `steps` thicknesses.
    pub fn stepped(&self, steps: f64) -> Section {
        let n = self.across();
        let shift = [n[0] * steps * self.thickness, n[1] * steps * self.thickness];
        Section { a: [self.a[0] + shift[0], self.a[1] + shift[1]], b: [self.b[0] + shift[0], self.b[1] + shift[1]], thickness: self.thickness }
    }

    /// The four corners of the slab on the map, in order round it.
    pub fn corners(&self) -> [[f64; 2]; 4] {
        let (n, h) = (self.across(), 0.5 * self.thickness);
        [[self.a[0] - n[0] * h, self.a[1] - n[1] * h], [self.b[0] - n[0] * h, self.b[1] - n[1] * h], [self.b[0] + n[0] * h, self.b[1] + n[1] * h], [self.a[0] + n[0] * h, self.a[1] + n[1] * h]]
    }
}

/// The points of a cloud that lie in a section, as a layer of their own.
pub fn extract_section(name: &str, cloud: &PointCloud, section: &Section) -> OpResult {
    use rayon::prelude::*;
    if !(section.thickness.is_finite() && section.thickness > 0.0 && section.length() > 0.0) {
        return Err("a section needs a line of some length and a thickness above zero".into());
    }
    let mask: Vec<bool> = cloud.xyz.par_iter().map(|p| section.holds(*p)).collect();
    let kept = cloud.filter(&mask);
    let note = format!("{name}: the section {:.2} m long and {:.2} m thick holds {} of {} points", section.length(), section.thickness, kept.len(), cloud.len());
    Ok(Outcome::Layer { name: format!("{name} (section)"), path: None, cloud: kept, note })
}

/// A grid of square tiles on the map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tiling {
    /// Edge of a tile (m).
    pub size: f64,
    /// Each tile also takes the points within this distance of it (m), marked
    /// in a `buffer` attribute; 0 for none.
    pub buffer: f64,
}

impl Tiling {
    fn check(&self) -> Result<(), String> {
        if !(self.size.is_finite() && self.size > 0.0) {
            return Err(format!("the size of a tile must be above zero, got {}", self.size));
        }
        if !(self.buffer.is_finite() && self.buffer >= 0.0 && self.buffer < self.size) {
            return Err(format!("the buffer must be from zero to less than the size of a tile, got {}", self.buffer));
        }
        Ok(())
    }

    /// The tile a place on the map lies in, by column and row. The grid
    /// stands on whole multiples of the size, so that the tiles of two
    /// clouds, or of one cloud cut twice, are the same tiles.
    pub fn tile_of(&self, x: f64, y: f64) -> (i64, i64) {
        ((x / self.size).floor() as i64, (y / self.size).floor() as i64)
    }

    /// The lower left corner of a tile.
    pub fn corner(&self, tile: (i64, i64)) -> [f64; 2] {
        [tile.0 as f64 * self.size, tile.1 as f64 * self.size]
    }

    /// The name of a tile: its lower left corner, as `<x>_<y>`.
    pub fn name(&self, tile: (i64, i64)) -> String {
        let c = self.corner(tile);
        let number = |v: f64| if v == v.round() { format!("{v:.0}") } else { format!("{v}") };
        format!("{}_{}", number(c[0]), number(c[1]))
    }

    /// The columns and rows the grid has over a box, as `(first, last)` of each.
    pub fn span(&self, lo: [f64; 3], hi: [f64; 3]) -> ((i64, i64), (i64, i64)) {
        let (first, last) = (self.tile_of(lo[0], lo[1]), self.tile_of(hi[0], hi[1]));
        ((first.0, last.0), (first.1, last.1))
    }

    /// The points of each tile that holds any, as indices into `cloud` in
    /// their order there, each with whether it is of the tile's buffer.
    fn members(&self, cloud: &PointCloud) -> Result<BTreeMap<(i64, i64), Vec<(usize, bool)>>, String> {
        self.check()?;
        let mut tiles: BTreeMap<(i64, i64), Vec<(usize, bool)>> = BTreeMap::new();
        for (i, p) in cloud.xyz.iter().enumerate() {
            if i % 65_536 == 0 {
                sylva_rs::util::progress::check();
            }
            if !(p[0].is_finite() && p[1].is_finite()) {
                continue;
            }
            let own = self.tile_of(p[0], p[1]);
            tiles.entry(own).or_default().push((i, false));
            if self.buffer > 0.0 {
                // How near the point is to each side of its tile says which neighbours' buffers hold it.
                let c = self.corner(own);
                let reach = |v: f64, lo: f64| [(v - lo <= self.buffer).then_some(-1), Some(0), (lo + self.size - v <= self.buffer).then_some(1)];
                for dx in reach(p[0], c[0]).into_iter().flatten() {
                    for dy in reach(p[1], c[1]).into_iter().flatten() {
                        if (dx, dy) != (0, 0) {
                            tiles.entry((own.0 + dx, own.1 + dy)).or_default().push((i, true));
                        }
                    }
                }
            }
        }
        // A tile no point of its own lies in is no tile, whatever its buffer holds.
        tiles.retain(|_, members| members.iter().any(|(_, buffer)| !buffer));
        Ok(tiles)
    }

    fn cut(&self, cloud: &PointCloud, members: &[(usize, bool)]) -> Result<PointCloud, String> {
        let idx: Vec<usize> = members.iter().map(|(i, _)| *i).collect();
        let mut tile = cloud.take(&idx);
        if self.buffer > 0.0 {
            tile.set_attr("buffer", Attr::U8(members.iter().map(|(_, buffer)| *buffer as u8).collect())).map_err(|e| e.to_string())?;
        }
        Ok(tile)
    }
}

/// Most tiles that are made into layers: more are written to files.
pub const MAX_TILE_LAYERS: usize = 64;

/// Cut a cloud into the tiles of a grid, each a layer.
pub fn tile_layers(name: &str, cloud: &PointCloud, grid: &Tiling) -> OpResult {
    let tiles = grid.members(cloud)?;
    if tiles.len() > MAX_TILE_LAYERS {
        return Err(format!("{} tiles of {} m hold points, more than the {MAX_TILE_LAYERS} that are made into layers: write them to files, or take larger tiles", tiles.len(), grid.size));
    }
    let stem = name.rsplit_once('.').map_or(name, |s| s.0);
    let mut layers = Vec::new();
    for (tile, members) in &tiles {
        sylva_rs::util::progress::check();
        let cut = grid.cut(cloud, members)?;
        let note = format!("{name}: {} tiles of {} m{}", tiles.len(), grid.size, if grid.buffer > 0.0 { format!(", each with a buffer of {} m", grid.buffer) } else { String::new() });
        layers.push(Outcome::Layer { name: format!("{stem} {}", grid.name(*tile)), path: None, cloud: cut, note });
    }
    Ok(Outcome::Many(layers))
}

/// Cut a cloud into the tiles of a grid and write each to `dir` as
/// `<x>_<y>.laz`, named by its lower left corner.
pub fn write_tiles(name: &str, cloud: &PointCloud, grid: &Tiling, dir: &Path) -> OpResult {
    let tiles = grid.members(cloud)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let task = sylva_rs::util::progress::start("Writing tiles", tiles.len() as u64);
    let mut points = 0usize;
    for (tile, members) in &tiles {
        let cut = grid.cut(cloud, members)?;
        let path = dir.join(format!("{}.laz", grid.name(*tile)));
        sylva_rs::io::write(&cut, &path).map_err(|e| format!("{}: {e}", path.display()))?;
        points += members.iter().filter(|(_, buffer)| !buffer).count();
        task.inc(1);
    }
    Ok(Outcome::Note(format!("{name}: wrote {} tiles of {} m ({points} points{}) to {}", tiles.len(), grid.size, if grid.buffer > 0.0 { format!(", and a buffer of {} m round each", grid.buffer) } else { String::new() }, dir.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lattice of points 0.5 m apart over 10 x 10 m, at three heights.
    fn lattice() -> PointCloud {
        let mut xyz = Vec::new();
        for i in 0..20 {
            for j in 0..20 {
                for k in 0..3 {
                    xyz.push([0.25 + 0.5 * i as f64, 0.25 + 0.5 * j as f64, 2.0 * k as f64]);
                }
            }
        }
        let mut cloud = PointCloud::new(xyz);
        let n = cloud.len();
        cloud.set_attr("order", Attr::U32((0..n as u32).collect())).unwrap();
        cloud
    }

    fn layer_of(outcome: OpResult) -> PointCloud {
        match outcome.expect("the step ran") {
            Outcome::Layer { cloud, .. } => cloud,
            _ => panic!("a layer was expected"),
        }
    }

    fn square(lo: f64, hi: f64, z: f64) -> Outline {
        Outline { exterior: vec![[lo, lo, z], [hi, lo, z], [hi, hi, z], [lo, hi, z]], holes: Vec::new() }
    }

    #[test]
    fn a_polygon_holds_what_is_above_and_below_it() {
        let cloud = lattice();
        // 4 x 4 m: eight points a side, at every height, wherever the corners are drawn.
        let inside = layer_of(crop("plot", &cloud, &[square(2.0, 6.0, 37.0)], "Polygons", false));
        assert_eq!(inside.len(), 8 * 8 * 3);
        assert!(inside.xyz.iter().all(|p| p[0] > 2.0 && p[0] < 6.0 && p[1] > 2.0 && p[1] < 6.0));
        let outside = layer_of(crop("plot", &cloud, &[square(2.0, 6.0, 37.0)], "Polygons", true));
        assert_eq!(inside.len() + outside.len(), cloud.len());
        // The attributes go with the points, and the points keep their order.
        let order = |c: &PointCloud| (0..c.len()).map(|i| c.attr("order").unwrap().get_f64(i) as usize).collect::<Vec<_>>();
        assert!(order(&inside).windows(2).all(|w| w[0] < w[1]));
        assert!(order(&inside).iter().all(|&i| cloud.xyz[i] == inside.xyz[order(&inside).iter().position(|&j| j == i).unwrap()]));
        // Two polygons hold what either holds; a hole holds nothing.
        let two = layer_of(crop("plot", &cloud, &[square(0.0, 1.0, 0.0), square(9.0, 10.0, 0.0)], "Polygons", false));
        assert_eq!(two.len(), 2 * 2 * 2 * 3);
        let ring = Outline { holes: vec![square(3.0, 5.0, 0.0).exterior], ..square(2.0, 6.0, 0.0) };
        assert_eq!(layer_of(crop("plot", &cloud, &[ring.clone()], "Polygons", false)).len(), (8 * 8 - 4 * 4) * 3);
        assert_eq!((ring.area(), ring.perimeter()), (16.0 - 4.0, 16.0));
        assert!(crop("plot", &cloud, &[], "Polygons", false).is_err());
        assert!(crop("plot", &cloud, &[Outline { exterior: vec![[0.0; 3], [1.0, 0.0, 0.0]], holes: Vec::new() }], "Polygons", false).is_err());
    }

    #[test]
    fn a_polygon_layer_is_written_and_read_back() {
        let mut layer = ShapeLayer::new(3, "plots".into());
        layer.polygons = vec![square(2.0, 6.0, 1.5), Outline { holes: vec![square(11.0, 12.0, 0.0).exterior], ..square(10.0, 14.0, 0.0) }];
        assert_eq!(layer.area(), 16.0 + 15.0);
        assert_eq!(layer.bounds(), Some(([2.0, 2.0, 0.0], [14.0, 14.0, 1.5])));
        let dir = std::env::temp_dir().join(format!("sylva-shapes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("plots.geojson");
        export(&layer, &path).unwrap();
        let back = read(&path, 7.0).unwrap();
        assert_eq!(back.len(), 2);
        // The file holds the outlines; the height they are drawn at is given on reading.
        let flat = |o: &Outline| (o.exterior.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>(), o.holes.len());
        assert_eq!(flat(&back[0]), flat(&layer.polygons[0]));
        assert_eq!(flat(&back[1]), flat(&layer.polygons[1]));
        assert!(back.iter().all(|o| o.exterior.iter().all(|p| p[2] == 7.0)));
        assert_eq!((back[1].area(), back[1].holes[0].len()), (15.0, 4));
        assert!(read(&dir.join("none.geojson"), 0.0).is_err());
        assert!(ShapeLayer::new(1, "empty".into()).bounds().is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_section_is_a_slab_between_the_ends_of_its_line() {
        let cloud = lattice();
        // Along y = 5 from x = 2 to 8, a metre thick: two rows of points, twelve columns, three heights.
        let section = Section { a: [2.0, 5.0], b: [8.0, 5.0], thickness: 1.0 };
        let cut = layer_of(extract_section("plot", &cloud, &section));
        assert_eq!(cut.len(), 2 * 12 * 3);
        assert!(cut.xyz.iter().all(|p| (p[1] - 5.0).abs() <= 0.5 && p[0] >= 2.0 && p[0] <= 8.0));
        assert_eq!((section.along(), section.across(), section.centre(), section.length()), ([1.0, 0.0], [0.0, 1.0], [5.0, 5.0], 6.0));
        assert_eq!(section.corners(), [[2.0, 4.5], [8.0, 4.5], [8.0, 5.5], [2.0, 5.5]]);
        // A step moves it by its own thickness, so that steps neither overlap nor leave a gap.
        let next = section.stepped(1.0);
        assert_eq!((next.a, next.b), ([2.0, 6.0], [8.0, 6.0]));
        let both = cut.len() + layer_of(extract_section("plot", &cloud, &next)).len();
        assert_eq!(both, layer_of(extract_section("plot", &cloud, &Section { a: [2.0, 5.5], b: [8.0, 5.5], thickness: 2.0 })).len());
        // Any direction: a diagonal holds the points within half its thickness of it.
        let diagonal = Section { a: [0.0, 0.0], b: [10.0, 10.0], thickness: 0.2 };
        let on = layer_of(extract_section("plot", &cloud, &diagonal));
        assert!(on.len() == 20 * 3 && on.xyz.iter().all(|p| p[0] == p[1]));
        assert!(extract_section("plot", &cloud, &Section { thickness: 0.0, ..section }).is_err());
        assert!(extract_section("plot", &cloud, &Section { b: section.a, ..section }).is_err());
    }

    #[test]
    fn tiles_hold_every_point_once_and_their_buffers_beside() {
        let cloud = lattice();
        let grid = Tiling { size: 4.0, buffer: 0.0 };
        assert_eq!((grid.tile_of(3.99, 4.0), grid.tile_of(-0.1, -4.0), grid.name((1, -2)), Tiling { size: 2.5, buffer: 0.0 }.name((1, 3))), ((0, 1), (-1, -1), "4_-8".to_string(), "2.5_7.5".to_string()));
        assert_eq!(grid.span([0.25, 0.25, 0.0], [9.75, 9.75, 4.0]), ((0, 2), (0, 2)));
        let Outcome::Many(layers) = tile_layers("plot.laz", &cloud, &grid).unwrap() else { panic!("tiles are layers") };
        assert_eq!((layers.len(), grid.members(&cloud).unwrap().len()), (9, 9));
        let mut seen = vec![0usize; cloud.len()];
        for layer in &layers {
            let Outcome::Layer { name, cloud: tile, .. } = layer else { panic!("a tile is a layer") };
            let (x, y) = name.strip_prefix("plot ").and_then(|n| n.split_once('_')).map(|(x, y)| (x.parse::<f64>().unwrap(), y.parse::<f64>().unwrap())).expect("a tile is named by its corner");
            assert!(tile.attr("buffer").is_none());
            for i in 0..tile.len() {
                let p = tile.xyz[i];
                assert!(p[0] >= x && p[0] < x + 4.0 && p[1] >= y && p[1] < y + 4.0, "{p:?} is not in tile {name}");
                seen[tile.attr("order").unwrap().get_f64(i) as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "every point is in one tile");

        // With a buffer each tile also holds what lies within it of the tile, marked.
        let buffered = Tiling { size: 4.0, buffer: 1.0 };
        let Outcome::Many(layers) = tile_layers("plot", &cloud, &buffered).unwrap() else { panic!("tiles are layers") };
        let Some(Outcome::Layer { cloud: middle, .. }) = layers.iter().find(|l| matches!(l, Outcome::Layer { name, .. } if name == "plot 4_4")) else { panic!("the middle tile is there") };
        let flag = |i: usize| middle.attr("buffer").unwrap().get_f64(i) == 1.0;
        let (own, extra): (Vec<usize>, Vec<usize>) = (0..middle.len()).partition(|&i| !flag(i));
        assert_eq!(own.len(), 8 * 8 * 3);
        // Two more points on every side, at 0.25 and 0.75 m from the tile: 12 x 12 less the 8 x 8.
        assert_eq!(extra.len(), (12 * 12 - 8 * 8) * 3);
        assert!(extra.iter().all(|&i| {
            let p = middle.xyz[i];
            let out = |v: f64| (4.0 - v).max(v - 8.0).max(0.0);
            out(p[0]).max(out(p[1])) > 0.0 && out(p[0]) <= 1.0 && out(p[1]) <= 1.0
        }));

        // Written to files, each is read back as it was cut.
        let dir = std::env::temp_dir().join(format!("sylva-tiles-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let Outcome::Note(note) = write_tiles("plot", &cloud, &grid, &dir).unwrap() else { panic!("writing gives a note") };
        assert!(note.contains("9 tiles") && note.contains(&format!("{} points", cloud.len())), "{note}");
        let files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        assert_eq!(files.len(), 9);
        assert_eq!(sylva_rs::io::read(dir.join("8_8.laz")).unwrap().len(), 4 * 4 * 3);
        std::fs::remove_dir_all(dir).unwrap();

        // Too many tiles for layers, and sizes that make no grid.
        assert!(tile_layers("plot", &cloud, &Tiling { size: 0.5, buffer: 0.0 }).err().is_some_and(|e| e.contains("write them to files")));
        for bad in [Tiling { size: 0.0, buffer: 0.0 }, Tiling { size: f64::NAN, buffer: 0.0 }, Tiling { size: 2.0, buffer: 2.0 }, Tiling { size: 2.0, buffer: -1.0 }] {
            assert!(tile_layers("plot", &cloud, &bad).is_err(), "{bad:?}");
        }
    }
}
