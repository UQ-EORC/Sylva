// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Where the scanner stood: positions read from the pulses of a layer or
//! from the files a survey leaves, to be shown with the points.

use std::path::Path;

use sylva_rs::{Point, Shots};

use crate::ops::{file_name, OpResult, Outcome};

/// A position the scanner measured from.
#[derive(Debug, Clone, PartialEq)]
pub struct Scanner {
    pub name: String,
    pub at: Point,
}

/// Most positions kept of the pulses of a moving scanner.
pub const MOST: usize = 2000;

/// Origins nearer to one another than this (m) are one position: ray clouds
/// carry them with rounding noise.
const SAME: f64 = 0.02;

/// The positions the pulses left from, in the order they come. A pulse of no
/// length says nothing of the scanner and is passed over: ray clouds hold
/// them for points whose ray was lost, with the point itself as the origin.
/// Of a moving scanner, which has about one position a pulse, evenly chosen
/// ones are kept.
pub fn from_shots(shots: &Shots) -> Vec<Scanner> {
    let cell = |p: &Point| p.map(|v| (v / SAME).floor() as i64);
    let near = |a: &Point, b: &Point| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>() < SAME * SAME;
    // The positions found, by cell: one within `SAME` lies in the same cell or one beside it.
    let mut cells: std::collections::HashMap<[i64; 3], Vec<usize>> = std::collections::HashMap::new();
    let mut found: Vec<Point> = Vec::new();
    let mut last: Option<Point> = None;
    for (i, p) in shots.origin.iter().enumerate() {
        // A scan is one position for millions of pulses on end.
        if last.is_some_and(|l| near(&l, p)) || !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let echoes = &shots.echo_range[shots.echo_start[i]..shots.echo_start[i] + shots.echo_count[i] as usize];
        let aimed = shots.direction[i].iter().map(|v| v * v).sum::<f64>() > 0.5;
        if !aimed || (!echoes.is_empty() && echoes.iter().all(|r| *r < 1e-3)) {
            continue;
        }
        let c = cell(p);
        let known = (0..27).filter_map(|k| cells.get(&[c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1])).flatten().copied().find(|&j| near(&found[j], p));
        let j = known.unwrap_or_else(|| {
            cells.entry(c).or_default().push(found.len());
            found.push(*p);
            found.len() - 1
        });
        last = Some(found[j]);
    }
    let n = found.len();
    let kept: Vec<Point> = if n > MOST { (0..MOST).map(|i| found[i * n / MOST]).collect() } else { found };
    kept.into_iter().enumerate().map(|(i, at)| Scanner { name: format!("{}", i + 1), at }).collect()
}

/// Read the positions of `path`, for `layer`: the folder of a RiSCAN PRO or
/// scanner project or of a saved coregistration, its `transforms.json`, a
/// 4x4 matrix, or a table.
pub fn load(layer: u64, path: &Path) -> OpResult {
    let scanners = read(path)?;
    let note = format!("Read {} scanner positions from {}", scanners.len(), path.display());
    Ok(Outcome::Scanners { layer, scanners, note })
}

fn read(path: &Path) -> Result<Vec<Scanner>, String> {
    let found = if path.is_dir() {
        let transforms = path.join("transforms.json");
        let matrices = with_extension(path, "dat");
        if transforms.is_file() {
            from_transforms(&transforms)?
        } else if !matrices.is_empty() {
            matrices.iter().map(|m| from_matrix(m)).collect::<Result<_, _>>()?
        } else {
            from_project(path)?
        }
    } else {
        match path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
            "json" => from_transforms(path)?,
            "dat" => vec![from_matrix(path)?],
            _ => from_table(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))?,
        }
    };
    if found.is_empty() {
        return Err(format!("{} holds no scanner positions", path.display()));
    }
    Ok(found)
}

fn with_extension(dir: &Path, ext: &str) -> Vec<std::path::PathBuf> {
    let mut found: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))).collect();
    found.sort();
    found
}

fn from_transforms(path: &Path) -> Result<Vec<Scanner>, String> {
    let scans = sylva_rs::coreg::survey::load_transforms(path).map_err(|e| e.to_string())?;
    scans
        .into_iter()
        .map(|(name, m)| {
            let entry = |r: usize| m.get(r).and_then(|row| row.get(3)).copied().filter(|v| v.is_finite()).ok_or_else(|| format!("the matrix of {name} is not 4 by 4"));
            Ok(Scanner { at: [entry(0)?, entry(1)?, entry(2)?], name: name.clone() })
        })
        .collect()
}

fn from_matrix(path: &Path) -> Result<Scanner, String> {
    let t = sylva_rs::Transform::read_matrix_file(path).map_err(|e| e.to_string())?;
    let at = t.apply(&[0.0; 3]);
    Ok(Scanner { name: path.file_stem().map_or_else(|| file_name(path), |s| s.to_string_lossy().into_owned()), at })
}

/// The positions the project registered (its SOP matrices), in the coordinates of the project.
fn from_project(dir: &Path) -> Result<Vec<Scanner>, String> {
    let project = sylva_rs::riscan::read_project(dir).map_err(|e| e.to_string())?;
    if !project.positions.is_empty() && project.positions.iter().all(|p| p.sop.is_none()) {
        return Err(format!("the {} positions of {} are not registered: coregister the scans first", project.positions.len(), dir.display()));
    }
    Ok(project.positions.iter().filter_map(|p| p.sop.map(|m| Scanner { name: p.name.clone(), at: [m[3], m[7], m[11]] })).collect())
}

/// Positions from a table separated by commas, semicolons, tabs or spaces:
/// under a heading with x, y and z, or as `x y z` or `name x y z` without one.
fn from_table(text: &str) -> Result<Vec<Scanner>, String> {
    let split = |line: &str| -> Vec<String> {
        let words: Vec<&str> = if let Some(sep) = [',', ';', '\t'].into_iter().find(|c| line.contains(*c)) { line.split(sep).collect() } else { line.split_whitespace().collect() };
        words.into_iter().map(|w| w.trim().trim_matches('"').to_string()).collect()
    };
    let mut lines = text.trim_start_matches('\u{feff}').lines().enumerate().filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#')).peekable();
    let mut columns: Option<(Option<usize>, [usize; 3])> = None;
    if let Some((_, first)) = lines.peek() {
        let heading: Vec<String> = split(first).iter().map(|w| w.to_ascii_lowercase()).collect();
        let place = |names: &[&str]| heading.iter().position(|h| names.contains(&h.as_str()));
        if let (Some(x), Some(y), Some(z)) = (place(&["x", "easting", "east"]), place(&["y", "northing", "north"]), place(&["z", "elevation", "height", "altitude"])) {
            columns = Some((place(&["name", "scan", "id", "scan_id", "position", "scanpos"]), [x, y, z]));
            lines.next();
        }
    }
    let mut out = Vec::new();
    for (k, line) in lines {
        let words = split(line);
        let (name, at) = columns.unwrap_or(if words.len() == 3 { (None, [0, 1, 2]) } else { (Some(0), [1, 2, 3]) });
        let mut p = [0.0; 3];
        for (v, i) in p.iter_mut().zip(at) {
            *v = words.get(i).and_then(|w| w.parse::<f64>().ok()).filter(|v| v.is_finite()).ok_or_else(|| format!("line {} is not a position: give x, y and z, or a name and x, y and z", k + 1))?;
        }
        let name = name.and_then(|i| words.get(i)).filter(|w| !w.is_empty()).cloned().unwrap_or_else(|| format!("{}", out.len() + 1));
        out.push(Scanner { name, at: p });
    }
    Ok(out)
}

/// The positions as a table that [`load`] reads back.
pub fn csv(scanners: &[Scanner]) -> String {
    let mut out = String::from("name,x,y,z\n");
    for s in scanners {
        out.push_str(&format!("{},{:.4},{:.4},{:.4}\n", s.name.replace([',', '"', '\n'], " "), s.at[0], s.at[1], s.at[2]));
    }
    out
}

/// The lines of the mark of a position: a tripod, with a cross at the scanner.
pub fn mark(p: Point) -> Vec<(Point, Point)> {
    let mut out: Vec<(Point, Point)> = (0..3)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / 3.0;
            (p, [p[0] + 0.5 * a.cos(), p[1] + 0.5 * a.sin(), p[2] - 1.5])
        })
        .collect();
    out.extend((0..3).map(|axis| {
        let (mut a, mut b) = (p, p);
        a[axis] -= 0.25;
        b[axis] += 0.25;
        (a, b)
    }));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_are_read_from_tables() {
        let at = |s: &[Scanner]| s.iter().map(|s| (s.name.clone(), s.at)).collect::<Vec<_>>();
        let two = vec![("A 1".to_string(), [1.0, 2.0, 3.5]), ("B".to_string(), [-4.0, 5.0, 6.0])];
        assert_eq!(at(&from_table("name,x,y,z\nA 1,1,2,3.5\nB,-4,5,6\n").unwrap()), two);
        assert_eq!(at(&from_table("# a survey\nZ;Name;Y;X\n3.5;A 1;2;1\n6;B;5;-4").unwrap()), two);
        assert_eq!(at(&from_table("1 2 3\n4 5 6").unwrap()), vec![("1".to_string(), [1.0, 2.0, 3.0]), ("2".to_string(), [4.0, 5.0, 6.0])]);
        assert_eq!(from_table("P1 1 2 3").unwrap()[0].name, "P1");
        assert!(from_table("name,x,y,z\nA,1,2,here").unwrap_err().contains("line 2"));
        let s = from_table("A,1,2,3.5\nB,-4,5,6").unwrap();
        assert_eq!(from_table(&csv(&s)).unwrap(), s);
    }

    #[test]
    fn positions_are_read_from_a_saved_coregistration() {
        let dir = std::env::temp_dir().join(format!("sylva-scanners-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(read(&dir).is_err(), "an empty folder");
        std::fs::write(dir.join("ScanPos001.dat"), "1 0 0 10\n0 1 0 20\n0 0 1 1.5\n0 0 0 1\n").unwrap();
        assert_eq!(read(&dir).unwrap(), vec![Scanner { name: "ScanPos001".into(), at: [10.0, 20.0, 1.5] }]);
        // The same places as the survey holds, which writes them.
        let (survey, _) = crate::survey::run(&crate::survey::synthetic(3, 3), &Default::default(), &|_| {}).unwrap();
        crate::survey::save(&survey, &dir).unwrap();
        let back = read(&dir).unwrap();
        assert_eq!(back.len(), survey.n_registered());
        for s in &back {
            let k = survey.scans.iter().position(|scan| scan.name == s.name).expect("a scan of the survey");
            let at = survey.scanners[k].unwrap();
            assert!((0..3).all(|i| (at[i] - s.at[i]).abs() < 1e-6), "{s:?} is not at {at:?}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn positions_are_taken_from_pulses() {
        let shots = |origin: Vec<Point>| {
            let n = origin.len();
            Shots { direction: vec![[0.0, 0.0, 1.0]; n], echo_start: vec![0; n], echo_count: vec![0; n], origin, echo_range: Vec::new(), echo_attrs: Default::default() }
        };
        let (a, b) = ([1.0, 2.0, 3.0], [5.0, 2.0, 3.0]);
        let found = from_shots(&shots(vec![a, a, [1.0001, 2.0, 3.0], b, a]));
        assert_eq!(found.iter().map(|s| s.at).collect::<Vec<_>>(), [a, b]);
        // Rounding noise across the edge of a cell, and points whose ray was lost, add none.
        let mut rays = sylva_rs::PointCloud::new(vec![[4.0, 0.0, 0.0], [7.0, 1.0, 0.0], [9.0, 9.0, 9.0], [3.0, 8.0, 1.0]]);
        for (name, v) in [("nx", [-4.0, -7.0001, 0.0, 0.0]), ("ny", [0.0, -1.0001, 0.0, 0.0]), ("nz", [0.0; 4])] {
            rays.attrs.insert(name.into(), sylva_rs::Attr::F64(v.to_vec()));
        }
        let found = from_shots(&Shots::from_ray_cloud(&rays).unwrap());
        assert_eq!(found.iter().map(|s| s.at).collect::<Vec<_>>(), [[0.0; 3]]);
        let moving = from_shots(&shots((0..10_000).map(|i| [i as f64, 0.0, 0.0]).collect()));
        assert!(moving.len() == MOST && moving[0].at[0] == 0.0 && moving[MOST - 1].at[0] > 9900.0);
    }
}
