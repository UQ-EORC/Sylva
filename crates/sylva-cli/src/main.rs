// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! `sylva` command-line tool (Rust build; the Python package ships an
//! equivalent `sylva` entry point).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sylva_rs::pointcloud::Attr;
use sylva_rs::{canopy, filters, ground, io, qsm, trees, voxel, PointCloud, Raster, Shots};

#[derive(Parser)]
#[command(name = "sylva", version, about = "TLS processing for forest ecology")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print point count, bounds and attributes.
    Info { input: PathBuf },
    /// Convert between formats, optionally voxel-thinning.
    Convert {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        voxel: Option<f64>,
    },
    /// Classify ground, build a DTM and add a height attribute.
    Ground {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value = "csf")]
        method: String,
        #[arg(long, default_value_t = 0.5)]
        resolution: f64,
        /// Also write the DTM as an ESRI ASCII grid.
        #[arg(long)]
        dtm: Option<PathBuf>,
    },
    /// Detect stems and DBH from a height-normalised cloud.
    Trees {
        input: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 0.05)]
        min_dbh: f64,
        /// Write a cloud with a tree_id attribute to this path.
        #[arg(long)]
        segment: Option<PathBuf>,
        /// Voxel size of the segmentation graph (m): the cloud above the
        /// ground cut is thinned to one point per voxel before the graph is
        /// built, so this sets its size. 0.05 halves a 2 cm plot's graph.
        #[arg(long, default_value_t = 0.03)]
        voxel: f64,
        /// With --segment, drop trees lower than this (m) after segmentation.
        #[arg(long, default_value_t = 3.0)]
        min_height: f64,
        /// With --segment, drop stems wider than 0.2 m whose height / DBH is
        /// below this (shrubs and understorey clumps fitted as stems; 10 is
        /// a usual value, 0 keeps them).
        #[arg(long, default_value_t = 0.0)]
        min_slenderness: f64,
        /// With --segment, drop stems found in fewer than --short-slices
        /// layers whose fit quality is below this (understorey clumps
        /// fitted as a stem have a poor circle in a few layers; 0.3 is a
        /// usual value, 0 keeps them).
        #[arg(long, default_value_t = 0.0)]
        min_quality_short: f64,
        /// Layers below which --min-quality-short applies.
        #[arg(long, default_value_t = 4)]
        short_slices: i64,
    },
    /// Apply a file of corrections to a segmented cloud (one with a
    /// tree_id attribute): trees deleted, merged and split, and regions
    /// handed from one tree to another. All the edits apply, or none.
    TreesEdit {
        input: PathBuf,
        output: PathBuf,
        /// The corrections, as JSON: a list of edits, or {"edits": [...]}.
        #[arg(long)]
        edits: PathBuf,
        /// The CSV of `sylva trees` for the input: trees that keep points
        /// keep their stem records from it.
        #[arg(long)]
        stems: Option<PathBuf>,
        /// Write the tree table after the edits to this CSV.
        #[arg(long)]
        trees: Option<PathBuf>,
        /// Write what each edit did to this JSON file.
        #[arg(long)]
        log: Option<PathBuf>,
        /// Refuse a reassign that would move more points than this, unless
        /// the edit sets a max_points of its own.
        #[arg(long)]
        max_points: Option<usize>,
    },
    /// Describe a segmented cloud for review, as JSON: each tree's extent,
    /// base, height range and crown radius, and the pairs of trees that touch.
    TreesReport {
        input: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Trees with points in a common cell of this size (m) touch.
        #[arg(long, default_value_t = 0.1)]
        contact: f64,
    },
    /// Canopy height model (ESRI ASCII grid) from a height-normalised cloud.
    Chm {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        resolution: f64,
    },
    /// Plant area density profile (voxel contact-frequency method).
    Pad {
        input: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        voxel: f64,
        /// Points at or below this height (m) are ground, not canopy
        /// (default: one voxel).
        #[arg(long)]
        min_height: Option<f64>,
    },
    /// Convert a ray cloud (sx,sy,sz or nx,ny,nz attributes) to a sylva shots
    /// file (.parquet): one row per pulse, misses without far points.
    Shots {
        input: PathBuf,
        output: PathBuf,
        /// Store angles and ranges in double precision.
        #[arg(long)]
        double: bool,
    },
    /// Ray-traced voxel grid from a shots file (.parquet,
    /// streamed) or a ray cloud. Writes .vox, or a text table otherwise.
    Voxel {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 0.1)]
        voxel: f64,
        /// Grid corners: x0 y0 z0 x1 y1 z1.
        #[arg(long, num_args = 6, allow_negative_numbers = true)]
        bounds: Option<Vec<f64>>,
        /// ESRI ASCII grid of terrain heights.
        #[arg(long)]
        dtm: Option<PathBuf>,
        /// Classification code of ground echoes.
        #[arg(long)]
        ground_class: Option<u8>,
        /// Echoes this close above the DTM are ground.
        #[arg(long, default_value_t = 0.2)]
        ground_distance: f64,
        #[arg(long, num_args = 0..)]
        leaf_classes: Vec<u8>,
        #[arg(long, num_args = 0..)]
        wood_classes: Vec<u8>,
        #[arg(long, default_value = "equal")]
        weighting: String,
        /// fpl, ppl, transmittance and/or bailey.
        #[arg(long, num_args = 1.., default_value = "fpl")]
        attenuation: Vec<String>,
        /// Scanner name (e.g. VZ-400) for beam-section metrics.
        #[arg(long)]
        laser: Option<String>,
        #[arg(long, default_value = "spherical")]
        lad: String,
        #[arg(long, num_args = 0..)]
        lad_params: Vec<f64>,
        /// Estimate per-tree inclination angle distributions.
        #[arg(long)]
        inclination: bool,
        /// Write the per-tree inclination distributions to this CSV.
        #[arg(long)]
        iad: Option<PathBuf>,
        #[arg(long)]
        occlusion: bool,
        #[arg(long)]
        flat_top: bool,
        #[arg(long, default_value_t = 0)]
        neighbour_priors: u32,
        #[arg(long, default_value_t = 0)]
        subvoxel_split: usize,
        /// Also write unobserved voxels.
        #[arg(long)]
        write_empty: bool,
        #[arg(long)]
        filled_only: bool,
    },
    /// Build a cylinder model of a single tree.
    Qsm {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 0.3)]
        bin_length: f64,
    },
}

fn is_shots_file(path: &std::path::Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
}

/// The cloud's heights above ground, warning when it has none and z
/// stands in: right only for a cloud that is already height-normalised.
fn heights(cloud: &PointCloud, path: &Path) -> Vec<f64> {
    if !cloud.attrs.contains_key("height") {
        eprintln!("warning: {} has no height attribute; using z as height above ground. Run `sylva ground` first unless the cloud is already height-normalised.", path.display());
    }
    cloud.heights("height")
}

/// The heights above ground of a segmented cloud, if it has them.
fn heights_if_any(c: &PointCloud) -> Option<Vec<f64>> {
    c.attrs.contains_key("height").then(|| c.heights("height"))
}

/// The tree labels of a segmented cloud.
fn tree_labels(c: &PointCloud, path: &Path) -> Result<Vec<i64>> {
    let a = c.attr_f64("tree_id").with_context(|| format!("{} has no tree_id attribute: segment it first (sylva trees --segment)", path.display()))?;
    Ok(a.iter().map(|&v| if v.is_finite() { v as i64 } else { 0 }).collect())
}

fn is_las(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz"))
}

/// The tree table as the CSV of `sylva trees`.
fn trees_csv(found: &[trees::Tree]) -> String {
    let mut text = String::from("tree_id,x,y,dbh,height,n_points,coverage,n_slices,quality\n");
    for t in found {
        text += &format!("{},{:.4},{:.4},{:.4},{:.3},{},{:.3},{},{:.3}\n", t.tree_id, t.x, t.y, t.dbh, t.height, t.n_points, t.inlier_fraction, t.n_slices, t.quality);
    }
    text
}

/// Read the CSV of `sylva trees` back into tree records, by column name.
fn read_trees_csv(path: &Path) -> Result<Vec<trees::Tree>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines.next().context("the stems file is empty")?.split(',').map(str::trim).collect();
    let column = |name: &str| header.iter().position(|h| *h == name);
    let need = |name: &str| column(name).with_context(|| format!("{} has no {name} column", path.display()));
    let (id, x, y, dbh) = (need("tree_id")?, need("x")?, need("y")?, need("dbh")?);
    let (height, n_points, coverage, n_slices, quality) = (column("height"), column("n_points"), column("coverage").or(column("inlier_fraction")), column("n_slices"), column("quality"));
    let (rmse, lean) = (column("rmse"), column("lean_deg"));
    lines
        .enumerate()
        .map(|(n, line)| {
            let cells: Vec<&str> = line.split(',').map(str::trim).collect();
            let number = |k: usize| cells.get(k).and_then(|c| c.parse::<f64>().ok());
            let or_nan = |k: Option<usize>| k.and_then(number).unwrap_or(f64::NAN);
            let must = |k: usize| number(k).with_context(|| format!("{}: row {} is not a row of numbers", path.display(), n + 2));
            Ok(trees::Tree { tree_id: must(id)? as i64, x: must(x)?, y: must(y)?, dbh: or_nan(Some(dbh)), height: or_nan(height), n_points: or_nan(n_points).max(0.0) as usize, inlier_fraction: or_nan(coverage), n_slices: or_nan(n_slices).max(0.0) as usize, rmse: or_nan(rmse), lean_deg: or_nan(lean), quality: or_nan(quality).max(0.0) })
        })
        .collect()
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Info { input } => {
            let c = io::read(&input).with_context(|| format!("reading {}", input.display()))?;
            println!("{}: {} points", input.display(), c.len());
            if let Some((lo, hi)) = c.bounds() {
                println!("  min: {lo:?}\n  max: {hi:?}");
            }
            for (k, a) in &c.attrs {
                let v = a.to_f64();
                let (mn, mx) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
                println!("  {k}: {} [{mn} .. {mx}]", a.dtype());
            }
        }
        Command::Convert { input, output, voxel } => {
            let mut c = io::read(&input)?;
            if let Some(v) = voxel {
                c = filters::voxel_downsample(&c, v, false);
            }
            io::write(&c, &output)?;
            println!("wrote {} points to {}", c.len(), output.display());
        }
        Command::Ground { input, output, method, resolution, dtm } => {
            let mut c = io::read(&input)?;
            let mask = match method.as_str() {
                "csf" => ground::csf_ground_mask(&c.xyz, &ground::CsfParams { cloth_resolution: resolution, ..Default::default() })?,
                "pmf" => ground::pmf_ground_mask(&c.xyz, &ground::PmfParams { cell_size: resolution, ..Default::default() })?,
                other => anyhow::bail!("unknown method {other:?} (csf|pmf)"),
            };
            c.attrs.insert("classification".into(), ground::classification_from_mask(&mask));
            let ground_pts: Vec<_> = c.xyz.iter().zip(&mask).filter(|(_, &m)| m).map(|(p, _)| *p).collect();
            let dtm_r = ground::make_dtm(&ground_pts, resolution, None)?;
            let h = ground::heights_above(&c.xyz, &dtm_r);
            c.attrs.insert("height".into(), Attr::F64(h));
            io::write(&c, &output)?;
            if let Some(p) = dtm {
                dtm_r.write_ascii_grid(&p, -9999.0)?;
            }
            println!("{} ground points; wrote {}", ground_pts.len(), output.display());
        }
        Command::Trees { input, output, min_dbh, segment, voxel, min_height, min_slenderness, min_quality_short, short_slices } => {
            // Only the coordinates and heights are needed; the other
            // attributes reach the segmented file by streaming the input.
            let is_las = input.extension().is_some_and(|e| e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz"));
            let mut c = if is_las { io::read_attrs(&input, Some(&["height"]))? } else { io::read(&input)? };
            let h = heights(&c, &input);
            let mut found = trees::detect_stems(&c.xyz, &h, &trees::StemParams { min_radius: min_dbh / 2.0, ..Default::default() });
            if let Some(p) = segment {
                let labels = trees::segment_trees(&c.xyz, &h, &found, &trees::SegmentParams { voxel_size: voxel, ..Default::default() });
                trees::tree_heights(&h, &labels, &mut found, 100.0);
                // Short trees and stout "stems" (understorey fitted as a stem)
                // go, duplicates merge, and the survivors are renumbered, as
                // the Python command does.
                let prune = trees::prune::PruneParams { min_height, min_slenderness, min_quality_short, short_slices, ..Default::default() };
                let (kept, labels) = trees::prune::prune_trees(&found, &labels, &prune)?;
                found = kept.into_iter().map(|(_, t)| t).collect();
                let tree_id = Attr::I32(labels.iter().map(|&l| l as i32).collect());
                drop(labels);
                let out_is_las = p.extension().is_some_and(|e| e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz"));
                if is_las && out_is_las {
                    let lo = c.bounds().map(|b| b.0);
                    let extra = std::collections::BTreeMap::from([("tree_id".to_string(), tree_id)]);
                    io::write_annotated(&input, &p, &io::WriteOptions::default(), &extra, lo)?;
                } else {
                    c.attrs.insert("tree_id".into(), tree_id);
                    io::write(&c, &p)?;
                }
            }
            let text = trees_csv(&found);
            match output {
                Some(p) => {
                    std::fs::write(&p, text)?;
                    println!("{} trees -> {}", found.len(), p.display());
                }
                None => print!("{text}"),
            }
        }
        Command::TreesEdit { input, output, edits, stems, trees: table, log, max_points } => {
            let mut ops = trees::edit::parse_edits(&std::fs::read_to_string(&edits).with_context(|| format!("reading {}", edits.display()))?).with_context(|| format!("in {}", edits.display()))?;
            if let Some(most) = max_points {
                trees::edit::limit_reassigned(&mut ops, most);
            }
            // Between LAS files only the labels and heights are held, and
            // the other attributes reach the output by streaming the input.
            let stream = is_las(&input) && is_las(&output);
            let mut c = if stream { io::read_attrs(&input, Some(&["height", "tree_id"]))? } else { io::read(&input)? };
            let h = heights_if_any(&c);
            let mut labels = tree_labels(&c, &input)?;
            let old = stems.as_deref().map(read_trees_csv).transpose()?.unwrap_or_default();
            let done = trees::edit::apply_all(&c.xyz, h.as_deref(), &mut labels, &ops)?;
            let found = trees::edit::refresh_trees(&c.xyz, h.as_deref(), &labels, &old);
            let tree_id = Attr::I32(labels.iter().map(|&l| l as i32).collect());
            if stream {
                let lo = c.bounds().map(|b| b.0);
                let extra = std::collections::BTreeMap::from([("tree_id".to_string(), tree_id)]);
                io::write_annotated(&input, &output, &io::WriteOptions::default(), &extra, lo)?;
            } else {
                c.attrs.insert("tree_id".into(), tree_id);
                io::write(&c, &output)?;
            }
            for (k, (op, a)) in ops.iter().zip(&done).enumerate() {
                let made = if a.new_trees.is_empty() { String::new() } else { format!(", new {:?}", a.new_trees) };
                let gone = if a.emptied.is_empty() { String::new() } else { format!(", emptied {:?}", a.emptied) };
                println!("{:>3} {:<12} {} points{made}{gone}", k + 1, op.name(), a.changed);
            }
            if let Some(p) = log {
                let entries: Vec<String> = ops.iter().zip(&done).map(|(op, a)| format!("  {{\"edit\": {}, \"result\": {}}}", op.to_json(), a.to_json())).collect();
                std::fs::write(&p, format!("[\n{}\n]\n", entries.join(",\n")))?;
            }
            if let Some(p) = table {
                std::fs::write(&p, trees_csv(&found))?;
            }
            println!("{} edits, {} trees -> {}", ops.len(), found.len(), output.display());
        }
        Command::TreesReport { input, output, contact } => {
            let c = if is_las(&input) { io::read_attrs(&input, Some(&["height", "tree_id"]))? } else { io::read(&input)? };
            let labels = tree_labels(&c, &input)?;
            let report = trees::edit::report_json(&c.xyz, heights_if_any(&c).as_deref(), &labels, contact)?.to_string();
            match output {
                Some(p) => {
                    std::fs::write(&p, report + "\n")?;
                    println!("report -> {}", p.display());
                }
                None => println!("{report}"),
            }
        }
        Command::Chm { input, output, resolution } => {
            let c = io::read(&input)?;
            let h = heights(&c, &input);
            let chm = ground::make_chm(&c.xyz, &h, resolution, None, 0.0)?;
            chm.write_ascii_grid(&output, -9999.0)?;
            println!("CHM {}x{} -> {}; cover(>2m)={:.2}", chm.nrows, chm.ncols, output.display(), canopy::canopy_cover(&chm.data, 2.0));
        }
        Command::Pad { input, voxel, min_height } => {
            let c = io::read(&input)?;
            let h = heights(&c, &input);
            let (z, pad) = canopy::pad_profile_voxel(&c.xyz, &h, voxel, None, 1.0, min_height.unwrap_or(voxel))?;
            println!("height,pad");
            for (zz, p) in z.iter().zip(&pad) {
                println!("{zz:.2},{p:.4}");
            }
            eprintln!("# PAI = {:.3}", pad.iter().sum::<f64>() * voxel);
        }
        Command::Shots { input, output, double } => {
            let shots = Shots::from_ray_cloud(&io::read(&input)?)?;
            io::shots::write_shots(&shots, &output, &io::shots::ShotsWriteOptions { double, ..Default::default() })?;
            println!("{} pulses, {} echoes -> {}", shots.n_shots(), shots.n_echoes(), output.display());
        }
        Command::Voxel { input, output, voxel: voxel_size, bounds, dtm, ground_class, ground_distance, leaf_classes, wood_classes, weighting, attenuation, laser, lad, lad_params, inclination, iad, occlusion, flat_top, neighbour_priors, subvoxel_split, write_empty, filled_only } => {
            let dtm = dtm.map(Raster::read_ascii_grid).transpose()?;
            let labels = voxel::EchoLabels { ground_class: ground_class.map(i64::from), ground_distance, leaf_classes: leaf_classes.iter().map(|&c| c as i64).collect(), wood_classes: wood_classes.iter().map(|&c| c as i64).collect(), ..Default::default() };
            let beam = match laser {
                Some(name) => {
                    let (diameter, divergence) = voxel::laser_spec(&name).with_context(|| format!("unknown laser {name:?}"))?;
                    Some(voxel::BeamSpec { diameter, divergence })
                }
                None => None,
            };
            let params = voxel::VoxelParams {
                voxel_size,
                bounds: bounds.map(|b| ([b[0], b[1], b[2]], [b[3], b[4], b[5]])),
                weighting: voxel::WeightMethod::parse(&weighting)?,
                occlusion,
                flat_top,
                neighbour_prior_min_rays: neighbour_priors,
                beam,
                subvoxel_split,
                lad: voxel::Lad::parse(&lad, &lad_params)?,
                attenuation: attenuation.iter().map(|m| voxel::Attenuation::parse(m)).collect::<Result<_, _>>()?,
                inclination,
                ..Default::default()
            };
            // Shots files are streamed; ray clouds have to be loaded whole.
            let (grid, n_shots) = if is_shots_file(&input) {
                let file = io::shots::ShotsFile::open(&input)?;
                (voxel::voxelize_file(&file, &params, &labels, dtm.as_ref())?, file.n_shots)
            } else {
                let shots = Shots::from_ray_cloud(&io::read(&input)?)?;
                let notes = labels.annotate(&shots, dtm.as_ref())?;
                (voxel::voxelize(&notes.inputs(&shots, dtm.as_ref()), &params)?, shots.n_shots())
            };
            let opts = voxel::WriteOptions { include_unobserved: write_empty, filled_only };
            let n = if output.extension().is_some_and(|e| e.eq_ignore_ascii_case("vox")) { grid.write_vox(&output, opts)? } else { grid.write_text(&output, opts)? };
            if let Some(p) = iad {
                grid.write_iad_csv(&p)?;
            }
            println!("{n_shots} pulses -> {}x{}x{} voxels @ {} m; wrote {n} to {}", grid.shape[0], grid.shape[1], grid.shape[2], grid.voxel_size, output.display());
        }
        Command::Qsm { input, output, bin_length } => {
            let c = io::read(&input)?;
            let model = qsm::build_qsm(&c.xyz, None, &qsm::QsmParams { bin_length, ..Default::default() })?;
            model.write_csv(&output)?;
            println!("n_cylinders: {}", model.len());
            println!("total_volume_m3: {:.5}", model.total_volume());
            println!("stem_volume_m3: {:.5}", model.stem_volume());
            println!("branch_volume_m3: {:.5}", model.branch_volume());
            println!("total_length_m: {:.3}", model.total_length());
            println!("max_branch_order: {}", model.max_branch_order());
            println!("dbh_m: {:.4}", model.dbh());
        }
    }
    Ok(())
}
