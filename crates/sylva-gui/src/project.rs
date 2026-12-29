// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! A project: a whole session in one file, to close the window on and come
//! back to. It holds every layer with its points, attributes and pulses, what
//! was measured on it (terrain, trees, crowns, structure models, leaves,
//! charts, images, a coregistration, a tree change, a voxel grid), how it is
//! drawn, the layers of polygons and the section, the camera, the settings
//! of the tools, the steps that ran and the messages. What comes back from the file is what went in, bit for bit: the
//! numbers are stored as the machine holds them, not as text.
//!
//! The file (`.sylva`) is laid out as:
//!
//! ```text
//! "SYLVAPRJ"                    8 bytes
//! arrays                        each a run of little-endian numbers, starting on a multiple of 8 bytes
//! document                      JSON (UTF-8)
//! offset and length of it       two u64, little-endian
//! "SYLVAEND"                    8 bytes
//! ```
//!
//! The document describes the session; where a value is a long list of
//! numbers it names an array instead: `{"array": "f64x3", "n": 1200, "at":
//! 4096}` is 1200 triples of f64 beginning at byte 4096. A file is written
//! beside its destination and renamed over it when complete, so that a save
//! which fails leaves the project that was there.
//!
//! Every structure is stored field by field under the fields' own names
//! ([`pack_fields!`]). A field added to a structure does not compile here
//! until it is named, either among the stored fields or, so that files
//! written before it still open, under `new` with the value those files take.
//!
//! Not kept: the lists for undoing edits, a review of the segmentation that
//! is under way, and the scans chosen for a coregistration not yet run.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Map, Value};
use sylva_rs::trees::Tree;
use sylva_rs::{Attr, PointCloud, Raster, Shots};

use crate::analysis::{Chart, QsmSet};
use crate::bundle::Step;
use crate::camera::Camera;
use crate::colour::Ramp;
use crate::layer::{Layer, Product, Source, Style};
use crate::ops::{OpResult, Outcome};
use crate::store::Store;

/// The extension of a project file.
pub const EXTENSION: &str = "sylva";
/// The layout of the file. A reader refuses a file of a later layout.
pub const FORMAT: u64 = 1;

const MAGIC: &[u8; 8] = b"SYLVAPRJ";
const END: &[u8; 8] = b"SYLVAEND";
/// The bytes after the document: its offset, its length and [`END`].
const FOOTER: u64 = 24;
/// The most bytes written or read at a time: between two such pieces a
/// save or an opening that was cancelled stops.
const PIECE: usize = 32 << 20;

/// Is this the path of a project file, by its extension.
pub fn is_project(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(EXTENSION))
}

// ------------------------------------------------------------------ the file

/// The file being written: the arrays go out as they are met, and the
/// document that names them is built beside them.
pub struct Writer {
    out: BufWriter<File>,
    at: u64,
    /// The first failure to write; nothing is written after it.
    failed: Option<std::io::Error>,
}

impl Writer {
    fn bytes(&mut self, bytes: &[u8]) {
        // In pieces, so that a save that is cancelled stops between two of them.
        for piece in bytes.chunks(PIECE) {
            sylva_rs::util::progress::check();
            if self.failed.is_none() {
                if let Err(e) = self.out.write_all(piece) {
                    self.failed = Some(e);
                }
            }
        }
        self.at += bytes.len() as u64;
    }

    /// Write `data` as an array and give the value that names it.
    fn array<T: Element>(&mut self, data: &[T]) -> Value {
        let pad = (8 - self.at % 8) % 8;
        self.bytes(&[0u8; 8][..pad as usize]);
        let at = self.at;
        self.bytes(bytemuck::cast_slice(data));
        json!({ "array": T::KIND, "n": data.len(), "at": at })
    }
}

/// The file being read.
pub struct Reader {
    file: File,
    /// Where the arrays end and the document begins.
    end: u64,
}

impl Reader {
    /// The array a value names, which must be one of `T`.
    fn array<T: Element>(&mut self, v: &Value) -> Result<Vec<T>, String> {
        let kind = v.get("array").and_then(Value::as_str).ok_or("an array is expected here")?;
        if kind != T::KIND {
            return Err(format!("an array of {} is expected here, not one of {kind}", T::KIND));
        }
        let (n, at) = (v.get("n").and_then(Value::as_u64), v.get("at").and_then(Value::as_u64));
        let (Some(n), Some(at)) = (n, at) else { return Err("an array without its length or place".into()) };
        let bytes = n.checked_mul(std::mem::size_of::<T>() as u64);
        if !bytes.and_then(|b| at.checked_add(b)).is_some_and(|last| last <= self.end && at >= MAGIC.len() as u64) {
            return Err(format!("an array of {n} {kind} at byte {at} does not lie within the file"));
        }
        let mut out = vec![T::zeroed(); n as usize];
        self.file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
        for piece in bytemuck::cast_slice_mut::<T, u8>(&mut out).chunks_mut(PIECE) {
            sylva_rs::util::progress::check();
            self.file.read_exact(piece).map_err(|e| e.to_string())?;
        }
        Ok(out)
    }
}

/// A number, or a short run of them, that an array is made of.
pub trait Element: bytemuck::Pod {
    const KIND: &'static str;
}

/// A value that can be put in a project and taken out of one.
pub trait Pack: Sized {
    fn pack(&self, w: &mut Writer) -> Value;
    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String>;
}

/// How a list of these is stored: numbers as an array, anything else one by one.
pub trait Item: Sized {
    fn pack_all(items: &[Self], w: &mut Writer) -> Value;
    fn unpack_all(v: &Value, r: &mut Reader) -> Result<Vec<Self>, String>;
}

fn pack_list<T: Pack>(items: &[T], w: &mut Writer) -> Value {
    Value::Array(items.iter().map(|x| x.pack(w)).collect())
}

fn unpack_list<T: Pack>(v: &Value, r: &mut Reader) -> Result<Vec<T>, String> {
    let list = v.as_array().ok_or("a list is expected here")?;
    list.iter().enumerate().map(|(k, x)| T::unpack(x, r).map_err(|e| within(&k.to_string(), e))).collect()
}

/// Lists of these are stored one by one.
macro_rules! listed {
    ($($t:ty),* $(,)?) => {$(
        impl Item for $t {
            fn pack_all(items: &[Self], w: &mut Writer) -> Value {
                pack_list(items, w)
            }

            fn unpack_all(v: &Value, r: &mut Reader) -> Result<Vec<Self>, String> {
                unpack_list(v, r)
            }
        }
    )*};
}

/// Lists of these are stored as arrays.
macro_rules! elements {
    ($($t:ty => $kind:literal),* $(,)?) => {$(
        impl Element for $t {
            const KIND: &'static str = $kind;
        }

        impl Item for $t {
            fn pack_all(items: &[Self], w: &mut Writer) -> Value {
                w.array(items)
            }

            fn unpack_all(v: &Value, r: &mut Reader) -> Result<Vec<Self>, String> {
                r.array(v)
            }
        }
    )*};
}
elements!(f64 => "f64", f32 => "f32", i64 => "i64", i32 => "i32", u64 => "u64", u32 => "u32", u16 => "u16", u8 => "u8", i8 => "i8", [f64; 2] => "f64x2", [f64; 3] => "f64x3", [f64; 12] => "f64x12", [f32; 3] => "f32x3", [u32; 3] => "u32x3");

impl<T: Item> Pack for Vec<T> {
    fn pack(&self, w: &mut Writer) -> Value {
        T::pack_all(self, w)
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        T::unpack_all(v, r)
    }
}

impl<T: Item> Item for Vec<T> {
    fn pack_all(items: &[Self], w: &mut Writer) -> Value {
        pack_list(items, w)
    }

    fn unpack_all(v: &Value, r: &mut Reader) -> Result<Vec<Self>, String> {
        unpack_list(v, r)
    }
}

/// A count or an index, stored as 64 bits whatever the machine.
impl Item for usize {
    fn pack_all(items: &[Self], w: &mut Writer) -> Value {
        w.array(&items.iter().map(|&x| x as u64).collect::<Vec<u64>>())
    }

    fn unpack_all(v: &Value, r: &mut Reader) -> Result<Vec<Self>, String> {
        r.array::<u64>(v)?.into_iter().map(|x| usize::try_from(x).map_err(|_| format!("{x} is too large a count for this machine"))).collect()
    }
}

impl Item for bool {
    fn pack_all(items: &[Self], w: &mut Writer) -> Value {
        w.array(&items.iter().map(|&x| x as u8).collect::<Vec<u8>>())
    }

    fn unpack_all(v: &Value, r: &mut Reader) -> Result<Vec<Self>, String> {
        Ok(r.array::<u8>(v)?.into_iter().map(|x| x != 0).collect())
    }
}

/// The error `e`, with the place it was met at.
fn within(place: &str, e: String) -> String {
    format!("{place}: {e}")
}

fn field<'a>(v: &'a Value, name: &str) -> Result<&'a Value, String> {
    v.get(name).ok_or_else(|| format!("'{name}' is missing"))
}

/// [`Pack`] for a structure, field by field under the fields' names. Every
/// field is named: one added to the structure does not compile here until it
/// is. A field added after projects were written with the structure goes
/// under `new` with the value a file without it takes, so that those files
/// still open.
macro_rules! pack_fields {
    ($t:ty { $($f:ident),* $(,)? } $(new { $($n:ident = $default:expr),* $(,)? })?) => {
        impl Pack for $t {
            fn pack(&self, w: &mut Writer) -> Value {
                let mut map = Map::new();
                $(map.insert(stringify!($f).to_string(), Pack::pack(&self.$f, w));)*
                $($(map.insert(stringify!($n).to_string(), Pack::pack(&self.$n, w));)*)?
                Value::Object(map)
            }

            fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
                Ok(Self {
                    $($f: Pack::unpack(field(v, stringify!($f))?, r).map_err(|e| within(stringify!($f), e))?,)*
                    $($($n: match v.get(stringify!($n)) {
                        Some(stored) => Pack::unpack(stored, r).map_err(|e| within(stringify!($n), e))?,
                        None => $default,
                    },)*)?
                })
            }
        }
        listed!($t);
    };
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Pack for $t {
            fn pack(&self, _: &mut Writer) -> Value {
                json!(*self)
            }

            fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
                v.as_i64().and_then(|x| <$t>::try_from(x).ok()).or_else(|| v.as_u64().and_then(|x| <$t>::try_from(x).ok())).ok_or_else(|| format!("{v} is not a whole number that fits here"))
            }
        }
    )*};
}
integers!(usize, i64, u64, i32, u32, u16, u8);

/// A number as JSON holds it: one that is not finite goes by name, since
/// JSON has none. A finite number comes back as the very same bits.
fn float(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else if v.is_nan() {
        json!("nan")
    } else if v > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

fn float_of(v: &Value) -> Result<f64, String> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => match s.as_str() {
            "nan" => Some(f64::NAN),
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    }
    .ok_or_else(|| format!("{v} is not a number"))
}

impl Pack for f64 {
    fn pack(&self, _: &mut Writer) -> Value {
        float(*self)
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        float_of(v)
    }
}

impl Pack for f32 {
    fn pack(&self, _: &mut Writer) -> Value {
        float(*self as f64)
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        float_of(v).map(|x| x as f32)
    }
}

impl Pack for bool {
    fn pack(&self, _: &mut Writer) -> Value {
        json!(*self)
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        v.as_bool().ok_or_else(|| format!("{v} is not true or false"))
    }
}

impl Pack for String {
    fn pack(&self, _: &mut Writer) -> Value {
        json!(self)
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        v.as_str().map(str::to_string).ok_or_else(|| format!("{v} is not text"))
    }
}

/// Names the library holds as constants (a status, a unit, the name of a
/// distribution). One read from a file is kept for the life of the program,
/// once however often it is read.
fn interned(name: &str) -> &'static str {
    static NAMES: std::sync::Mutex<BTreeSet<&'static str>> = std::sync::Mutex::new(BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    match names.get(name) {
        Some(known) => known,
        None => {
            let kept: &'static str = Box::leak(name.to_string().into_boxed_str());
            names.insert(kept);
            kept
        }
    }
}

impl Pack for &'static str {
    fn pack(&self, _: &mut Writer) -> Value {
        json!(self)
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        v.as_str().map(interned).ok_or_else(|| format!("{v} is not text"))
    }
}

impl Pack for PathBuf {
    fn pack(&self, _: &mut Writer) -> Value {
        json!(self.to_string_lossy())
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        v.as_str().map(PathBuf::from).ok_or_else(|| format!("{v} is not a path"))
    }
}

impl Pack for Value {
    fn pack(&self, _: &mut Writer) -> Value {
        self.clone()
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        Ok(v.clone())
    }
}

impl<T: Pack> Pack for Option<T> {
    fn pack(&self, w: &mut Writer) -> Value {
        self.as_ref().map_or(Value::Null, |x| x.pack(w))
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        if v.is_null() {
            Ok(None)
        } else {
            T::unpack(v, r).map(Some)
        }
    }
}

impl<T: Pack> Item for Option<T> {
    fn pack_all(items: &[Self], w: &mut Writer) -> Value {
        pack_list(items, w)
    }

    fn unpack_all(v: &Value, r: &mut Reader) -> Result<Vec<Self>, String> {
        unpack_list(v, r)
    }
}

impl<T: Pack> Pack for Box<T> {
    fn pack(&self, w: &mut Writer) -> Value {
        (**self).pack(w)
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        T::unpack(v, r).map(Box::new)
    }
}

impl<T: Pack> Pack for Arc<T> {
    fn pack(&self, w: &mut Writer) -> Value {
        (**self).pack(w)
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        T::unpack(v, r).map(Arc::new)
    }
}

/// A few values of one kind, stored one by one (a list of many is a `Vec`).
impl<T: Pack, const N: usize> Pack for [T; N] {
    fn pack(&self, w: &mut Writer) -> Value {
        pack_list(self, w)
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        let list: Vec<T> = unpack_list(v, r)?;
        let n = list.len();
        list.try_into().map_err(|_| format!("{N} values are expected here, not {n}"))
    }
}

impl<A: Pack, B: Pack> Pack for (A, B) {
    fn pack(&self, w: &mut Writer) -> Value {
        Value::Array(vec![self.0.pack(w), self.1.pack(w)])
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        match v.as_array().map(Vec::as_slice) {
            Some([a, b]) => Ok((A::unpack(a, r)?, B::unpack(b, r)?)),
            _ => Err("a pair is expected here".into()),
        }
    }
}

impl<A: Pack, B: Pack> Item for (A, B) {
    fn pack_all(items: &[Self], w: &mut Writer) -> Value {
        pack_list(items, w)
    }

    fn unpack_all(v: &Value, r: &mut Reader) -> Result<Vec<Self>, String> {
        unpack_list(v, r)
    }
}

impl<K: Pack + Ord, V: Pack> Pack for BTreeMap<K, V> {
    fn pack(&self, w: &mut Writer) -> Value {
        Value::Array(self.iter().map(|(k, x)| Value::Array(vec![k.pack(w), x.pack(w)])).collect())
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        Ok(unpack_list::<(K, V)>(v, r)?.into_iter().collect())
    }
}

impl<T: Pack + Ord> Pack for BTreeSet<T> {
    fn pack(&self, w: &mut Writer) -> Value {
        Value::Array(self.iter().map(|x| x.pack(w)).collect())
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        Ok(unpack_list::<T>(v, r)?.into_iter().collect())
    }
}

listed!(String, sylva_rs::coreg::icp::Mat4, [usize; 2]);

// ------------------------------------------------- the library's own values

impl Pack for sylva_rs::coreg::icp::Mat4 {
    fn pack(&self, w: &mut Writer) -> Value {
        pack_list(self.as_slice(), w)
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        let m: [f64; 16] = Pack::unpack(v, r)?;
        Ok(Self::from_column_slice(&m))
    }
}

impl Pack for nalgebra::Matrix6<f64> {
    fn pack(&self, w: &mut Writer) -> Value {
        pack_list(self.as_slice(), w)
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        let m: [f64; 36] = Pack::unpack(v, r)?;
        Ok(Self::from_column_slice(&m))
    }
}

impl Pack for sylva_rs::transform::Transform {
    fn pack(&self, w: &mut Writer) -> Value {
        self.0.pack(w)
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        Pack::unpack(v, r).map(Self)
    }
}

impl Pack for Attr {
    fn pack(&self, w: &mut Writer) -> Value {
        let data = match self {
            Attr::F64(x) => x.pack(w),
            Attr::F32(x) => x.pack(w),
            Attr::I64(x) => x.pack(w),
            Attr::I32(x) => x.pack(w),
            Attr::U32(x) => x.pack(w),
            Attr::U16(x) => x.pack(w),
            Attr::U8(x) => x.pack(w),
            Attr::I8(x) => x.pack(w),
            Attr::Bool(x) => x.pack(w),
        };
        json!({ "type": self.dtype(), "data": data })
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        let data = field(v, "data")?;
        match v.get("type").and_then(Value::as_str) {
            Some("float64") => Pack::unpack(data, r).map(Attr::F64),
            Some("float32") => Pack::unpack(data, r).map(Attr::F32),
            Some("int64") => Pack::unpack(data, r).map(Attr::I64),
            Some("int32") => Pack::unpack(data, r).map(Attr::I32),
            Some("uint32") => Pack::unpack(data, r).map(Attr::U32),
            Some("uint16") => Pack::unpack(data, r).map(Attr::U16),
            Some("uint8") => Pack::unpack(data, r).map(Attr::U8),
            Some("int8") => Pack::unpack(data, r).map(Attr::I8),
            Some("bool") => Pack::unpack(data, r).map(Attr::Bool),
            other => Err(format!("an attribute cannot be of the type {}", other.unwrap_or("that is not named"))),
        }
    }
}

impl Pack for PointCloud {
    fn pack(&self, w: &mut Writer) -> Value {
        let PointCloud { xyz, attrs } = self;
        json!({ "xyz": xyz.pack(w), "attrs": attrs.pack(w) })
    }

    fn unpack(v: &Value, r: &mut Reader) -> Result<Self, String> {
        let xyz: Vec<sylva_rs::Point> = Pack::unpack(field(v, "xyz")?, r).map_err(|e| within("xyz", e))?;
        let attrs: BTreeMap<String, Attr> = Pack::unpack(field(v, "attrs")?, r).map_err(|e| within("attrs", e))?;
        if let Some((name, a)) = attrs.iter().find(|(_, a)| a.len() != xyz.len()) {
            return Err(format!("the attribute {name} has {} values for {} points", a.len(), xyz.len()));
        }
        Ok(PointCloud { xyz, attrs })
    }
}

/// The settings a voxel grid was traced under, as the tools' settings are stored.
impl Pack for sylva_rs::voxel::VoxelParams {
    fn pack(&self, _: &mut Writer) -> Value {
        self.store()
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        let mut p = Self::default();
        p.recall(v);
        Ok(p)
    }
}

impl Pack for sylva_rs::change::qsm::Fate {
    fn pack(&self, _: &mut Writer) -> Value {
        use sylva_rs::change::qsm::Fate;
        json!(match self {
            Fate::Survivor => "survivor",
            Fate::Death => "death",
            Fate::Recruit => "recruit",
        })
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        use sylva_rs::change::qsm::Fate;
        match v.as_str() {
            Some("survivor") => Ok(Fate::Survivor),
            Some("death") => Ok(Fate::Death),
            Some("recruit") => Ok(Fate::Recruit),
            _ => Err(format!("{v} is not the fate of a tree")),
        }
    }
}

pack_fields!(Tree { tree_id, x, y, dbh, height, n_points, inlier_fraction, n_slices, rmse, lean_deg, quality });
pack_fields!(Raster { data, nrows, ncols, xmin, ymin, resolution });
pack_fields!(Shots { origin, direction, echo_start, echo_count, echo_range, echo_attrs });
pack_fields!(sylva_rs::qsm::buttress::Buttress { vertices, faces, volume, top, top_z, heights, areas, solidities, open });
pack_fields!(sylva_rs::qsm::plot::PlotModels { models, buttresses, skipped, points, heights });
pack_fields!(sylva_rs::qsm::plot::TableRow { tree_id, points, volume_m3, dbh_m, height_m, n_cylinders, measured_volume, measured_length, buttress_m3, buttress_top_m });
pack_fields!(sylva_rs::leaves::LeafMesh { vertices, faces, centres, normals, inclination, cylinder, leaf_area });
pack_fields!(sylva_rs::voxel::RayVoxels { origin, voxel_size, shape, params, has_leaf, has_wood, f, i, ppl_lambda, subvoxel_counts, ground_height, wood_volume, predominant_tree, tree_iad });
pack_fields!(sylva_rs::voxel::TreeIad { bin_centres, liad, wiad, piad, liad_bailey, wiad_bailey, piad_bailey, g_leaf, g_wood, g_plant, bailey_g_leaf, bailey_g_wood, leaf_hits, wood_hits, liad_de_wit, wiad_de_wit, piad_de_wit });
pack_fields!(sylva_rs::coreg::survey::SurveyResult { pairs, poses, reference, optimisation, registered, seconds, edge_to_pair });
pack_fields!(sylva_rs::coreg::survey::ScanSummary { name, n_points, n_stems, error, source, levelling });
pack_fields!(sylva_rs::coreg::pipeline::PairResult { i, j, name_i, name_j, transform, coarse_transform, stem_match, reflector_match, icp, success, reason, seconds, matched_source, matched_target, coarse_stem_rmse, fine_stem_rmse, fitness_above, rival, used_icp, ground_offset, trusted });
pack_fields!(sylva_rs::coreg::pipeline::ScanFeatures { name, n_points, ground, stems, stem_map_name, icp_points, reflectors, icp_heights, levelling, origin, source, seconds, error });
pack_fields!(sylva_rs::coreg::ground::GroundModel { nx, ny, elevation, origin, cell_size, observed });
pack_fields!(sylva_rs::coreg::stemmap::StemRecord { x, y, z, dbh, axis, reference_height, n_slices, n_points, rmse, coverage, lean_deg });
pack_fields!(sylva_rs::coreg::reflectors::Reflector { x, y, z, reflectance, diameter, n_points, name });
pack_fields!(crate::align::Shown { positions, strength });
pack_fields!(crate::align::Prepared { shown, features, icp });
pack_fields!(crate::align::Target { kind, at, n_points, about, used });
pack_fields!(sylva_rs::coreg::matching::StemMatch { transform, n_inliers, inlier_rmse, score, correspondences, n_source, n_target, success, ambiguity, rival });
pack_fields!(sylva_rs::coreg::reflectors::ReflectorMatch { transform, n_inliers, rmse, correspondences, success });
pack_fields!(sylva_rs::coreg::icp::IcpResult { transform, fitness, inlier_rmse, n_correspondences, iterations, converged, history, information });
pack_fields!(sylva_rs::coreg::icp::PlaneInformation { hessian, sigma, n });
pack_fields!(sylva_rs::coreg::posegraph::Optimisation { poses, iterations, converged, initial_error, final_error, rejected_edges, edge_errors });
pack_fields!(sylva_rs::change::summary::Quantity { name, unit, estimate, low, high });
pack_fields!(sylva_rs::change::qsm::PlotRow { fate, id_a, id_b, volume_a, volume_b, change, trusted_change, untrusted_change, trusted_sigma, stem_change, branch_change, taper_increment, taper_sigma, height_a, height_b, n_matched, n_lost, n_unobserved, n_present, n_new, note });
pack_fields!(sylva_rs::change::qsm::PlotTotals { n_survivors, n_deaths, n_recruits, n_unmodelled, growth, growth_trusted, growth_sigma, mortality, recruitment, net, net_trusted });

// ------------------------------------------------------ the viewer's values

pack_fields!(Chart { title, x_label, y_label, series, summary, scatter, centred });
pack_fields!(crate::pulses::Picture { title, size, rgba, summary });
pack_fields!(QsmSet { models, table, volume });
pack_fields!(crate::survey::Survey { label, scans, result, report, json, scanners, links });
pack_fields!(crate::scanners::Scanner { name, at });
pack_fields!(crate::survey::Link { i, j, accepted, fitness, rmse, reason });
pack_fields!(crate::epochs::EpochChange { other, rows, summary, models, model_totals });
pack_fields!(crate::epochs::Row { status, id_a, id_b, dbh_a, dbh_b, height_a, height_b, d_dbh, d_dbh_se, d_height, d_height_se, dbh_change, height_change });
pack_fields!(Step { name, unix_time, seconds, ok, cancelled, message, settings, command });
pack_fields!(Camera { target, yaw, pitch, distance, fov, ortho });
pack_fields!(Style { source, ramp, min, max, auto_range, labels, solid } new { show = None });
pack_fields!(crate::shapes::Outline { exterior, holes });
pack_fields!(crate::shapes::ShapeLayer { id, name, visible, colour, polygons, path });
pack_fields!(crate::shapes::Section { a, b, thickness });

impl Pack for crate::align::Kind {
    fn pack(&self, _: &mut Writer) -> Value {
        json!(self.name())
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        use crate::align::Kind;
        [Kind::Listed, Kind::Reflector, Kind::Sphere].into_iter().find(|k| v.as_str() == Some(k.name())).ok_or_else(|| format!("{v} is not a kind of target"))
    }
}

impl Pack for Ramp {
    fn pack(&self, _: &mut Writer) -> Value {
        json!(self.name())
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        Ramp::ALL.into_iter().find(|r| Some(r.name()) == v.as_str()).ok_or_else(|| format!("{v} is not a colour ramp"))
    }
}

impl Pack for Source {
    fn pack(&self, _: &mut Writer) -> Value {
        match self {
            Source::Solid => json!("solid"),
            Source::Rgb => json!("rgb"),
            Source::Elevation => json!("elevation"),
            Source::Attr(name) => json!({ "attribute": name }),
        }
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        match (v.as_str(), v.get("attribute").and_then(Value::as_str)) {
            (Some("solid"), _) => Ok(Source::Solid),
            (Some("rgb"), _) => Ok(Source::Rgb),
            (Some("elevation"), _) => Ok(Source::Elevation),
            (None, Some(name)) => Ok(Source::Attr(name.to_string())),
            _ => Err(format!("{v} is not what a layer is coloured by")),
        }
    }
}

impl Pack for Product {
    fn pack(&self, _: &mut Writer) -> Value {
        match self {
            Product::Points => json!("points"),
            Product::Terrain => json!("terrain"),
            Product::Stems => json!("stems"),
            Product::Models => json!("models"),
            Product::Leaves => json!("leaves"),
            Product::Survey => json!("survey"),
            Product::Scanners => json!("scanners"),
            Product::Change => json!("change"),
            Product::Chart(k) => json!({ "chart": k }),
            Product::Picture(k) => json!({ "picture": k }),
        }
    }

    fn unpack(v: &Value, _: &mut Reader) -> Result<Self, String> {
        let place = |name: &str| v.get(name).and_then(Value::as_u64).map(|k| k as usize);
        match v.as_str() {
            Some("points") => Ok(Product::Points),
            Some("terrain") => Ok(Product::Terrain),
            Some("stems") => Ok(Product::Stems),
            Some("models") => Ok(Product::Models),
            Some("leaves") => Ok(Product::Leaves),
            Some("survey") => Ok(Product::Survey),
            Some("scanners") => Ok(Product::Scanners),
            Some("change") => Ok(Product::Change),
            _ => place("chart").map(Product::Chart).or_else(|| place("picture").map(Product::Picture)).ok_or_else(|| format!("{v} is not a product of a layer")),
        }
    }
}

// ------------------------------------------------------------- the session

/// A layer as a project holds it: everything of a [`Layer`] that is not
/// made again from the rest (what is on the GPU, the order of display) and
/// is not an edit under way.
pub struct LayerState {
    pub name: String,
    /// The file the layer was read from or last saved to, if any.
    pub path: Option<PathBuf>,
    pub visible: bool,
    pub style: Style,
    pub show_points: bool,
    pub hidden: BTreeSet<Product>,
    pub selected_tree: Option<i64>,
    pub reviewed: BTreeSet<i32>,
    pub labels_edited: bool,
    pub cloud: Arc<PointCloud>,
    pub shots: Option<Arc<Shots>>,
    pub trees: Vec<Tree>,
    pub crowns: BTreeMap<i64, [f64; 4]>,
    pub dtm: Option<Raster>,
    pub qsm: Option<Box<QsmSet>>,
    pub leaves: Option<Arc<sylva_rs::leaves::LeafMesh>>,
    pub charts: Vec<Chart>,
    pub pictures: Vec<crate::pulses::Picture>,
    pub survey: Option<Box<crate::survey::Survey>>,
    pub epochs: Option<Box<crate::epochs::EpochChange>>,
    pub voxels: Option<Arc<sylva_rs::voxel::RayVoxels>>,
    pub labels_by_hand: bool,
    pub stems_by_hand: bool,
    pub labels_outdated: bool,
    pub scanners: Vec<crate::scanners::Scanner>,
}
pack_fields!(LayerState { name, path, visible, style, show_points, hidden, selected_tree, reviewed, labels_edited, cloud, shots, trees, crowns, dtm, qsm, leaves, charts, pictures, survey, epochs, voxels } new { labels_by_hand = false, stems_by_hand = false, labels_outdated = false, scanners = Vec::new() });

impl LayerState {
    pub fn of(l: &Layer) -> LayerState {
        LayerState {
            name: l.name.clone(),
            path: l.path.clone(),
            visible: l.visible,
            style: l.style.clone(),
            show_points: l.show_points,
            hidden: l.hidden.clone(),
            selected_tree: l.selected_tree,
            // While the segmentation is under review, the trees done are with the review.
            reviewed: l.review.as_ref().map_or_else(|| l.reviewed.clone(), |r| r.done.clone()),
            labels_edited: l.labels_edited,
            cloud: l.cloud.clone(),
            shots: l.shots.clone(),
            trees: l.trees.clone(),
            crowns: l.crowns.clone(),
            dtm: l.dtm.clone(),
            qsm: l.qsm.clone(),
            leaves: l.leaves.clone(),
            charts: l.charts.clone(),
            pictures: l.pictures.clone(),
            survey: l.survey.clone(),
            epochs: l.epochs.clone(),
            voxels: l.voxels.clone(),
            labels_by_hand: l.labels_by_hand,
            stems_by_hand: l.stems_made_by_hand(),
            labels_outdated: l.labels_outdated,
            scanners: l.scanners.clone(),
        }
    }

    /// Give a layer made of this state's points the rest of what it held.
    pub fn restore(self, l: &mut Layer) {
        let LayerState { name: _, path: _, visible, style, show_points, hidden, selected_tree, reviewed, labels_edited, cloud: _, shots, trees, crowns, dtm, qsm, leaves, charts, pictures, survey, epochs, voxels, labels_by_hand, stems_by_hand, labels_outdated, scanners } = self;
        l.visible = visible;
        l.style = style;
        l.check_source();
        l.show_points = show_points;
        l.hidden = hidden;
        l.selected_tree = selected_tree.filter(|id| trees.iter().any(|t| t.tree_id == *id));
        l.reviewed = reviewed;
        l.labels_edited = labels_edited;
        l.shots = shots;
        l.trees = trees;
        l.crowns = crowns;
        l.dtm = dtm;
        l.qsm_stale = qsm.is_some();
        l.qsm = qsm;
        l.leaves_stale = leaves.is_some();
        l.leaves = leaves;
        l.charts = charts;
        l.pictures = pictures;
        l.survey = survey;
        l.epochs = epochs;
        l.voxels = voxels;
        l.labels_by_hand = labels_by_hand;
        l.stems_by_hand = stems_by_hand;
        l.labels_outdated = labels_outdated;
        l.scanners = scanners;
        l.colours_stale = true;
        l.overlay_stale = true;
        // What the project holds is in a file.
        l.unsaved = false;
    }

    /// What a file must not hold if the viewer is to draw it: a damaged file
    /// is refused here rather than met later as an index out of range.
    fn check(&self) -> Result<(), String> {
        let mesh = |what: &str, vertices: usize, faces: &[[u32; 3]]| match faces.iter().flatten().find(|&&k| k as usize >= vertices) {
            Some(k) => Err(format!("{what}: a face names vertex {k} of {vertices}")),
            None => Ok(()),
        };
        if let Some(dtm) = &self.dtm {
            if dtm.nrows.checked_mul(dtm.ncols) != Some(dtm.data.len()) {
                return Err(format!("the terrain model has {} values for {} rows of {}", dtm.data.len(), dtm.nrows, dtm.ncols));
            }
        }
        if let Some(leaves) = &self.leaves {
            mesh("the leaves", leaves.vertices.len(), &leaves.faces)?;
        }
        if let Some(set) = &self.qsm {
            for (id, b) in &set.models.buttresses {
                mesh(&format!("the buttress of tree {id}"), b.vertices.len(), &b.faces)?;
            }
        }
        for p in &self.pictures {
            if p.size[0].checked_mul(p.size[1]).and_then(|n| n.checked_mul(4)) != Some(p.rgba.len()) {
                return Err(format!("the image {} has {} bytes for {} x {} pixels", p.title, p.rgba.len(), p.size[0], p.size[1]));
            }
        }
        if let Some(shots) = &self.shots {
            let n = shots.origin.len();
            let echoes = shots.echo_range.len();
            let within = shots.echo_start.iter().zip(&shots.echo_count).all(|(&s, &c)| s.checked_add(c as usize).is_some_and(|last| last <= echoes));
            if shots.direction.len() != n || shots.echo_start.len() != n || shots.echo_count.len() != n || !within || shots.echo_attrs.values().any(|a| a.len() != echoes) {
                return Err("the pulses and their echoes do not agree in number".into());
            }
        }
        if let Some(grid) = &self.voxels {
            let cells = grid.shape.iter().try_fold(1usize, |n, &k| n.checked_mul(k));
            // A group of values that was switched off is empty.
            if grid.f.iter().any(|x| !x.is_empty() && Some(x.len()) != cells) || grid.i.iter().any(|x| !x.is_empty() && Some(x.len()) != cells) {
                return Err("the voxel grid does not hold a value for every voxel".into());
            }
        }
        Ok(())
    }
}

/// A session as a project holds it.
pub struct Project {
    pub layers: Vec<LayerState>,
    /// The selected layer, by its place among the layers.
    pub selected: Option<usize>,
    pub camera: Camera,
    /// The scene origin the camera's pivot is an offset from.
    pub origin: Option<[f64; 3]>,
    /// The settings of the tools, as *Export settings* writes them.
    pub settings: Value,
    /// The steps that ran.
    pub history: Vec<Step>,
    /// The messages, errors marked.
    pub messages: Vec<(bool, String)>,
    /// The layers of polygons.
    pub shapes: Vec<crate::shapes::ShapeLayer>,
    /// The section through the scene, if one is placed.
    pub section: Option<crate::shapes::Section>,
}
pack_fields!(Project { layers, selected, camera, origin, settings, history, messages, shapes, section });

/// A project read from a file, with where it came from.
pub struct Opened {
    pub project: Project,
    pub path: PathBuf,
    pub note: String,
}

fn count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (k, c) in s.chars().enumerate() {
        if k > 0 && (s.len() - k).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn summary(p: &Project) -> String {
    let points: usize = p.layers.iter().map(|l| l.cloud.len()).sum();
    format!("{} layer{} and {} points", p.layers.len(), if p.layers.len() == 1 { "" } else { "s" }, count(points))
}

/// The path a project is written to before it takes the place of `path`.
fn part(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    path.with_file_name(name)
}

/// Write `project` to the file `out`, with `saved_unix` as the time of saving.
fn write(project: &Project, out: &Path, saved_unix: u64) -> Result<(), String> {
    write_file(out, |w| {
        let mut document = json!({ "sylva_project": FORMAT, "program": "sylva-gui", "version": env!("CARGO_PKG_VERSION"), "saved_unix": saved_unix });
        document["session"] = project.pack(w);
        document
    })
}

/// Write a file of arrays and the document that `make` builds of them.
fn write_file(out: &Path, make: impl FnOnce(&mut Writer) -> Value) -> Result<(), String> {
    if cfg!(target_endian = "big") {
        return Err("projects are written on little-endian machines only".into());
    }
    let file = File::create(out).map_err(|e| e.to_string())?;
    let mut w = Writer { out: BufWriter::with_capacity(1 << 20, file), at: 0, failed: None };
    w.bytes(MAGIC);
    let document = make(&mut w);
    let text = serde_json::to_vec(&document).map_err(|e| e.to_string())?;
    let at = w.at;
    w.bytes(&text);
    w.bytes(&at.to_le_bytes());
    w.bytes(&(text.len() as u64).to_le_bytes());
    w.bytes(END);
    if let Some(e) = w.failed {
        return Err(e.to_string());
    }
    let file = w.out.into_inner().map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())
}

/// Write `project` to `path`. The file is written beside `path` and renamed
/// over it once complete, so a save that fails leaves what was there.
pub fn write_project(project: &Project, path: &Path) -> Result<(), String> {
    in_place(path, part(path), |out| write(project, out, crate::bundle::now())).map_err(|e| format!("{}: {e}", path.display()))
}

/// Have `write` write the file `part`, and rename it to `path` once complete.
fn in_place(path: &Path, part: PathBuf, write: impl FnOnce(&Path) -> Result<(), String>) -> Result<(), String> {
    /// The file being written, removed unless it took its place: when the
    /// save fails, and when it is cancelled and unwinds through here.
    struct Unfinished(PathBuf);
    impl Drop for Unfinished {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let part = Unfinished(part);
    write(&part.0).and_then(|()| std::fs::rename(&part.0, path).map_err(|e| e.to_string()))
}

/// Write one value to a file of its own, laid out as a project is, with the
/// `key` it is asked for by. Two that write it at once do not get in each
/// other's way.
pub fn pack_file<T: Pack>(what: &T, key: &str, path: &Path) -> Result<(), String> {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    in_place(path, path.with_extension(format!("{}-{count}.part", std::process::id())), |out| {
        write_file(out, |w| {
            let what = what.pack(w);
            json!({ "key": key, "what": what })
        })
    })
}

/// Read what [`pack_file`] wrote, if it was written with this `key`.
pub fn unpack_file<T: Pack>(path: &Path, key: &str) -> Result<T, String> {
    let (document, mut reader) = open_file(path)?;
    if document.get("key").and_then(Value::as_str) != Some(key) {
        return Err("it was written for something else".into());
    }
    T::unpack(field(&document, "what")?, &mut reader)
}

/// The document of a file laid out as a project is, and a reader of its arrays.
fn open_file(path: &Path) -> Result<(Value, Reader), String> {
    if cfg!(target_endian = "big") {
        return Err("projects are read on little-endian machines only".into());
    }
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut magic = [0u8; 8];
    if len < MAGIC.len() as u64 + FOOTER || file.read_exact(&mut magic).is_err() || &magic != MAGIC {
        return Err("this is not a Sylva project".into());
    }
    let mut footer = [0u8; FOOTER as usize];
    file.seek(SeekFrom::Start(len - FOOTER)).and_then(|_| file.read_exact(&mut footer)).map_err(|e| e.to_string())?;
    let word = |k: usize| u64::from_le_bytes(footer[8 * k..8 * k + 8].try_into().expect("eight bytes"));
    let (at, size) = (word(0), word(1));
    if &footer[16..] != END || at.checked_add(size) != Some(len - FOOTER) || at < MAGIC.len() as u64 {
        return Err("the project is incomplete: it was cut short or damaged".into());
    }
    let mut text = vec![0u8; size as usize];
    file.seek(SeekFrom::Start(at)).and_then(|_| file.read_exact(&mut text)).map_err(|e| e.to_string())?;
    let document: Value = serde_json::from_slice(&text).map_err(|e| format!("the project's description cannot be read: {e}"))?;
    Ok((document, Reader { file, end: at }))
}

/// The document of a project file and a reader of its arrays.
fn open(path: &Path) -> Result<(Value, Reader), String> {
    let (document, reader) = open_file(path)?;
    match document.get("sylva_project").and_then(Value::as_u64) {
        Some(format) if format <= FORMAT => Ok((document, reader)),
        Some(format) => Err(format!("the project was written by a later version of Sylva ({}), in a layout ({format}) this version ({}) does not read", document.get("version").and_then(Value::as_str).unwrap_or("unknown"), env!("CARGO_PKG_VERSION"))),
        None => Err("this is not a Sylva project".into()),
    }
}

/// Read the project at `path`.
pub fn read_project(path: &Path) -> Result<Project, String> {
    let read = || {
        let (document, mut reader) = open(path)?;
        let project = Project::unpack(field(&document, "session")?, &mut reader)?;
        for l in &project.layers {
            l.check().map_err(|e| within(&l.name, e))?;
        }
        Ok(project)
    };
    read().map_err(|e: String| format!("{}: {e}", path.display()))
}

/// Save a session. `ids` are the layers of `project`, in its order: with
/// their clouds they tell, when the save is done, which layers still hold
/// what was written.
pub fn save(project: &Project, ids: &[u64], path: &Path) -> OpResult {
    write_project(project, path)?;
    let bytes = std::fs::metadata(path).map_or(0, |m| m.len());
    let note = format!("Saved the project to {}: {}, {:.1} MB", path.display(), summary(project), bytes as f64 / 1e6);
    Ok(Outcome::ProjectSaved { path: path.to_path_buf(), layers: ids.iter().copied().zip(project.layers.iter().map(|l| l.cloud.clone())).collect(), note })
}

/// Open a project, to take the place of the session.
pub fn load(path: &Path) -> OpResult {
    let project = read_project(path)?;
    let note = format!("Opened the project {}: {}", path.display(), summary(&project));
    Ok(Outcome::Project(Box::new(Opened { project, path: path.to_path_buf(), note })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::viewer::Viewer;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sylva-project-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The session of a viewer, as the application takes it for a save.
    fn session(viewer: &Viewer) -> Project {
        Project {
            layers: viewer.layers.iter().map(LayerState::of).collect(),
            selected: viewer.layers.len().checked_sub(1),
            camera: viewer.camera.clone(),
            origin: viewer.origin,
            settings: json!({ "tools": { "dtm_resolution": 0.5 } }),
            history: vec![Step { name: "Ground and heights".into(), unix_time: 1_765_000_000, seconds: 0.25, ok: true, cancelled: false, message: "done".into(), settings: Some(json!({ "a": [1, 2.5, "nan"] })), command: Some("sylva ground a.laz".into()) }],
            messages: vec![(false, "Read 3 points".into()), (true, "a step failed".into())],
            shapes: viewer.shapes.clone(),
            section: viewer.section,
        }
    }

    /// Run a step on the viewer as it stands and apply what comes of it.
    fn apply(viewer: &mut Viewer, step: impl FnOnce(&Viewer) -> OpResult) -> u64 {
        let outcome = step(viewer).expect("the step ran");
        viewer.apply(outcome).0.expect("the step concerns a layer")
    }

    /// A plot taken through every tool whose result a layer keeps.
    fn worked_session() -> Viewer {
        fn cloud(v: &Viewer, id: u64) -> Arc<PointCloud> {
            v.layer(id).unwrap().cloud.clone()
        }
        fn trees(v: &Viewer, id: u64) -> Vec<Tree> {
            v.layer(id).unwrap().trees.clone()
        }
        fn epoch(l: &Layer) -> crate::epochs::Epoch<'_> {
            crate::epochs::Epoch { name: &l.name, cloud: &l.cloud, trees: &l.trees, qsm: l.qsm.as_deref() }
        }
        let mut viewer = Viewer::new(None);
        let v = &mut viewer;
        let id = apply(v, |_| crate::ops::synthetic_plot());
        apply(v, |v| crate::ops::ground_and_heights(id, &cloud(v, id), &crate::ops::GroundMethod::Csf(Default::default()), 0.5));
        apply(v, |v| crate::ops::detect_stems(id, &cloud(v, id), &Default::default()));
        apply(v, |v| crate::ops::segment_trees(id, &cloud(v, id), &trees(v, id), &Default::default(), 100.0));
        apply(v, |v| crate::analysis::crown_metrics(id, &cloud(v, id), 0.1));
        apply(v, |v| crate::analysis::leaf_wood(id, &cloud(v, id), &Default::default()));
        apply(v, |v| crate::analysis::leaf_angles(id, &cloud(v, id), &Default::default()));
        apply(v, |v| crate::analysis::pad_profile(id, &cloud(v, id), &Default::default()));
        apply(v, |v| crate::analysis::stem_quality(id, &cloud(v, id), &trees(v, id), &Default::default()));
        apply(v, |v| crate::analysis::build_qsms(id, &cloud(v, id), &trees(v, id), &Default::default()));
        apply(v, |v| crate::analysis::add_leaves(id, &cloud(v, id), v.layer(id).unwrap().qsm.as_deref().expect("models were built"), &Default::default()));

        // A second epoch of the same plot, and the change between the two.
        let later = apply(v, |_| crate::ops::synthetic_plot());
        apply(v, |v| crate::ops::ground_and_heights(later, &cloud(v, later), &crate::ops::GroundMethod::Pmf(Default::default()), 0.5));
        apply(v, |v| crate::ops::detect_stems(later, &cloud(v, later), &Default::default()));
        apply(v, |v| crate::ops::segment_trees(later, &cloud(v, later), &trees(v, later), &Default::default(), 100.0));
        apply(v, |v| {
            let (a, b) = (v.layer(id).unwrap(), v.layer(later).unwrap());
            crate::epochs::compare(id, &epoch(a), &epoch(b), &Default::default())
        });

        // Pulses, with what is read from them: a gap profile, an image, a voxel grid.
        let scan = crate::pulses::ScanSettings { resolution_deg: 0.5, ..Default::default() };
        let pulses = apply(v, |v| crate::pulses::simulate_scan("scan", &cloud(v, id), [15.0, 15.0, 1.6], &scan));
        let shots = v.layer(pulses).unwrap().shots.clone().expect("the layer holds pulses");
        apply(v, |v| crate::ops::ground_and_heights(pulses, &cloud(v, pulses), &crate::ops::GroundMethod::Csf(Default::default()), 0.5));
        apply(v, |v| crate::pulses::gap_profile(pulses, &cloud(v, pulses), &shots, &Default::default()));
        apply(v, |v| crate::pulses::hemispherical(pulses, &cloud(v, pulses), &shots, &crate::pulses::HemiSettings { size: 64, ..Default::default() }));
        let grid = crate::pulses::VoxelSettings { params: sylva_rs::voxel::VoxelParams { voxel_size: 2.0, ..Default::default() }, ..Default::default() };
        apply(v, |v| crate::pulses::voxels(pulses, "scan", &shots, v.layer(pulses).unwrap().dtm.as_ref(), &grid));

        // A coregistered survey.
        let (survey, merged) = crate::survey::run(&crate::survey::synthetic(3, 3), &Default::default(), &|_| {}).expect("the survey registers");
        apply(v, |_| Ok(Outcome::Survey { survey: Box::new(survey), merged, note: String::new() }));

        // How things are drawn.
        let l = v.layer_mut(id).unwrap();
        l.style = Style { source: Source::Attr("tree_id".into()), ramp: Ramp::Magma, min: -1.5, max: 0.1 + 0.2, auto_range: false, labels: true, solid: [1, 2, 3], show: Some((1.0 / 3.0, 12.5)) };
        l.hidden = [Product::Stems, Product::Models].into();
        l.show_points = false;
        l.selected_tree = l.trees.first().map(|t| t.tree_id);
        l.reviewed = [1, 3].into();
        v.layer_mut(later).unwrap().visible = false;
        v.camera = Camera { target: [1.5, -2.25, 0.1], yaw: 0.3, pitch: 1.1, distance: 77.7, fov: 0.6, ortho: true };

        // Polygons, one with a hole, and a section.
        let plots = v.add_shapes("plots".into());
        let l = v.shape_layer_mut(plots).unwrap();
        l.polygons = vec![
            crate::shapes::Outline { exterior: vec![[1.0, 1.0, 0.1 + 0.2], [9.0, 1.5, 0.0], [8.0, 7.0, 1.0 / 3.0]], holes: Vec::new() },
            crate::shapes::Outline { exterior: vec![[10.0, 10.0, 0.0], [20.0, 10.0, 0.0], [20.0, 20.0, 0.0], [10.0, 20.0, 0.0]], holes: vec![vec![[12.0, 12.0, 0.0], [14.0, 12.0, 0.0], [13.0, 14.0, 0.0]]] },
        ];
        l.visible = false;
        l.path = Some(PathBuf::from("/data/plots.geojson"));
        v.add_shapes("empty".into());
        v.section = Some(crate::shapes::Section { a: [2.0, 0.1 + 0.2], b: [25.0, 1.0 / 3.0], thickness: 0.7 });
        viewer
    }

    /// What a layer holds, in the terms the library prints it: equal text is equal values.
    fn printed(l: &LayerState) -> Vec<(&'static str, String)> {
        vec![
            ("the layer", format!("{:?}", (&l.name, &l.path, l.visible, &l.style, l.show_points, &l.hidden, l.selected_tree, &l.reviewed, l.labels_edited))),
            ("the cloud", format!("{:?}", l.cloud)),
            ("the pulses", format!("{:?}", l.shots)),
            ("the trees", format!("{:?}", (&l.trees, &l.crowns))),
            ("the terrain", format!("{:?}", l.dtm)),
            ("the models", format!("{:?}", l.qsm)),
            ("the leaves", format!("{:?}", l.leaves)),
            ("the charts", format!("{:?}", l.charts)),
            ("the images", format!("{:?}", l.pictures.iter().map(|p| (&p.title, p.size, &p.rgba, &p.summary)).collect::<Vec<_>>())),
            ("the survey", format!("{:?}", l.survey)),
            ("the change", format!("{:?}", l.epochs)),
            ("the voxels", format!("{:?}", l.voxels)),
        ]
    }

    #[test]
    fn a_session_comes_back_as_it_was_saved() {
        let viewer = worked_session();
        let project = session(&viewer);
        // The session holds one of everything a layer can hold.
        let has = |f: &dyn Fn(&LayerState) -> bool| project.layers.iter().any(f);
        assert!(has(&|l| !l.trees.is_empty() && !l.crowns.is_empty()) && has(&|l| l.dtm.is_some()) && has(&|l| l.qsm.is_some()) && has(&|l| l.leaves.is_some()));
        assert!(has(&|l| l.charts.len() >= 3) && has(&|l| !l.pictures.is_empty()) && has(&|l| l.survey.is_some()) && has(&|l| l.epochs.is_some()));
        assert!(has(&|l| l.shots.is_some() && l.scanners.len() == 1) && has(&|l| l.voxels.is_some()));
        assert!(has(&|l| l.cloud.attr("wood").is_some() && l.cloud.attr("tree_id").is_some() && l.cloud.attr("height").is_some()));

        let dir = scratch("session");
        let path = dir.join("plot.sylva");
        write(&project, &path, 7).unwrap();
        let back = read_project(&path).unwrap();
        assert_eq!(back.layers.len(), project.layers.len());
        for (a, b) in project.layers.iter().zip(&back.layers) {
            for ((what, before), (_, after)) in printed(a).into_iter().zip(printed(b)) {
                assert!(before == after, "{what} of {} changed in the file", a.name);
            }
        }
        assert_eq!((back.selected, &back.camera, back.origin, &back.settings, &back.history, &back.messages), (project.selected, &project.camera, project.origin, &project.settings, &project.history, &project.messages));
        assert_eq!((&back.shapes, back.section), (&project.shapes, project.section));
        assert!(back.shapes.len() == 2 && back.shapes[0].polygons[1].holes.len() == 1 && back.section.is_some());

        // Written again, what was read gives the same file, byte for byte.
        let again = dir.join("again.sylva");
        write(&back, &again, 7).unwrap();
        assert!(std::fs::read(&path).unwrap() == std::fs::read(&again).unwrap(), "a project read and written again is another file");

        // And a viewer takes it up as it was.
        let mut restored = Viewer::new(None);
        restored.apply(load(&path).unwrap());
        assert_eq!(restored.layers.len(), viewer.layers.len());
        assert_eq!((&restored.camera, restored.origin), (&viewer.camera, viewer.origin));
        for (a, b) in viewer.layers.iter().zip(&restored.layers) {
            let (a, b) = (LayerState::of(a), LayerState::of(b));
            for ((what, before), (_, after)) in printed(&a).into_iter().zip(printed(&b)) {
                assert!(before == after, "{what} of {} changed in the viewer", a.name);
            }
        }
        assert!(restored.layers.iter().all(|l| !l.unsaved));
        // The polygons and the section too; a layer of polygons is known by its place, not its number.
        let unnumbered = |shapes: &[crate::shapes::ShapeLayer]| shapes.iter().map(|s| crate::shapes::ShapeLayer { id: 0, ..s.clone() }).collect::<Vec<_>>();
        assert_eq!((unnumbered(&restored.shapes), restored.section), (unnumbered(&viewer.shapes), viewer.section));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn numbers_come_back_bit_for_bit() {
        // Values that text would round, and those JSON has no word for.
        let odd = [0.1 + 0.2, 1.0 / 3.0, f64::MIN_POSITIVE, 5e-324, -0.0, 1.797_693_134_862_315_7e308, 6_234_000.123_456_789, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        let mut cloud = PointCloud::new(odd.iter().map(|&v| [v, -v, v * 0.5]).collect());
        cloud.set_attr("f", Attr::F32(odd.iter().map(|&v| v as f32).collect())).unwrap();
        cloud.set_attr("i", Attr::I64((0..odd.len() as i64).map(|k| i64::MIN + k).collect())).unwrap();
        cloud.set_attr("u", Attr::U16((0..odd.len() as u16).map(|k| u16::MAX - k).collect())).unwrap();
        let mut viewer = Viewer::new(None);
        let id = viewer.add_layer("odd".into(), Some(PathBuf::from("/data/odd plot.laz")), cloud);
        let l = viewer.layer_mut(id).unwrap();
        l.trees = odd.iter().enumerate().map(|(k, &v)| Tree { tree_id: k as i64 - 3, x: v, y: -v, dbh: v, height: v, n_points: usize::MAX - k, inlier_fraction: v, n_slices: k, rmse: v, lean_deg: v, quality: v }).collect();
        l.crowns = [(i64::MIN, [odd[0], odd[1], odd[2], odd[3]]), (7, [f64::NAN; 4])].into();
        l.style.min = odd[0];
        l.style.max = odd[1];
        let project = session(&viewer);
        let dir = scratch("numbers");
        let path = dir.join("odd.sylva");
        write_project(&project, &path).unwrap();
        assert!(!part(&path).exists());
        let back = read_project(&path).unwrap();
        let bits = |l: &LayerState| {
            let floats: Vec<u64> = l.trees.iter().flat_map(|t| [t.x, t.y, t.dbh, t.height, t.inlier_fraction, t.rmse, t.lean_deg, t.quality]).chain(l.crowns.values().flatten().copied()).chain([l.style.min, l.style.max]).map(f64::to_bits).collect();
            let whole: Vec<(i64, usize, usize)> = l.trees.iter().map(|t| (t.tree_id, t.n_points, t.n_slices)).collect();
            // Every NaN that is not in an array comes back as the one NaN.
            let floats: Vec<u64> = floats.into_iter().map(|b| if f64::from_bits(b).is_nan() { f64::NAN.to_bits() } else { b }).collect();
            (floats, whole, l.crowns.keys().copied().collect::<Vec<_>>())
        };
        assert_eq!(bits(&back.layers[0]), bits(&project.layers[0]));
        // In the arrays, every bit: the sign of zero and the kind of NaN among them.
        let raw = |c: &PointCloud| (c.xyz.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(), format!("{:?}", c.attrs.iter().map(|(n, a)| (n, a.dtype(), (0..a.len()).map(|k| a.get_f64(k).to_bits()).collect::<Vec<_>>())).collect::<Vec<_>>()));
        assert_eq!(raw(&back.layers[0].cloud), raw(&project.layers[0].cloud));
        assert_eq!(back.layers[0].path, Some(PathBuf::from("/data/odd plot.laz")));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn what_is_not_a_whole_project_is_refused() {
        let mut viewer = Viewer::new(None);
        viewer.add_layer("a".into(), None, PointCloud::new(vec![[1.0, 2.0, 3.0]; 100]));
        let project = session(&viewer);
        let dir = scratch("refused");
        let path = dir.join("a.sylva");
        write_project(&project, &path).unwrap();
        let whole = std::fs::read(&path).unwrap();
        let refused = |bytes: &[u8]| {
            let p = dir.join("damaged.sylva");
            std::fs::write(&p, bytes).unwrap();
            read_project(&p).err().expect("a damaged project is refused")
        };
        assert!(refused(b"").contains("not a Sylva project"));
        assert!(refused(b"x,y,z\n1,2,3\n4,5,6\n7,8,9\n1,2,3\n4,5,6\n7,8,9\n").contains("not a Sylva project"));
        // Cut short at every kind of place: in the arrays, in the document, in the footer.
        for keep in [whole.len() - 1, whole.len() - 30, whole.len() / 2, 40] {
            assert!(refused(&whole[..keep]).contains("incomplete"), "cut to {keep} of {} bytes", whole.len());
        }
        // An array that claims more than the file holds, and one of another kind.
        let text = |edit: &dyn Fn(String) -> String| {
            let at = u64::from_le_bytes(whole[whole.len() - 24..whole.len() - 16].try_into().unwrap()) as usize;
            let document = edit(String::from_utf8(whole[at..whole.len() - 24].to_vec()).unwrap());
            let mut bytes = whole[..at].to_vec();
            bytes.extend_from_slice(document.as_bytes());
            bytes.extend_from_slice(&(at as u64).to_le_bytes());
            bytes.extend_from_slice(&(document.len() as u64).to_le_bytes());
            bytes.extend_from_slice(END);
            bytes
        };
        assert!(String::from_utf8(whole[..8].to_vec()).unwrap() == "SYLVAPRJ");
        assert!(refused(&text(&|d| d.replace("\"n\":100", "\"n\":100000000000"))).contains("does not lie within the file"));
        assert!(refused(&text(&|d| d.replace("\"array\":\"f64x3\"", "\"array\":\"f64\""))).contains("an array of f64x3 is expected"));
        assert!(refused(&text(&|d| d.replace("\"sylva_project\":1", "\"sylva_project\":99"))).contains("later version"));
        assert!(refused(&text(&|d| d.replace("\"camera\"", "\"lens\""))).contains("'camera' is missing"));
        // The file itself still opens, and a failed save leaves it be.
        assert_eq!(read_project(&path).unwrap().layers[0].cloud.len(), 100);
        assert!(write_project(&project, &dir.join("no/such/folder/a.sylva")).is_err());
        assert!(is_project(Path::new("plot.SYLVA")) && !is_project(Path::new("plot.laz")) && !is_project(Path::new("sylva")));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_layer_changed_during_the_save_still_holds_unsaved_work() {
        let mut viewer = Viewer::new(None);
        let kept = viewer.add_layer("kept".into(), None, PointCloud::new(vec![[0.0; 3]; 4]));
        let changed = viewer.add_layer("changed".into(), None, PointCloud::new(vec![[1.0; 3]; 4]));
        for l in &mut viewer.layers {
            l.unsaved = true;
        }
        let project = session(&viewer);
        let dir = scratch("during");
        let outcome = save(&project, &[kept, changed], &dir.join("p.sylva")).unwrap();
        // While the file was being written, a step gave one layer an attribute.
        viewer.apply(Outcome::Update { layer: changed, attrs: vec![("height".into(), Attr::F64(vec![0.5; 4]))], colour_by: None, trees: None, dtm: None, note: String::new() });
        let (_, note) = viewer.apply(outcome);
        assert!(note.starts_with("Saved the project to") && note.contains("2 layers and 8 points"), "{note}");
        assert!(!viewer.layer(kept).unwrap().unsaved);
        assert!(viewer.layer(changed).unwrap().unsaved);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[derive(Debug, PartialEq)]
    struct Grown {
        old: f64,
        list: Vec<f64>,
        added: Option<String>,
        count: usize,
    }
    pack_fields!(Grown { old, list } new { added = None, count = 3 });

    #[test]
    fn a_file_written_before_a_field_was_added_still_opens() {
        let dir = scratch("grown");
        let path = dir.join("grown.bin");
        let mut w = Writer { out: BufWriter::new(File::create(&path).unwrap()), at: 0, failed: None };
        w.bytes(MAGIC);
        let now = Grown { old: 1.5, list: vec![1.0, 2.0], added: Some("x".into()), count: 9 };
        let mut stored = now.pack(&mut w);
        let end = w.at;
        assert!(w.failed.is_none());
        drop(w);
        let mut r = Reader { file: File::open(&path).unwrap(), end };
        assert_eq!(Grown::unpack(&stored, &mut r).unwrap(), now);
        // As a file written before `added` and `count` were there holds it.
        let map = stored.as_object_mut().unwrap();
        map.remove("added");
        map.remove("count");
        assert_eq!(Grown::unpack(&stored, &mut r).unwrap(), Grown { old: 1.5, list: vec![1.0, 2.0], added: None, count: 3 });
        // A field that was always there is not made up.
        stored.as_object_mut().unwrap().remove("old");
        assert_eq!(Grown::unpack(&stored, &mut r).unwrap_err(), "'old' is missing");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
