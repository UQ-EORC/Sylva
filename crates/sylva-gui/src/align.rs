// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! The coregistration workspace without its interface: the scans of a
//! survey, where each stands, the targets found in them, the tie points
//! between them, and the steps that move them.
//!
//! The long steps run off the interface thread and say what they have done
//! through a [`Feed`] as they go, so that the scans are seen to move while a
//! registration runs. Every change of the poses can be undone.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nalgebra::{Matrix4, Rotation3, Vector3};
use rayon::prelude::*;
use sylva_rs::coreg::geometry::CoregTree;
use sylva_rs::coreg::icp::{icp_watched, transform_points, Mat4, IcpTarget};
use sylva_rs::coreg::pipeline::{prepare_scan, read_scan_cloud, stride_subsample, unusable_scan, CoregConfig, PairResult, ScanFeatures, ScanInput};
use sylva_rs::coreg::reflectors::{detect_reflectors, Reflector};
use sylva_rs::coreg::refine::{refine_joint_watched, RefineParams};
use sylva_rs::coreg::spheres::{detect_spheres, fit_sphere, SphereParams};
use sylva_rs::coreg::survey::{coregister_watched, resolve_workers, Progress, SurveyOptions, SurveyResult};
use sylva_rs::coreg::ties::{adjust_tie_points, link_targets, place_from_targets, Observation, TargetParams, TiePoint};
use sylva_rs::coreg::transforms::{invert, transform_difference};
use sylva_rs::util::relay::ordered_map;
use sylva_rs::{Point, PointCloud};

use crate::kept::Kept;
use crate::ops::{OpResult, Outcome};
use crate::survey::{Link, Source};

/// The attributes that say how strongly a point returned, the best first.
const STRENGTHS: [&str; 3] = ["reflectance", "amplitude", "intensity"];

/// What a target is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Listed by the project.
    Listed,
    /// A bright patch.
    Reflector,
    Sphere,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Listed => "listed",
            Kind::Reflector => "reflector",
            Kind::Sphere => "sphere",
        }
    }
}

/// A target seen from one scan.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub kind: Kind,
    /// Its centre in the levelled frame of the scan.
    pub at: Point,
    pub n_points: usize,
    /// What the detection says of it.
    pub about: String,
    /// Takes part in the registration.
    pub used: bool,
}

/// How targets are looked for.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetSettings {
    pub reflectors: bool,
    /// Least reflectance of a target (dB).
    pub min_reflectance: f64,
    /// Where a scan carries no reflectance: the share (%) of its brightest returns looked through.
    pub brightest: f64,
    pub cluster_radius: f64,
    pub min_points: usize,
    pub max_extent: f64,
    pub spheres: bool,
    pub sphere: SphereParams,
    /// Look for targets while the scans are read, which spares reading them again.
    pub on_load: bool,
}

impl Default for TargetSettings {
    fn default() -> Self {
        TargetSettings { reflectors: true, min_reflectance: 5.0, brightest: 0.05, cluster_radius: 0.15, min_points: 8, max_extent: 0.5, spheres: true, sphere: SphereParams::default(), on_load: false }
    }
}

/// Where the points of a scan come from.
#[derive(Debug, Clone)]
pub enum Data {
    File(PathBuf),
    Cloud(Arc<PointCloud>),
}

/// The points of a scan that are drawn, in random order, in its levelled frame.
#[derive(Debug, Clone, Default)]
pub struct Shown {
    pub positions: Vec<[f32; 3]>,
    /// Strength of the return of each, empty where the scan carries none.
    pub strength: Vec<f32>,
}

/// A scan as it is kept on disk once prepared ([`Kept`]).
#[derive(Debug, Clone)]
pub struct Prepared {
    /// Points to draw, as many as a survey of few scans shows ([`MOST_SHOWN`]).
    pub shown: Shown,
    /// Without its ICP points,
    pub features: ScanFeatures,
    /// which are held as the f32 they are made in.
    pub icp: Vec<[f32; 3]>,
}

/// Most points drawn of one scan.
const MOST_SHOWN: usize = 4_000_000;

/// Goes up when a scan is prepared, or its targets are found, in another way
/// than before: what an older version kept is then made again.
const PREPARED_AS: u32 = 1;

/// One scan on the bench.
#[derive(Debug, Clone)]
pub struct Scan {
    pub name: String,
    pub data: Data,
    /// `level_from_scan`; None for a scan taken as level.
    pub levelling: Option<Mat4>,
    /// The targets the project lists, in the frame of the scan.
    pub listed: Vec<Reflector>,
    /// The scan is of one scanner, which stood at its origin; false for a layer.
    pub from_scanner: bool,
    /// What the scan turns about, in its levelled frame: the scanner, or the middle of a layer.
    pub pivot: Point,
    pub points: Shown,
    /// Corners of the drawn points in the levelled frame.
    pub bounds: Option<([f32; 3], [f32; 3])>,
    pub features: Option<Arc<ScanFeatures>>,
    /// Why the scan could not be read or prepared; empty when it was.
    pub error: String,
    /// `world_from_levelled_scan`.
    pub pose: Mat4,
    /// Its pose is taken as right: it is merged, and others are aligned to it.
    pub placed: bool,
    /// Its pose is held still.
    pub locked: bool,
    pub visible: bool,
    pub targets: Vec<Target>,
}

/// One place picked, or found, in two or more scans.
#[derive(Debug, Clone, PartialEq)]
pub struct Tie {
    pub name: String,
    pub used: bool,
    /// Picked by hand; those that are not are replaced when targets are matched again.
    pub by_hand: bool,
    /// The scan and the place in its levelled frame.
    pub seen: Vec<(usize, Point)>,
}

/// What an undo brings back.
#[derive(Debug, Clone, PartialEq)]
struct State {
    poses: Vec<(Mat4, bool)>,
    ties: Vec<Tie>,
}

/// What a running step has done so far.
pub enum Live {
    /// The points of a scan to draw.
    Points { scan: usize, points: Shown },
    Prepared { scan: usize, features: Box<ScanFeatures> },
    Failed { scan: usize, why: String },
    Targets { scan: usize, targets: Vec<Target> },
    Pair(Link),
    /// New poses: of the scans given one.
    Poses(Vec<Option<Mat4>>),
}

/// Where a running step says what it has done.
pub type Feed = Arc<Mutex<Vec<Live>>>;

fn tell(feed: &Feed, live: Live) {
    feed.lock().unwrap_or_else(|e| e.into_inner()).push(live);
}

/// What a finished step hands back.
pub struct Done {
    /// The bench it ran for: that of another is dropped.
    pub session: u64,
    pub what: What,
    pub note: String,
}

pub enum What {
    /// Everything was said on the way.
    Said,
    Registered { pairs: Vec<PairResult>, links: Vec<Link>, poses: Vec<Option<Mat4>> },
    /// Scans placed, with the tie points that placed them in the place of those found before.
    Placed { poses: Vec<Option<Mat4>>, ties: Vec<Tie> },
    /// Scans moved, the tie points left as they are.
    Moved(Vec<Option<Mat4>>),
}

/// How well the scan in hand lies on the others, as it is moved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    /// Share of its points with a neighbour within [`Gauge::REACH`].
    pub overlap: f64,
    /// Median distance of those to it (m).
    pub median: f64,
}

/// Measures [`Fit`] many times a second: the points of the others in a tree.
pub struct Gauge {
    scan: usize,
    /// The poses of the others it was made for.
    made_for: Vec<Option<Mat4>>,
    tree: CoregTree,
    sample: Vec<Point>,
}

impl Gauge {
    /// How far apart two points may be to be of one surface (m).
    pub const REACH: f64 = 0.15;

    fn measure(&self, pose: &Mat4) -> Option<Fit> {
        let (d, _) = self.tree.query(&transform_points(pose, &self.sample), Self::REACH);
        let mut near: Vec<f64> = d.into_iter().filter(|d| d.is_finite()).collect();
        if near.is_empty() {
            return Some(Fit { overlap: 0.0, median: f64::NAN });
        }
        near.sort_unstable_by(f64::total_cmp);
        Some(Fit { overlap: near.len() as f64 / self.sample.len() as f64, median: near[near.len() / 2] })
    }
}

/// The scans of a survey, being brought together.
pub struct Bench {
    pub session: u64,
    pub label: String,
    /// The layers the scans are, when they are layers of the window, and what
    /// was taken from their coordinates to work near zero.
    pub layers: Option<Point>,
    pub scans: Vec<Scan>,
    /// The scan whose frame is the frame of the result.
    pub reference: usize,
    /// The scan in hand.
    pub active: usize,
    pub ties: Vec<Tie>,
    /// The first pick of a tie point, waiting for the second.
    pub pending: Option<(usize, Point)>,
    pub links: Vec<Link>,
    /// The pairs behind the links, for the report; empty until scans were registered.
    pub pairs: Vec<PairResult>,
    /// Rough positions of the scanners, from the project.
    rough: Option<Vec<Vec<f64>>>,
    pub feed: Feed,
    past: Vec<State>,
    future: Vec<State>,
    /// The state to go back to if the running step is cancelled.
    before_step: Option<(State, Vec<Link>)>,
    gauge: Option<Gauge>,
    /// Where prepared scans are kept for the next time.
    pub kept: Option<Kept>,
    /// Work that is in no layer and no file.
    pub unsaved: bool,
    /// Goes up with every change of what is drawn.
    pub version: u64,
}

fn finite(m: &Mat4) -> bool {
    m.iter().all(|v| v.is_finite())
}

/// A turn by `angle` about the unit vector `axis` through `centre`.
pub fn turn_about(centre: Point, axis: Point, angle: f64) -> Mat4 {
    let r = sylva_rs::coreg::icp::so3_exp(&(Vector3::from(axis) * angle));
    let c = Vector3::from(centre);
    let mut m = Matrix4::identity();
    m.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
    m.fixed_view_mut::<3, 1>(0, 3).copy_from(&(c - r * c));
    m
}

pub fn shift(by: Point) -> Mat4 {
    Matrix4::new_translation(&Vector3::from(by))
}

fn bounds_of(positions: &[[f32; 3]]) -> Option<([f32; 3], [f32; 3])> {
    if positions.is_empty() {
        return None;
    }
    // Without the outermost thousandth on each side: a few returns from far away would make the scan look small.
    let sample: Vec<&[f32; 3]> = positions.iter().take(50_000).collect();
    let (mut lo, mut hi) = ([0.0f32; 3], [0.0f32; 3]);
    for k in 0..3 {
        let mut v: Vec<f32> = sample.iter().map(|p| p[k]).collect();
        v.sort_unstable_by(f32::total_cmp);
        let cut = v.len() / 1000;
        (lo[k], hi[k]) = (v[cut], v[v.len() - 1 - cut]);
    }
    Some((lo, hi))
}

impl Bench {
    /// Lay out the scans of a survey: those of a project where it says they
    /// stand, the rest about the reference until they are placed.
    pub fn new(source: &Source, session: u64) -> Bench {
        let mut scans: Vec<Scan> = Vec::with_capacity(source.len());
        for (k, spec) in source.specs.iter().enumerate() {
            let cloud = source.clouds.get(k).cloned().flatten();
            let (data, error) = match (&spec.input, cloud) {
                (_, Some(cloud)) => (Data::Cloud(cloud), String::new()),
                (ScanInput::Path(p), None) => (Data::File(p.clone()), String::new()),
                (ScanInput::Points(p), None) => (Data::Cloud(Arc::new(PointCloud::new(p.clone()))), String::new()),
                (ScanInput::Failed { reason, .. }, None) => (Data::Cloud(Arc::new(PointCloud::new(Vec::new()))), reason.clone()),
            };
            scans.push(Scan {
                name: source.names[k].clone(),
                data,
                levelling: spec.levelling,
                listed: spec.reflectors.clone(),
                from_scanner: source.layers.is_none(),
                pivot: [0.0; 3],
                points: Shown::default(),
                bounds: None,
                features: None,
                error,
                pose: Matrix4::identity(),
                placed: false,
                locked: false,
                visible: true,
                targets: Vec::new(),
            });
        }
        let known: Vec<Option<Mat4>> = (0..scans.len()).map(|k| source.prior(k).filter(finite)).collect();
        // Without a pose for the first scan the frame would be neither the project's nor a scan's.
        let reference = known.iter().position(Option::is_some).unwrap_or(0);
        let rough = source.options.approximate_positions.clone();
        let at = |k: usize| rough.as_ref().and_then(|r| r.get(k)).filter(|p| p.len() >= 2 && p.iter().all(|v| v.is_finite()));
        for (k, scan) in scans.iter_mut().enumerate() {
            if source.layers.is_some() {
                // Layers stand where their coordinates put them.
                scan.placed = true;
            } else if let Some(pose) = known[k] {
                (scan.pose, scan.placed) = (pose, true);
            } else if let (true, Some(p), Some(o)) = (known.iter().all(Option::is_none), at(k), at(reference)) {
                scan.pose = shift([p[0] - o[0], p[1] - o[1], p.get(2).copied().unwrap_or(0.0) - o.get(2).copied().unwrap_or(0.0)]);
            }
        }
        if let Some(first) = scans.get_mut(reference) {
            first.placed = true;
        }
        let active = usize::from(reference == 0).min(scans.len().saturating_sub(1));
        Bench {
            session,
            label: source.label.clone(),
            layers: source.layers,
            scans,
            reference,
            active,
            ties: Vec::new(),
            pending: None,
            links: Vec::new(),
            pairs: Vec::new(),
            rough,
            feed: Feed::default(),
            past: Vec::new(),
            future: Vec::new(),
            before_step: None,
            gauge: None,
            kept: None,
            unsaved: false,
            version: 1,
        }
    }

    pub fn n_placed(&self) -> usize {
        self.scans.iter().filter(|s| s.placed).count()
    }

    pub fn touch(&mut self) {
        self.version += 1;
    }

    // --------------------------------------------------------------- undo

    fn state(&self) -> State {
        State { poses: self.scans.iter().map(|s| (s.pose, s.placed)).collect(), ties: self.ties.clone() }
    }

    fn put(&mut self, state: State) {
        for (s, (pose, placed)) in self.scans.iter_mut().zip(state.poses) {
            (s.pose, s.placed) = (pose, placed);
        }
        self.ties = state.ties;
        self.touch();
    }

    /// Keep the state as it is, to come back to: before every change.
    pub fn remember(&mut self) {
        const DEEP: usize = 200;
        let state = self.state();
        if self.past.last() != Some(&state) {
            self.past.push(state);
        }
        if self.past.len() > DEEP {
            self.past.remove(0);
        }
        self.future.clear();
        self.unsaved = true;
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    pub fn undo(&mut self) {
        let now = self.state();
        while let Some(state) = self.past.pop() {
            // A change that came to nothing is stepped over.
            if state != now {
                self.future.push(now);
                self.put(state);
                return;
            }
        }
    }

    pub fn redo(&mut self) {
        if let Some(state) = self.future.pop() {
            self.past.push(self.state());
            self.put(state);
        }
    }

    // --------------------------------------------------------- long steps

    /// Before a step that moves scans: what to go back to, and a feed of its own.
    pub fn begin_step(&mut self) -> Feed {
        self.before_step = Some((self.state(), self.links.clone()));
        self.feed = Feed::default();
        self.feed.clone()
    }

    /// The running step was cancelled or failed: whatever it moved goes back.
    /// A computation that has yet to let go speaks to a feed nobody reads.
    pub fn abandon_step(&mut self) {
        self.take_live();
        self.feed = Feed::default();
        if let Some((state, links)) = self.before_step.take() {
            self.links = links;
            self.put(state);
        }
    }

    /// Take up what the running step has said; whether there was anything.
    pub fn take_live(&mut self) -> bool {
        let said = std::mem::take(&mut *self.feed.lock().unwrap_or_else(|e| e.into_inner()));
        let any = !said.is_empty();
        for live in said {
            match live {
                Live::Points { scan, points } => {
                    if let Some(s) = self.scans.get_mut(scan) {
                        s.bounds = bounds_of(&points.positions);
                        if let (false, Some((lo, hi))) = (s.from_scanner, s.bounds) {
                            s.pivot = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]) as f64);
                        }
                        s.points = points;
                    }
                }
                Live::Prepared { scan, features } => {
                    if let Some(s) = self.scans.get_mut(scan) {
                        s.error = features.error.clone();
                        s.features = Some(Arc::new(*features));
                    }
                }
                Live::Failed { scan, why } => {
                    if let Some(s) = self.scans.get_mut(scan) {
                        s.error = why;
                    }
                }
                Live::Targets { scan, targets } => {
                    if let Some(s) = self.scans.get_mut(scan) {
                        s.targets = targets;
                    }
                }
                Live::Pair(link) => self.links.push(link),
                Live::Poses(poses) => self.take_poses(&poses, false),
            }
        }
        if any {
            self.touch();
        }
        any
    }

    fn take_poses(&mut self, poses: &[Option<Mat4>], placed: bool) {
        for (s, pose) in self.scans.iter_mut().zip(poses) {
            if let Some(pose) = pose.filter(finite) {
                s.pose = pose;
                s.placed |= placed;
            }
        }
        self.touch();
    }

    /// Take up a finished step.
    pub fn finish_step(&mut self, what: What) {
        self.take_live();
        // The step is one change, from before it began.
        if let Some((state, _)) = self.before_step.take() {
            if !matches!(what, What::Said) || state != self.state() {
                self.past.push(state);
                self.future.clear();
                self.unsaved = true;
            }
        }
        match what {
            What::Said => {}
            What::Registered { pairs, links, poses } => {
                (self.pairs, self.links) = (pairs, links);
                self.take_poses(&poses, true);
            }
            What::Placed { poses, ties } => {
                self.take_poses(&poses, true);
                self.ties.retain(|t| t.by_hand);
                self.ties.extend(ties);
            }
            What::Moved(poses) => self.take_poses(&poses, true),
        }
        self.touch();
    }

    /// The scans that stay still: the reference and those locked.
    pub fn anchors(&self) -> Vec<(usize, Mat4)> {
        self.scans.iter().enumerate().filter(|(k, s)| *k == self.reference || s.locked).map(|(k, s)| (k, s.pose)).collect()
    }

    fn poses(&self) -> Vec<Option<Mat4>> {
        self.scans.iter().map(|s| s.placed.then_some(s.pose)).collect()
    }

    /// The step that reads every scan and finds its terrain and stems.
    pub fn load(&mut self, cfg: &CoregConfig, targets: &TargetSettings, budget: usize) -> impl FnOnce() -> OpResult + Send + 'static {
        let (feed, session) = (self.begin_step(), self.session);
        let (cfg, targets) = (cfg.clone(), targets.clone());
        let work: Vec<Scan> = self.scans.clone();
        // What is drawn is shared out among the scans.
        let share = (budget / work.len().max(1)).clamp(100_000, MOST_SHOWN);
        let kept = self.kept.clone();
        move || {
            let workers = resolve_workers(cfg.workers, cfg.memory_per_worker_gb, work.len());
            let task = sylva_rs::util::progress::start("Reading and preparing scans", work.len() as u64);
            let (known, not_kept) = (AtomicUsize::new(0), Mutex::new(None));
            let failed = ordered_map(
                work.len(),
                workers,
                |k| {
                    let ok = load_scan(k, &work[k], &cfg, &targets, share, kept.as_ref(), &feed);
                    match &ok {
                        Ok(Loaded::Known) => _ = known.fetch_add(1, Ordering::Relaxed),
                        Ok(Loaded::Made(Err(why))) => *not_kept.lock().unwrap_or_else(|e| e.into_inner()) = Some(why.clone()),
                        Ok(Loaded::Made(Ok(()))) => {}
                        Err(why) => tell(&feed, Live::Failed { scan: k, why: why.clone() }),
                    }
                    task.inc(1);
                    ok.is_err()
                },
                |_, _| {},
            )
            .into_iter()
            .filter(|f| *f)
            .count();
            let mut note = format!("Read {} scans{}", work.len() - failed, if failed > 0 { format!("; {failed} could not be used, see the list of scans") } else { String::new() });
            match known.into_inner() {
                0 => {}
                n if n == work.len() => note.push_str(", as they were prepared before"),
                n => note.push_str(&format!(", {n} of them as they were prepared before")),
            }
            if let Some(why) = not_kept.into_inner().unwrap_or_else(|e| e.into_inner()) {
                note.push_str(&format!("; prepared scans could not be kept for the next time ({why})"));
            }
            Ok(done(session, What::Said, note))
        }
    }

    /// The step that looks for targets in every scan.
    pub fn detect(&mut self, cfg: &CoregConfig, settings: &TargetSettings) -> impl FnOnce() -> OpResult + Send + 'static {
        let (feed, session) = (self.begin_step(), self.session);
        let (cfg, settings, kept) = (cfg.clone(), settings.clone(), self.kept.clone());
        let work: Vec<Scan> = self.scans.iter().map(|s| Scan { points: Shown::default(), features: None, ..s.clone() }).collect();
        move || {
            let workers = resolve_workers(cfg.workers, cfg.memory_per_worker_gb, work.len());
            let task = sylva_rs::util::progress::start("Looking for targets", work.len() as u64);
            let found = ordered_map(
                work.len(),
                workers,
                |k| {
                    let r = look_for_targets(&work[k], &cfg, &settings, kept.as_ref());
                    if let Ok(targets) = &r {
                        tell(&feed, Live::Targets { scan: k, targets: targets.clone() });
                    }
                    task.inc(1);
                    r
                },
                |_, _| {},
            );
            let count = |kind: Kind| found.iter().flatten().flatten().filter(|t| t.kind == kind).count();
            let mut note = format!("Found {} reflectors and {} spheres in {} scans", count(Kind::Reflector), count(Kind::Sphere), work.len());
            let wrong: Vec<String> = found.iter().zip(&work).filter_map(|(r, s)| r.as_ref().err().map(|e| format!("{}: {e}", s.name))).collect();
            if wrong.len() == work.len() {
                return Err(wrong.into_iter().next().unwrap_or_default());
            }
            if !wrong.is_empty() {
                note.push_str(&format!("; {}", wrong.join("; ")));
            }
            Ok(done(session, What::Said, note))
        }
    }

    /// The step that registers every scan to the others from stems, terrain
    /// and targets. Scans that are locked stay; with `from_here` the others
    /// may not end far from where they are placed now.
    pub fn register(&mut self, cfg: &CoregConfig, from_here: bool, log: impl Fn(&str) + Send + Sync + 'static) -> Result<impl FnOnce() -> OpResult + Send + 'static, String> {
        let n = self.scans.len();
        let ready = self.scans.iter().filter(|s| s.features.as_ref().is_some_and(|f| f.usable())).count();
        if ready < 2 {
            return Err("at least two scans that were read and prepared are needed".into());
        }
        let features: Vec<ScanFeatures> = self
            .scans
            .iter()
            .map(|s| {
                let mut f = s.features.as_deref().cloned().unwrap_or_else(|| unusable_scan(&s.name, 0, None, std::time::Instant::now(), if s.error.is_empty() { "not read" } else { &s.error }));
                f.reflectors = s.targets.iter().filter(|t| t.used).map(|t| Reflector { x: t.at[0], y: t.at[1], z: t.at[2], reflectance: f64::NAN, diameter: f64::NAN, n_points: t.n_points as i64, name: String::new() }).collect();
                f
            })
            .collect();
        let mut cfg = cfg.clone();
        cfg.reference_scan = self.reference as i64;
        let now: Vec<Mat4> = self.scans.iter().map(|s| s.pose).collect();
        let locked: Vec<(usize, Mat4)> = if self.scans.iter().any(|s| s.locked) { self.anchors() } else { Vec::new() };
        // With nothing held the survey is solved in the frame of one of its scans and then moved to where that scan is.
        let into = if locked.is_empty() { invert(&self.scans[self.reference].pose) } else { Matrix4::identity() };
        let priors: Option<Vec<Option<Mat4>>> = from_here.then(|| self.scans.iter().map(|s| s.placed.then(|| into * s.pose)).collect());
        let options = SurveyOptions { pairs: None, approximate_positions: if from_here { None } else { self.rough.clone() }, fixed: locked.clone(), priors };
        let (reference, session) = (self.reference, self.session);
        let feed = self.begin_step();
        self.links.clear();
        self.touch();
        Ok(move || {
            let base = |poses: &[Mat4], anchor: usize| if locked.is_empty() { now[anchor] * invert(&poses[anchor]) } else { Matrix4::identity() };
            let anchors: Vec<(usize, Mat4)> = if locked.is_empty() { vec![(reference, now[reference])] } else { locked.clone() };
            let accepted: Mutex<Vec<(usize, usize, Mat4, f64)>> = Mutex::default();
            let watch = |p: Progress<'_>| {
                sylva_rs::util::progress::check();
                match p {
                    Progress::Pair(p) => {
                        let Some(link) = link_of(p, n) else { return };
                        let (i, j) = (link.i, link.j);
                        tell(&feed, Live::Pair(link));
                        if p.success {
                            let mut edges = accepted.lock().unwrap_or_else(|e| e.into_inner());
                            edges.push((i, j, p.transform, p.fitness()));
                            tell(&feed, Live::Poses(spread(n, &edges, &anchors)));
                        }
                    }
                    Progress::Poses { poses, registered } => {
                        let anchor = if registered[reference] { reference } else { registered.iter().position(|r| *r).unwrap_or(reference) };
                        let base = base(poses, anchor);
                        tell(&feed, Live::Poses(poses.iter().zip(registered).map(|(p, r)| r.then(|| base * p)).collect()));
                    }
                }
            };
            let say = |line: &str| {
                sylva_rs::util::progress::check();
                log(line);
            };
            let result = coregister_watched(&features, &cfg, &options, &say, &watch, 0.0).map_err(|e| e.to_string())?;
            // One scan is always "registered": it is the frame. A survey is two.
            let registered = result.registered.iter().filter(|r| **r).count();
            if registered < 2 {
                return Err("no two scans could be registered to each other. Place them by hand or from targets, or look at the messages for why the pairs were refused".into());
            }
            let base = base(&result.poses, result.reference);
            let poses = result.poses.iter().zip(&result.registered).map(|(p, r)| r.then(|| base * p)).collect();
            let missing: Vec<&str> = features.iter().zip(&result.registered).filter(|(_, r)| !**r).map(|(f, _)| f.name.as_str()).collect();
            let note = format!("Registered {registered} of {n} scans{}", if missing.is_empty() { String::new() } else { format!("; not {}", missing.join(", ")) });
            let links = result.pairs.iter().filter_map(|p| link_of(p, n)).collect();
            Ok(done(session, What::Registered { pairs: result.pairs, links, poses }, note))
        })
    }

    /// The step that places the scans from their targets alone.
    pub fn place(&mut self, p: &TargetParams) -> Result<impl FnOnce() -> OpResult + Send + 'static, String> {
        let used: Vec<Vec<Point>> = self.scans.iter().map(|s| s.targets.iter().filter(|t| t.used).map(|t| t.at).collect()).collect();
        if used.iter().filter(|t| t.len() >= p.min_matches.max(3)).count() < 2 {
            return Err(format!("at least two scans with {} targets each are needed", p.min_matches.max(3)));
        }
        let (held, p, session) = (self.anchors(), p.clone(), self.session);
        self.begin_step();
        Ok(move || {
            let r = place_from_targets(&used, &held, &p).map_err(|e| e.to_string())?;
            let placed = r.poses.iter().flatten().count();
            if placed <= held.len() {
                let line = if p.level { "" } else { ". Targets that stand along one line leave the roll about it open: if the scans are level, say so under Tie points" };
                return Err(format!("no scan shares {} targets with those that are held{line}", p.min_matches.max(3)));
            }
            let note = format!("Placed {placed} of {} scans on {} shared targets, RMS {:.1} mm", used.len(), r.ties.len(), 1000.0 * r.rmse);
            Ok(done(session, What::Placed { poses: r.poses, ties: ties_of(r.ties) }, note))
        })
    }

    /// The step that fits the scan in hand onto the placed scans round it, from where it is now.
    pub fn fit_active(&mut self, cfg: &CoregConfig, reach: f64) -> Result<impl FnOnce() -> OpResult + Send + 'static, String> {
        let k = self.active;
        let scan = self.scans.get(k).ok_or("no scan is in hand")?;
        if k == self.reference || scan.locked {
            return Err(format!("{} is held still: unlock it, or take another scan in hand", scan.name));
        }
        let source = scan.features.as_ref().filter(|f| f.usable()).cloned().ok_or_else(|| format!("{} was not read and prepared", scan.name))?;
        let here = transform_points(&scan.pose, &[scan.pivot])[0];
        // Those nearest it: the far ones see little of the same.
        let mut others: Vec<(f64, usize)> = self.others().into_iter().map(|m| (distance(&transform_points(&self.scans[m].pose, &[self.scans[m].pivot])[0], &here), m)).collect();
        others.sort_by(|a, b| a.0.total_cmp(&b.0));
        others.truncate(6);
        if others.is_empty() {
            return Err("no other scan is placed and shown to fit it to".into());
        }
        let around: Vec<(Arc<ScanFeatures>, Mat4)> = others.iter().filter_map(|(_, m)| self.scans[*m].features.clone().map(|f| (f, self.scans[*m].pose))).collect();
        let (start, name, n, session) = (scan.pose, scan.name.clone(), self.scans.len(), self.session);
        // From the reach asked for down to the last of the settings, halved each time.
        let last = cfg.icp.distances().ok().and_then(|d| d.last().copied()).unwrap_or(0.1);
        let mut icp = cfg.icp.clone();
        let mut reaches = vec![reach.max(last)];
        while reaches[reaches.len() - 1] > 1.5 * last {
            reaches.push((0.5 * reaches[reaches.len() - 1]).max(last));
        }
        icp.voxel_sizes = reaches.iter().map(|r| (r / 5.0).clamp(0.03, 0.3)).collect();
        icp.max_distances = Some(reaches);
        let feed = self.begin_step();
        Ok(move || {
            let target: Vec<Point> = around.iter().flat_map(|(f, pose)| transform_points(pose, &f.icp_points)).collect();
            let prepared = IcpTarget::new(&target, &icp);
            let mut said = std::time::Instant::now();
            let r = icp_watched(&source.icp_points, &prepared, Some(start), &icp, &mut |pose, _| {
                // As often as a display shows them.
                if said.elapsed().as_millis() >= 25 {
                    said = std::time::Instant::now();
                    tell(&feed, Live::Poses(one(n, k, *pose)));
                }
            })
            .map_err(|e| e.to_string())?;
            if r.n_correspondences < 100 {
                return Err(format!("{name} has too little in common with the scans round it where it stands: bring it closer first"));
            }
            let (turn, moved) = transform_difference(&start, &r.transform);
            let note = format!("{name} fitted to {} scans: {:.0} % of its points match, RMSE {:.1} mm; moved {:.3} m, turned {:.3}°", around.len(), 100.0 * r.fitness, 1000.0 * r.inlier_rmse, moved, turn.to_degrees());
            Ok(done(session, What::Moved(one(n, k, r.transform)), note))
        })
    }

    /// The step that refines every placed scan against its neighbours at once.
    pub fn refine(&mut self, cfg: &CoregConfig, log: impl Fn(&str) + Send + Sync + 'static) -> Result<impl FnOnce() -> OpResult + Send + 'static, String> {
        let ready = |k: usize| self.scans[k].placed && self.scans[k].features.as_ref().is_some_and(|f| f.usable());
        let placed: Vec<usize> = (0..self.scans.len()).filter(|&k| ready(k)).collect();
        let at: Vec<Point> = self.scans.iter().map(|s| transform_points(&s.pose, &[s.pivot])[0]).collect();
        // Each scan with the six nearest it.
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for &i in &placed {
            let mut near: Vec<(f64, usize)> = placed.iter().filter(|&&j| j != i).map(|&j| (distance(&at[i], &at[j]), j)).filter(|(d, _)| *d <= cfg.max_pair_distance).collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            edges.extend(near.iter().take(6).map(|(_, j)| (i.min(*j), i.max(*j))));
        }
        edges.sort_unstable();
        edges.dedup();
        if edges.is_empty() {
            return Err("at least two scans must be placed, within the farthest pair of positions of each other".into());
        }
        let features: Vec<Option<Arc<ScanFeatures>>> = (0..self.scans.len()).map(|k| if ready(k) { self.scans[k].features.clone() } else { None }).collect();
        let poses: Vec<Mat4> = self.scans.iter().map(|s| s.pose).collect();
        let held: Vec<usize> = self.anchors().iter().map(|(k, _)| *k).collect();
        let params = RefineParams {
            voxel_sizes: cfg.refinement_voxel_sizes.clone(),
            max_distances: cfg.refinement_max_distances.clone(),
            rounds: cfg.refinement_rounds.max(1) as usize,
            stem_weight: cfg.refinement_stem_weight,
            stem_radius: cfg.refinement_stem_radius,
            min_voxel_points: cfg.refinement_min_voxel_points,
            points_per_scan: cfg.refinement_points_per_scan,
            ..Default::default()
        };
        let (feed, session) = (self.begin_step(), self.session);
        Ok(move || {
            let points: Vec<Vec<Point>> = features.iter().map(|f| f.as_ref().map_or_else(Vec::new, |f| f.icp_points.clone())).collect();
            let stems: Vec<Vec<Point>> = features.iter().map(|f| f.as_ref().map_or_else(Vec::new, |f| f.stem_positions())).collect();
            let of = |poses: &[Mat4]| -> Vec<Option<Mat4>> { poses.iter().zip(&features).map(|(p, f)| f.as_ref().map(|_| *p)).collect() };
            let r = refine_joint_watched(&points, &poses, &edges, &stems, &held, &params, &mut |line| log(line), &mut |poses| tell(&feed, Live::Poses(of(poses)))).map_err(|e| e.to_string())?;
            if r.correspondences == 0 {
                return Err("the placed scans have no surface in common where they stand".into());
            }
            let worst = r.shifts.iter().copied().fold(0.0, f64::max);
            let note = format!("Refined {} scans together: median residual {:.1} to {:.1} mm, largest move {:.1} mm", placed.len(), 1000.0 * r.residual_before, 1000.0 * r.residual_after, 1000.0 * worst);
            Ok(done(session, What::Moved(of(&r.poses)), note))
        })
    }

    /// The step that ends the work: the placed scans merged into a layer, or
    /// the layers that were moved as new layers.
    pub fn merge(&self, settings: &crate::survey::Settings, log: impl Fn(&str) + Send + Sync + 'static) -> Result<impl FnOnce() -> OpResult + Send + 'static, String> {
        if self.n_placed() < 2 {
            return Err("at least two scans must be placed".into());
        }
        let scans: Vec<Scan> = self.scans.iter().map(|s| Scan { points: Shown::default(), ..s.clone() }).collect();
        let (layers, reference) = (self.layers, self.reference);
        let survey = self.survey();
        let settings = settings.clone();
        Ok(move || {
            if let Some(centre) = layers {
                let mut out = Vec::new();
                for s in scans.iter().filter(|s| s.placed && s.pose != Matrix4::identity()) {
                    let Data::Cloud(cloud) = &s.data else { continue };
                    let t = shift(centre) * s.pose * shift(centre.map(|v| -v));
                    out.push(Outcome::Layer { name: format!("{} (aligned)", s.name), path: None, cloud: cloud.transformed(&sylva_rs::Transform(t)), note: format!("{} moved to align with {}", s.name, scans[reference].name) });
                }
                return if out.is_empty() { Err("no layer was moved".into()) } else { Ok(Outcome::Many(out)) };
            }
            let survey = survey?;
            let inputs: Vec<ScanInput> = scans
                .iter()
                .map(|s| match &s.data {
                    Data::File(p) => ScanInput::Path(p.clone()),
                    Data::Cloud(c) => ScanInput::Points(c.xyz.clone()),
                })
                .collect();
            let merged = crate::survey::merge(&survey, &inputs, &settings, &log)?;
            let note = format!("{} of {} scans registered; {} points merged", survey.n_registered(), survey.scans.len(), crate::ops::thousands(merged.len()));
            Ok(Outcome::Survey { survey: Box::new(survey), merged, note })
        })
    }

    /// The survey as it stands, as a finished coregistration.
    pub fn survey(&self) -> Result<crate::survey::Survey, String> {
        let summaries = self
            .scans
            .iter()
            .map(|s| {
                let f = s.features.as_deref();
                sylva_rs::coreg::survey::ScanSummary {
                    name: s.name.clone(),
                    n_points: f.map_or(0, |f| f.n_points as i64),
                    n_stems: f.map_or(0, |f| f.stems.len() as i64),
                    // A scan placed by hand is in the survey, whatever the stems were good for.
                    error: if s.placed { String::new() } else { s.error.clone() },
                    source: match &s.data {
                        Data::File(p) => Some(p.to_string_lossy().into_owned()),
                        Data::Cloud(_) => None,
                    },
                    levelling: s.levelling.unwrap_or_else(Matrix4::identity),
                }
            })
            .collect();
        let result = SurveyResult { pairs: self.pairs.clone(), poses: self.scans.iter().map(|s| s.pose).collect(), reference: self.reference, optimisation: None, registered: self.scans.iter().map(|s| s.placed).collect(), seconds: 0.0, edge_to_pair: Vec::new() };
        let scanners = self.scans.iter().map(|s| s.placed.then(|| transform_points(&s.pose, &[s.pivot])[0])).collect();
        let mut survey = crate::survey::describe(self.label.clone(), summaries, result, scanners)?;
        survey.links.clone_from(&self.links);
        let ties = self.tie_report();
        if !ties.is_empty() {
            survey.report.push_str(&format!("\n\n{ties}"));
        }
        Ok(survey)
    }

    // ------------------------------------------------------- moving by hand

    /// Move the scan in hand by a transform in the world. The caller has
    /// called [`remember`](Self::remember) where the move began.
    pub fn move_active(&mut self, by: &Mat4) {
        let pose = self.scans.get(self.active).map(|s| by * s.pose);
        if let Some(pose) = pose {
            self.set_active(pose);
        }
    }

    /// Put the scan in hand at `pose`, unless it is held still. It then counts as placed.
    pub fn set_active(&mut self, pose: Mat4) {
        if self.active_is_held() || !finite(&pose) {
            return;
        }
        if let Some(s) = self.scans.get_mut(self.active) {
            (s.pose, s.placed) = (pose, true);
            self.unsaved = true;
            self.touch();
        }
    }

    pub fn active_is_held(&self) -> bool {
        self.scans.get(self.active).is_none_or(|s| s.locked || self.active == self.reference)
    }

    /// Where the pivot of the scan in hand is, and its roll, pitch and heading (degrees).
    pub fn active_pose(&self) -> Option<(Point, [f64; 3])> {
        let s = self.scans.get(self.active)?;
        let r = Rotation3::from_matrix_unchecked(s.pose.fixed_view::<3, 3>(0, 0).into_owned());
        let (roll, pitch, yaw) = r.euler_angles();
        Some((transform_points(&s.pose, &[s.pivot])[0], [roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()]))
    }

    /// The pose that puts the pivot of the scan in hand at `at`, turned by `angles` (roll, pitch and heading, degrees).
    pub fn pose_of(&self, at: Point, angles: [f64; 3]) -> Mat4 {
        let r = Rotation3::from_euler_angles(angles[0].to_radians(), angles[1].to_radians(), angles[2].to_radians());
        let pivot = self.scans.get(self.active).map_or([0.0; 3], |s| s.pivot);
        shift(at) * r.to_homogeneous() * shift(pivot.map(|v| -v))
    }

    /// The placed and shown scans other than the one in hand.
    fn others(&self) -> Vec<usize> {
        (0..self.scans.len()).filter(|&m| m != self.active && self.scans[m].placed && self.scans[m].visible).collect()
    }

    /// How well the scan in hand lies on the others where it is now. Not to
    /// be asked while a step is being stopped, which would stop this too.
    pub fn fit(&mut self) -> Option<Fit> {
        const POINTS: usize = 150_000;
        const SAMPLE: usize = 4_000;
        let scan = self.scans.get(self.active)?;
        let own = scan.features.as_ref().filter(|f| f.usable())?.clone();
        let others = self.others();
        let made_for: Vec<Option<Mat4>> = (0..self.scans.len()).map(|m| others.contains(&m).then(|| self.scans[m].pose)).collect();
        if made_for.iter().all(Option::is_none) {
            return None;
        }
        if self.gauge.as_ref().is_none_or(|g| g.scan != self.active || g.made_for != made_for) {
            let each = POINTS / others.len();
            let points: Vec<Point> = others.iter().filter_map(|&m| self.scans[m].features.as_ref().map(|f| transform_points(&self.scans[m].pose, &stride_subsample(&f.icp_points, each)))).flatten().collect();
            // Off the ground, which lies on any other ground wherever it is put.
            let above: Vec<Point> = own.icp_points.iter().zip(&own.icp_heights).filter(|(_, h)| **h > 0.5).map(|(p, _)| *p).collect();
            let sample = stride_subsample(if above.len() > 200 { &above } else { &own.icp_points }, SAMPLE);
            self.gauge = Some(Gauge { scan: self.active, made_for, tree: CoregTree::new(&points), sample });
        }
        let pose = self.scans[self.active].pose;
        self.gauge.as_ref().and_then(|g| g.measure(&pose))
    }

    // --------------------------------------------------------- tie points

    /// A point picked in a scan: the first of a tie point, or its second, which completes it.
    pub fn pick(&mut self, scan: usize, at: Point) -> String {
        let Some(name) = self.scans.get(scan).map(|s| s.name.clone()) else { return String::new() };
        self.touch();
        match self.pending {
            Some((first, from)) if first != scan => {
                self.remember();
                self.pending = None;
                let number = 1 + self.ties.iter().filter_map(|t| t.name.strip_prefix('P').and_then(|n| n.parse::<usize>().ok())).max().unwrap_or(0);
                let tie = Tie { name: format!("P{number}"), used: true, by_hand: true, seen: vec![(first, from), (scan, at)] };
                let said = format!("Tie point {} joins {} and {name}", tie.name, self.scans[first].name);
                self.ties.push(tie);
                said
            }
            _ => {
                self.pending = Some((scan, at));
                format!("Picked in {name}: now click the same place in another scan")
            }
        }
    }

    /// Add a point picked in a scan to a tie point that is there, or put it in the place of that scan's.
    pub fn add_to_tie(&mut self, tie: usize, scan: usize, at: Point) -> String {
        let Some(name) = self.scans.get(scan).map(|s| s.name.clone()) else { return String::new() };
        if tie >= self.ties.len() {
            return String::new();
        }
        self.remember();
        let t = &mut self.ties[tie];
        t.seen.retain(|(s, _)| *s != scan);
        t.seen.push((scan, at));
        t.seen.sort_by_key(|(s, _)| *s);
        let said = format!("Tie point {} is seen in {} scans now, {name} among them", t.name, t.seen.len());
        self.touch();
        said
    }

    /// The tie points in use, seen in the scans that `keep` names.
    fn tie_points(&self, keep: impl Fn(usize) -> bool) -> Vec<TiePoint> {
        self.ties.iter().filter(|t| t.used).map(|t| TiePoint { name: t.name.clone(), observations: t.seen.iter().filter(|(s, _)| keep(*s)).map(|(s, p)| Observation { scan: *s, point: *p }).collect() }).collect()
    }

    /// Move the scan in hand onto the placed scans by the tie points they share.
    pub fn align_active(&mut self, level: bool) -> Result<String, String> {
        let k = self.active;
        if self.active_is_held() {
            return Err("the scan in hand is held still: take another in hand, or unlock it".into());
        }
        let ties = self.tie_points(|s| s == k || self.scans[s].placed);
        let held: Vec<bool> = (0..self.scans.len()).map(|m| m != k).collect();
        let poses: Vec<Mat4> = self.scans.iter().map(|s| s.pose).collect();
        let a = adjust_tie_points(&poses, &held, &ties, level).map_err(|e| e.to_string())?;
        let shared = ties.iter().filter(|t| t.observations.len() > 1 && t.observations.iter().any(|o| o.scan == k)).count();
        let name = self.scans[k].name.clone();
        if !a.solved[k] {
            return Err(too_few(&name, shared, level));
        }
        self.remember();
        self.set_active(a.poses[k]);
        Ok(format!("{name} placed on {shared} tie points, RMS {:.1} mm", 1000.0 * self.tie_rms().unwrap_or(f64::NAN)))
    }

    /// Solve every scan that is not held on the tie points together.
    pub fn adjust_all(&mut self, level: bool) -> Result<String, String> {
        let ties = self.tie_points(|_| true);
        let anchors = self.anchors();
        let held: Vec<bool> = (0..self.scans.len()).map(|m| anchors.iter().any(|(a, _)| *a == m)).collect();
        let poses: Vec<Mat4> = self.scans.iter().map(|s| s.pose).collect();
        let a = adjust_tie_points(&poses, &held, &ties, level).map_err(|e| e.to_string())?;
        let moved: Vec<Option<Mat4>> = (0..poses.len()).map(|k| (a.solved[k] && !held[k]).then(|| a.poses[k])).collect();
        let n = moved.iter().flatten().count();
        if n == 0 {
            return Err(format!("no scan has {} with those that are held", if level { "two tie points" } else { "three tie points off one line" }));
        }
        self.remember();
        self.take_poses(&moved, true);
        Ok(format!("{n} scans adjusted together on the tie points, RMS {:.1} mm", 1000.0 * a.rmse))
    }

    /// Make tie points of the targets that lie together where the scans are placed now.
    pub fn link_near(&mut self, tolerance: f64) -> String {
        let used: Vec<Vec<Point>> = self.scans.iter().map(|s| s.targets.iter().filter(|t| t.used).map(|t| t.at).collect()).collect();
        let (ties, _) = link_targets(&used, &self.poses(), tolerance);
        self.remember();
        self.ties.retain(|t| t.by_hand);
        let n = ties.len();
        self.ties.extend(ties_of(ties));
        self.touch();
        format!("{n} targets are shared by placed scans")
    }

    /// How far (m) each observation of each tie point is from the mean of
    /// those of the placed scans, where the scans are now; NaN with fewer than two.
    pub fn residuals(&self) -> Vec<Vec<f64>> {
        self.ties
            .iter()
            .map(|t| {
                let world: Vec<(bool, Point)> = t.seen.iter().filter_map(|(s, p)| self.scans.get(*s).map(|scan| (scan.placed, transform_points(&scan.pose, &[*p])[0]))).collect();
                let placed: Vec<Point> = world.iter().filter(|w| w.0).map(|w| w.1).collect();
                if placed.len() < 2 {
                    return vec![f64::NAN; world.len()];
                }
                let mean = [0, 1, 2].map(|k| placed.iter().map(|p| p[k]).sum::<f64>() / placed.len() as f64);
                world.iter().map(|(on, p)| if *on { distance(p, &mean) } else { f64::NAN }).collect()
            })
            .collect()
    }

    /// RMS residual (m) of the tie points in use.
    pub fn tie_rms(&self) -> Option<f64> {
        let r: Vec<f64> = self.residuals().iter().zip(&self.ties).filter(|(_, t)| t.used).flat_map(|(r, _)| r.iter().copied()).filter(|r| r.is_finite()).collect();
        (!r.is_empty()).then(|| (r.iter().map(|r| r * r).sum::<f64>() / r.len() as f64).sqrt())
    }

    fn tie_report(&self) -> String {
        if self.ties.is_empty() {
            return String::new();
        }
        let mut lines = vec![format!("Tie points (distance of each observation from their mean, RMS {:.1} mm over those in use):", 1000.0 * self.tie_rms().unwrap_or(f64::NAN))];
        for (t, r) in self.ties.iter().zip(self.residuals()) {
            let seen: Vec<String> = t.seen.iter().zip(r).map(|((s, _), r)| format!("{} {:.1} mm", self.scans[*s].name, 1000.0 * r)).collect();
            lines.push(format!("  {}{}: {}", t.name, if t.used { "" } else { " (not used)" }, seen.join(", ")));
        }
        lines.join("\n")
    }

    /// The centre of a sphere of radius `r` on whose surface the point `at` of a scan lies.
    pub fn sphere_at(&self, scan: usize, at: Point, r: f64) -> Result<Point, String> {
        let s = &self.scans[scan];
        let away = Vector3::from(at) - if s.from_scanner { Vector3::zeros() } else { Vector3::new(at[0], at[1], at[2] + 1.0) };
        let mut centre = Vector3::from(at) + away.normalize() * r;
        let near: Vec<Point> = s.points.positions.par_iter().map(|p| p.map(f64::from)).filter(|p| distance(p, &at) <= 2.2 * r).collect();
        let mut on: Vec<Point> = Vec::new();
        for gate in [0.6, 0.4, 0.25, 0.2, 0.2] {
            on = near.iter().filter(|p| ((Vector3::from(**p) - centre).norm() - r).abs() <= gate * r).copied().collect();
            let Some((c, ..)) = fit_sphere(&on, Some(r), Some(centre.into())) else { break };
            centre = Vector3::from(c);
        }
        let rmse = (on.iter().map(|p| ((Vector3::from(*p) - centre).norm() - r).powi(2)).sum::<f64>() / on.len().max(1) as f64).sqrt();
        if on.len() < 12 {
            return Err(format!("only {} of the points drawn lie on a sphere there: detect the spheres instead, which uses every point of the scan", on.len()));
        }
        if rmse > 0.12 * r || distance(&centre.into(), &at) > 1.5 * r {
            return Err(format!("there is no sphere of {:.0} mm in diameter there", 2000.0 * r));
        }
        Ok(centre.into())
    }

    /// The middle of the bright patch round the point `at` of a scan: the
    /// mean of the brightest points near it, weighted by their strength.
    pub fn patch_at(&self, scan: usize, at: Point, extent: f64) -> Result<Point, String> {
        let p = &self.scans[scan].points;
        if p.strength.len() != p.positions.len() || p.positions.is_empty() {
            return Err("this scan carries no strength of return to find a bright patch by".into());
        }
        let near: Vec<(Point, f64)> = p.positions.par_iter().zip(&p.strength).map(|(q, s)| (q.map(f64::from), f64::from(*s))).filter(|(q, s)| s.is_finite() && distance(q, &at) <= 0.5 * extent).collect();
        let (lo, hi) = near.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (_, s)| (lo.min(*s), hi.max(*s)));
        let half = 0.5 * (lo + hi);
        let bright: Vec<&(Point, f64)> = near.iter().filter(|(_, s)| *s >= half && hi > lo).collect();
        if bright.len() < 3 {
            return Err("no bright patch is there".into());
        }
        let total: f64 = bright.iter().map(|(_, s)| s - half + 1e-9).sum();
        Ok([0, 1, 2].map(|k| bright.iter().map(|(q, s)| q[k] * (s - half + 1e-9)).sum::<f64>() / total))
    }
}

fn too_few(name: &str, shared: usize, level: bool) -> String {
    let need = if level { "two, apart from each other," } else { "three, not on one line," };
    format!("{name} shares {shared} tie points with placed scans; {need} are needed")
}

fn distance(a: &Point, b: &Point) -> f64 {
    (Vector3::from(*a) - Vector3::from(*b)).norm()
}

fn one(n: usize, k: usize, pose: Mat4) -> Vec<Option<Mat4>> {
    (0..n).map(|m| (m == k).then_some(pose)).collect()
}

fn ties_of(ties: Vec<TiePoint>) -> Vec<Tie> {
    ties.into_iter().map(|t| Tie { name: t.name, used: true, by_hand: false, seen: t.observations.into_iter().map(|o| (o.scan, o.point)).collect() }).collect()
}

fn done(session: u64, what: What, note: String) -> Outcome {
    Outcome::Align(Box::new(Done { session, what, note }))
}

fn link_of(p: &PairResult, n: usize) -> Option<Link> {
    let (i, j) = (usize::try_from(p.i).ok()?, usize::try_from(p.j).ok()?);
    (i < n && j < n).then(|| Link { i, j, accepted: p.success, fitness: p.fitness(), rmse: p.rmse(), reason: p.reason.clone() })
}

/// Poses carried outwards from the anchors over the pairs accepted so far
/// (`j` from `i`), the one that fits best each time.
fn spread(n: usize, pairs: &[(usize, usize, Mat4, f64)], anchors: &[(usize, Mat4)]) -> Vec<Option<Mat4>> {
    let mut poses: Vec<Option<Mat4>> = vec![None; n];
    for (k, pose) in anchors {
        poses[*k] = Some(*pose);
    }
    while let Some((i, j, t, _)) = pairs.iter().filter(|(i, j, ..)| poses[*i].is_some() != poses[*j].is_some()).max_by(|a, b| a.3.total_cmp(&b.3)) {
        match (poses[*i], poses[*j]) {
            (None, Some(pose)) => poses[*i] = Some(pose * t),
            (Some(pose), None) => poses[*j] = Some(pose * invert(t)),
            _ => unreachable!("one of the two is placed"),
        }
    }
    poses
}

fn read(scan: &Scan, cfg: &CoregConfig) -> Result<Arc<PointCloud>, String> {
    match &scan.data {
        Data::Cloud(c) => Ok(c.clone()),
        Data::File(p) => read_scan_cloud(p, cfg).map(Arc::new).map_err(|e| e.to_string()),
    }
}

/// All that the preparation of a scan depends on, spelled out: the file as
/// it is now, what the project says of the scan, and the settings that bear
/// on it. None for a scan that is not a file.
fn key_of(scan: &Scan, cfg: &CoregConfig) -> Option<String> {
    let Data::File(path) = &scan.data else { return None };
    let path = std::fs::canonicalize(path).ok()?;
    let about = std::fs::metadata(&path).ok()?;
    let changed = about.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
    // The settings read by `prepare_scan` and the reading of a scan; the others only bear on pairs.
    let settings = (cfg.ground_cell_size, cfg.ground_min_coverage, &cfg.stems, cfg.icp_voxel, cfg.icp_min_planarity, cfg.icp_max_height, &cfg.riscan_filter, &cfg.reading, cfg.min_points_per_scan, cfg.max_points_per_scan);
    Some(format!("{} {PREPARED_AS} {path:?} {} {changed:?} {:?} {:?} {:?} {} {settings:?}", env!("CARGO_PKG_VERSION"), about.len(), scan.name, scan.levelling, scan.listed, scan.from_scanner))
}

/// Under what the targets of a scan are kept.
fn targets_key(scan: &Scan, cfg: &CoregConfig, settings: &TargetSettings) -> Option<String> {
    Some(format!("targets {:?} {}", TargetSettings { on_load: false, ..settings.clone() }, key_of(scan, cfg)?))
}

/// The targets of a scan: those found before with the same settings, or else found in its points.
fn look_for_targets(scan: &Scan, cfg: &CoregConfig, settings: &TargetSettings, kept: Option<&Kept>) -> Result<Vec<Target>, String> {
    if let Some(found) = kept.and_then(|c| c.recall(&targets_key(scan, cfg, settings)?)) {
        return Ok(found);
    }
    find_and_keep(&*read(scan, cfg)?, scan, cfg, settings, kept)
}

fn find_and_keep(cloud: &PointCloud, scan: &Scan, cfg: &CoregConfig, settings: &TargetSettings, kept: Option<&Kept>) -> Result<Vec<Target>, String> {
    let found = find_targets(cloud, scan, settings)?;
    if let Some((c, key)) = kept.and_then(|c| Some((c, targets_key(scan, cfg, settings)?))) {
        // Not kept, they are looked for again.
        let _ = c.keep(&key, &found);
    }
    Ok(found)
}

/// How a scan came to be prepared.
enum Loaded {
    /// It was prepared before.
    Known,
    /// Prepared now, and whether it could be kept.
    Made(Result<(), String>),
}

impl Prepared {
    /// What was kept, if it hangs together.
    fn sound(self) -> Option<Prepared> {
        let f = &self.features;
        let ground = f.ground.as_ref().is_none_or(|g| g.nx.checked_mul(g.ny) == Some(g.elevation.len()) && g.elevation.len() == g.observed.len());
        let drawn = self.shown.strength.is_empty() || self.shown.strength.len() == self.shown.positions.len();
        (ground && drawn && f.icp_heights.len() == self.icp.len()).then_some(self)
    }
}

/// Read one scan, hand over what is drawn of it, then prepare it; or take it as it was prepared before.
fn load_scan(k: usize, scan: &Scan, cfg: &CoregConfig, targets: &TargetSettings, share: usize, kept: Option<&Kept>, feed: &Feed) -> Result<Loaded, String> {
    if !scan.error.is_empty() {
        return Err(scan.error.clone());
    }
    let none = PointCloud::new(Vec::new());
    let place = kept.and_then(|c| Some((c, key_of(scan, cfg)?)));
    if let Some(Prepared { mut shown, mut features, icp }) = place.as_ref().and_then(|(c, key)| c.recall::<Prepared>(key)).and_then(Prepared::sound) {
        shown.positions.truncate(share);
        shown.strength.truncate(share);
        features.icp_points = icp.par_iter().map(|p| p.map(f64::from)).collect();
        tell(feed, Live::Points { scan: k, points: shown });
        let found = if targets.on_load { look_for_targets(scan, cfg, targets, kept)? } else { find_targets(&none, scan, targets)? };
        tell(feed, Live::Targets { scan: k, targets: found });
        tell(feed, Live::Prepared { scan: k, features: Box::new(features) });
        return Ok(Loaded::Known);
    }
    let cloud = read(scan, cfg)?;
    if cloud.is_empty() {
        return Err("the scan holds no points".into());
    }
    let level = scan.levelling.unwrap_or_else(Matrix4::identity);
    let order = crate::layer::display_order(cloud.len(), if place.is_some() { MOST_SHOWN } else { share }, k as u64 + 1);
    let picked: Vec<Point> = order.iter().map(|&i| cloud.xyz[i as usize]).collect();
    let positions: Vec<[f32; 3]> = transform_points(&level, &picked).iter().map(|p| p.map(|v| v as f32)).collect();
    let strength: Vec<f32> = match STRENGTHS.iter().find_map(|n| cloud.attr(n)) {
        Some(a) => order.iter().map(|&i| a.get_f64(i as usize) as f32).collect(),
        None => Vec::new(),
    };
    let first = |n: usize| Shown { positions: positions[..n].to_vec(), strength: strength[..n.min(strength.len())].to_vec() };
    tell(feed, Live::Points { scan: k, points: first(share.min(positions.len())) });
    sylva_rs::util::progress::check();
    // Those the project lists, and with `on_load` those that are found.
    let found = if targets.on_load { find_and_keep(&cloud, scan, cfg, targets, kept)? } else { find_targets(&none, scan, targets)? };
    tell(feed, Live::Targets { scan: k, targets: found });
    sylva_rs::util::progress::check();
    let input = ScanInput::Points(match Arc::try_unwrap(cloud) {
        Ok(own) => own.xyz,
        Err(shared) => shared.xyz.clone(),
    });
    let mut features = prepare_scan(&input, cfg, &scan.name, &scan.listed, scan.levelling.as_ref(), scan.from_scanner.then_some([0.0; 3])).map_err(|e| e.to_string())?;
    if let Data::File(p) = &scan.data {
        features.source = Some(p.to_string_lossy().into_owned());
    }
    let error = features.error.clone();
    tell(feed, Live::Prepared { scan: k, features: Box::new(features.clone()) });
    if !error.is_empty() {
        return Err(error);
    }
    let Some((c, key)) = place else { return Ok(Loaded::Made(Ok(()))) };
    let icp = features.icp_points.par_iter().map(|p| p.map(|v| v as f32)).collect();
    features.icp_points = Vec::new();
    Ok(Loaded::Made(c.keep(&key, &Prepared { shown: Shown { positions, strength }, features, icp })))
}

/// The targets of a scan, in its levelled frame: those the project lists,
/// then those found in the points, the ones with the most returns first.
fn find_targets(cloud: &PointCloud, scan: &Scan, s: &TargetSettings) -> Result<Vec<Target>, String> {
    /// Most returns looked through for bright patches.
    const MOST: usize = 300_000;
    /// Nearer than this to the scanner are returns from the scanner and its tripod.
    const OWN: f64 = 0.5;
    /// Targets closer than this are one.
    const APART: f64 = 0.12;
    let level = scan.levelling.unwrap_or_else(Matrix4::identity);
    let place = |p: Point| transform_points(&level, &[p])[0];
    let mut out: Vec<Target> = scan.listed.iter().map(|r| Target { kind: Kind::Listed, at: place(r.position()), n_points: r.n_points.max(0) as usize, about: if r.name.is_empty() { "listed by the project".into() } else { r.name.clone() }, used: !scan.from_scanner || distance(&r.position(), &[0.0; 3]) >= OWN }).collect();
    let mut found: Vec<Target> = Vec::new();
    if s.spheres && scan.from_scanner && !cloud.is_empty() {
        for b in detect_spheres(&cloud.xyz, [0.0; 3], &s.sphere).map_err(|e| e.to_string())? {
            found.push(Target { kind: Kind::Sphere, at: place(b.centre), n_points: b.n_points, about: format!("{} points, fit {:.1} mm, {:.0} % of its near side seen, diameter {:.0} mm", b.n_points, 1000.0 * b.rmse, 100.0 * b.coverage, 2000.0 * b.radius), used: true });
        }
    }
    found.sort_by(|a, b| b.n_points.cmp(&a.n_points));
    if s.reflectors && !cloud.is_empty() {
        if let Some((name, values)) = STRENGTHS.iter().find_map(|n| cloud.attr_f64(n).map(|v| (*n, v))) {
            let least = if name == "reflectance" {
                s.min_reflectance
            } else {
                let mut v: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
                if v.is_empty() {
                    f64::INFINITY
                } else {
                    let k = ((v.len() - 1) as f64 * (1.0 - s.brightest / 100.0).clamp(0.0, 1.0)) as usize;
                    *v.select_nth_unstable_by(k, f64::total_cmp).1
                }
            };
            let (xyz, values): (Vec<Point>, Vec<f64>) = cloud.xyz.par_iter().zip(&values).filter(|(p, v)| **v >= least && !(scan.from_scanner && distance(p, &[0.0; 3]) < OWN)).map(|(p, v)| (*p, *v)).unzip();
            let bright = values.len();
            if bright > MOST {
                return Err(format!("{} returns are as bright as a target ({name} of {least:.1}): set the threshold higher", crate::ops::thousands(bright)));
            }
            let mut patches = detect_reflectors(&xyz, Some(&values), least, s.cluster_radius, s.min_points, s.max_extent).map_err(|e| e.to_string())?;
            patches.sort_by(|a, b| b.n_points.cmp(&a.n_points));
            found.extend(patches.iter().map(|r| Target { kind: Kind::Reflector, at: place(r.position()), n_points: r.n_points as usize, about: format!("{} points, {name} {:.1}, {:.0} mm wide", r.n_points, r.reflectance, 1000.0 * r.diameter), used: true }));
        } else if !s.spheres {
            return Err("the scan carries no reflectance, amplitude or intensity".into());
        }
    }
    for t in found {
        if out.iter().all(|o| distance(&o.at, &t.at) > APART) {
            out.push(t);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::survey::{from_layers, synthetic_poses, synthetic_with_targets};

    /// Run a step to its end, as the queue would.
    fn run(b: &mut Bench, work: impl FnOnce() -> OpResult) -> String {
        match work() {
            Ok(Outcome::Align(done)) => {
                b.finish_step(done.what);
                done.note
            }
            Ok(_) => panic!("not a step of the bench"),
            Err(e) => panic!("{e}"),
        }
    }

    fn read_bench(n: usize) -> (Bench, Vec<Mat4>) {
        let mut b = Bench::new(&synthetic_with_targets(n, 3), 1);
        let work = b.load(&CoregConfig::default(), &TargetSettings { on_load: true, ..Default::default() }, 1_000_000);
        run(&mut b, work);
        let truth = synthetic_poses(n, 3);
        (b, truth.iter().map(|t| invert(&truth[0]) * t).collect())
    }

    fn off(b: &Bench, truth: &[Mat4]) -> f64 {
        b.scans.iter().zip(truth).map(|(s, t)| transform_difference(&s.pose, t).1).fold(0.0, f64::max)
    }

    #[test]
    fn scans_are_placed_by_the_targets_found_in_them() {
        let (mut b, truth) = read_bench(3);
        for s in &b.scans {
            let n = |kind| s.targets.iter().filter(|t| t.kind == kind).count();
            assert!(n(Kind::Sphere) >= 4 && n(Kind::Reflector) >= 5, "{}: {:?}", s.name, s.targets);
        }
        let work = b.place(&TargetParams::default()).unwrap();
        run(&mut b, work);
        assert!(b.n_placed() == 3 && off(&b, &truth) < 0.02, "{}", off(&b, &truth));
        assert!(b.ties.len() >= 4 && b.tie_rms().unwrap() < 0.02);
        b.undo();
        assert!(b.n_placed() == 1 && b.ties.is_empty());
        b.redo();
        assert_eq!(b.n_placed(), 3);
        // As a finished survey, with the tie points in its report.
        let survey = b.survey().unwrap();
        assert!(survey.n_registered() == 3 && survey.report.contains("Tie points"));
    }

    #[test]
    fn a_scan_put_roughly_in_place_settles_there() {
        let (mut b, truth) = read_bench(2);
        b.active = 1;
        b.remember();
        b.set_active(truth[1]);
        let right = b.fit().unwrap();
        b.set_active(shift([0.3, -0.2, 0.1]) * truth[1] * turn_about([0.0; 3], [0.0, 0.0, 1.0], 0.02));
        let wrong = b.fit().unwrap();
        assert!(right.overlap > 1.3 * wrong.overlap, "{right:?} {wrong:?}");
        let work = b.fit_active(&CoregConfig::default(), 1.0).unwrap();
        let feed = b.feed.clone();
        let done = match work() {
            Ok(Outcome::Align(d)) => d,
            Ok(_) => panic!("not a step"),
            Err(e) => panic!("{e}"),
        };
        assert!(feed.lock().unwrap().iter().any(|l| matches!(l, Live::Poses(_))), "it is seen to move");
        b.finish_step(done.what);
        assert!(off(&b, &truth) < 0.015, "{}", off(&b, &truth));
        // Together, from there.
        let work = b.refine(&CoregConfig::default(), |_| {}).unwrap();
        run(&mut b, work);
        assert!(off(&b, &truth) < 0.015, "{}", off(&b, &truth));
    }

    #[test]
    fn a_held_scan_stays_and_the_others_come_to_it() {
        let (mut b, truth) = read_bench(3);
        // The survey stands elsewhere than its reference would put it.
        let base = shift([100.0, 50.0, 3.0]) * turn_about([0.0; 3], [0.0, 0.0, 1.0], 0.4);
        b.scans[0].pose = base;
        b.active = 1;
        b.set_active(base * truth[1]);
        b.scans[1].locked = true;
        let work = b.register(&CoregConfig::default(), false, |_| {}).unwrap();
        run(&mut b, work);
        assert!(b.scans[0].pose == base && b.scans[1].pose == base * truth[1]);
        let (_, d) = transform_difference(&b.scans[2].pose, &(base * truth[2]));
        assert!(d < 0.03, "{d}");
        b.active = 1;
        assert!(b.fit_active(&CoregConfig::default(), 1.0).is_err() && b.align_active(true).is_err());
    }

    #[test]
    fn layers_far_from_zero_are_aligned_in_their_own_coordinates() {
        let Outcome::Layer { cloud, .. } = crate::ops::synthetic_plot().unwrap() else { panic!("a plot") };
        let far = [502_000.0, 6_950_000.0, 80.0];
        let still = cloud.transformed(&sylva_rs::Transform(shift(far)));
        let moved = cloud.transformed(&sylva_rs::Transform(shift([far[0] + 0.25, far[1] - 0.15, far[2] + 0.05])));
        let mut b = Bench::new(&from_layers(vec![("one".into(), Arc::new(still.clone())), ("two".into(), Arc::new(moved))]), 1);
        let work = b.load(&CoregConfig::default(), &TargetSettings::default(), 400_000);
        run(&mut b, work);
        assert_eq!(b.n_placed(), 2);
        let work = b.fit_active(&CoregConfig::default(), 1.0).unwrap();
        run(&mut b, work);
        let Ok(Outcome::Many(layers)) = b.merge(&Default::default(), |_| {}).unwrap()() else { panic!("no layers") };
        let [Outcome::Layer { name, cloud, .. }] = layers.as_slice() else { panic!("one layer was moved") };
        assert_eq!(name, "two (aligned)");
        let worst = cloud.xyz.iter().zip(&still.xyz).step_by(997).map(|(p, q)| distance(p, q)).fold(0.0, f64::max);
        assert!(worst < 0.01, "{worst}");
    }

    #[test]
    fn poses_spread_from_the_anchors_over_the_best_pairs() {
        let (a, c) = (shift([1.0, 0.0, 0.0]), shift([0.0, 2.0, 0.0]));
        // A poor pair says something else of the last scan.
        let pairs = vec![(1, 0, invert(&a), 0.9), (2, 1, invert(&c), 0.8), (2, 0, shift([9.0, 9.0, 9.0]), 0.1)];
        let poses = spread(4, &pairs, &[(0, Matrix4::identity())]);
        assert!((poses[1].unwrap() - invert(&a)).norm() < 1e-12);
        assert!((poses[2].unwrap() - invert(&a) * invert(&c)).norm() < 1e-12 && poses[3].is_none());
    }

    #[test]
    fn a_scan_that_was_kept_is_the_scan_that_was_prepared() {
        let dir = crate::kept::tests::Scratch::new("scans");
        let made = synthetic_with_targets(2, 3);
        let paths: Vec<PathBuf> = (0..2).map(|k| dir.0.join(format!("scan{k}.ply"))).collect();
        for (k, path) in paths.iter().enumerate() {
            let cloud = made.clouds[k].as_ref().unwrap();
            sylva_rs::io::write(cloud, path).unwrap();
        }
        let source = crate::survey::from_files(&paths);
        let kept = Kept::new(dir.0.join("kept"), 1 << 40);
        let open = |cfg: &CoregConfig, targets: &TargetSettings, budget: usize, kept: Option<Kept>| {
            let mut b = Bench::new(&source, 1);
            b.kept = kept;
            let work = b.load(cfg, targets, budget);
            let note = run(&mut b, work);
            assert!(b.scans.iter().all(|s| s.error.is_empty() && s.features.is_some()), "{note}");
            (b, note)
        };
        // Everything but the time it took.
        let whole = |b: &Bench| -> Vec<String> { b.scans.iter().map(|s| format!("{:?} {:?} {:?} {:?}", ScanFeatures { seconds: 0.0, ..ScanFeatures::clone(s.features.as_ref().unwrap()) }, s.points.positions, s.points.strength, s.targets)).collect() };
        let (cfg, targets) = (CoregConfig::default(), TargetSettings { on_load: true, ..Default::default() });
        let (plain, _) = open(&cfg, &targets, 400_000, None);
        let (first, note) = open(&cfg, &targets, 400_000, Some(kept.clone()));
        assert!(!note.contains("before") && !note.contains("could not"), "{note}");
        let (again, note) = open(&cfg, &targets, 400_000, Some(kept.clone()));
        assert!(note.ends_with("as they were prepared before"), "{note}");
        assert_eq!(whole(&first), whole(&plain));
        assert_eq!(whole(&again), whole(&plain));
        assert!(again.scans[0].targets.iter().any(|t| t.kind == Kind::Sphere));
        // More is drawn when there is room for more.
        let (more, _) = open(&cfg, &targets, 800_000, Some(kept.clone()));
        assert!(more.scans[0].points.positions.len() > again.scans[0].points.positions.len());
        // A setting of the pairs does not bear on the scans; one of the stems does, and so does a change of the file.
        let (_, note) = open(&CoregConfig { max_pair_distance: 12.0, ..cfg.clone() }, &targets, 400_000, Some(kept.clone()));
        assert!(note.ends_with("as they were prepared before"), "{note}");
        let mut other = cfg.clone();
        other.stems.min_slices += 1;
        assert!(!open(&other, &targets, 400_000, Some(kept.clone())).1.contains("before"));
        std::fs::File::options().append(true).open(&paths[1]).unwrap().set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5)).unwrap();
        let (_, note) = open(&cfg, &targets, 400_000, Some(kept.clone()));
        assert!(note.ends_with("1 of them as they were prepared before"), "{note}");
    }

    #[test]
    fn the_scanner_itself_is_no_target() {
        // A bright patch out in the plot, and the tripod under the scanner, as bright and far denser.
        let mut xyz: Vec<Point> = (0..60).map(|k| [6.0 + 0.002 * (k % 8) as f64, 2.0 + 0.004 * (k / 8) as f64, 0.5]).collect();
        xyz.extend((0..40_000).map(|k| [0.001 * (k % 200) as f64 - 0.1, 0.001 * (k / 200) as f64 - 0.1, -0.1]));
        let mut cloud = PointCloud::new(xyz);
        cloud.set_attr("reflectance", sylva_rs::Attr::F64(vec![15.0; 40_060])).unwrap();
        let scan = Scan { listed: Vec::new(), targets: Vec::new(), levelling: None, ..Bench::new(&crate::survey::synthetic(2, 1), 1).scans.remove(0) };
        let found = find_targets(&cloud, &scan, &TargetSettings { spheres: false, ..Default::default() }).unwrap();
        assert!(found.len() == 1 && distance(&found[0].at, &[6.007, 2.014, 0.5]) < 0.005, "{found:?}");
    }
}
