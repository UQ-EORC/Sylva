// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Work off the interface thread: one step at a time, the rest queued.
//!
//! A running step can be cancelled, and is reported as cancelled at once:
//! the interface does not wait for it. The computation itself stops where
//! it next looks at the library's cancellation flag (see
//! `sylva_rs::util::progress`), which its long loops do many times a second;
//! one that is inside a single call that does not look (the building of a
//! search tree, a read through a vendor's library) runs on until it does, or
//! to its end, and its result is then thrown away. Until it has let go it is
//! kept aside, and nothing queued starts: the flag is one for the whole
//! process, and a step started under it would be stopped by it.

use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use crate::ops::OpResult;

type Work = Box<dyn FnOnce() -> OpResult + Send + 'static>;

struct Running {
    name: String,
    started: Instant,
    rx: Receiver<Option<OpResult>>,
    /// When it was asked to stop, if it was: whatever it returns is discarded.
    asked: Option<Instant>,
}

/// A cancelled step that has been reported and whose computation has not ended yet.
struct Abandoned {
    name: String,
    asked: Instant,
    rx: Receiver<Option<OpResult>>,
}

/// A finished step.
pub struct Finished {
    pub name: String,
    pub took: Duration,
    pub result: OpResult,
    /// The step was cancelled; `result` says so and holds nothing else.
    pub cancelled: bool,
}

pub struct Jobs {
    queue: VecDeque<(String, Work)>,
    running: Option<Running>,
    /// The computation of a cancelled step, kept aside until it lets go.
    abandoned: Option<Abandoned>,
    /// Ask the running computation to stop, and withdraw the request once
    /// it has. The request is one flag for the whole process.
    raise: fn(),
    lower: fn(),
}

impl Default for Jobs {
    fn default() -> Self {
        Jobs { queue: VecDeque::new(), running: None, abandoned: None, raise: sylva_rs::util::progress::cancel, lower: sylva_rs::util::progress::clear_cancel }
    }
}

/// What a cancelled step reports.
pub const CANCELLED: &str = "cancelled";

impl Jobs {
    /// A queue that cancels without the library's flag, which would stop the
    /// computations of the tests running beside this one: a cancelled step runs on, unheard.
    #[cfg(test)]
    pub fn unheard() -> Jobs {
        Jobs { raise: || {}, lower: || {}, ..Default::default() }
    }

    /// Queue a step.
    pub fn push(&mut self, name: impl Into<String>, work: impl FnOnce() -> OpResult + Send + 'static) {
        self.queue.push_back((name.into(), Box::new(work)));
    }

    /// A step is running or queued. A cancelled computation that has not
    /// let go yet does not count: it has been reported, and the interface
    /// is free.
    pub fn busy(&self) -> bool {
        self.running.is_some() || !self.queue.is_empty()
    }

    /// Name of the running step and how long it has run.
    pub fn current(&self) -> Option<(&str, Duration)> {
        self.running.as_ref().map(|r| (r.name.as_str(), r.started.elapsed()))
    }

    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// Whether a step was asked to stop and its computation has not yet let
    /// go. Nothing queued starts while this holds.
    pub fn stopping(&self) -> bool {
        self.abandoned.is_some() || self.running.as_ref().is_some_and(|r| r.asked.is_some())
    }

    /// The cancelled step whose computation has not yet let go, and how
    /// long ago it was asked to.
    pub fn letting_go(&self) -> Option<(&str, Duration)> {
        match (&self.abandoned, &self.running) {
            (Some(a), _) => Some((a.name.as_str(), a.asked.elapsed())),
            (None, Some(r)) => r.asked.map(|asked| (r.name.as_str(), asked.elapsed())),
            (None, None) => None,
        }
    }

    /// Cancel the running step and everything queued behind it. The next
    /// [`poll`](Self::poll) reports the step as cancelled, without waiting
    /// for its computation, which stops where it next looks at the flag.
    pub fn cancel(&mut self) {
        self.queue.clear();
        if let Some(r) = self.running.as_mut().filter(|r| r.asked.is_none()) {
            r.asked = Some(Instant::now());
            (self.raise)();
        }
    }

    /// How far the running step has got, where it says: what it is doing
    /// and the share done (None while the total is not known).
    pub fn progress(&self) -> Option<(String, Option<f32>)> {
        self.running.as_ref()?;
        let (label, done, total) = sylva_rs::util::progress::state().pop()?;
        Some((label, (total > 0).then(|| (done as f32 / total as f32).clamp(0.0, 1.0))))
    }

    /// Start the next step if none is running, and collect a finished one.
    /// `wake` is called from the worker when its step ends, to make the interface look.
    pub fn poll(&mut self, wake: impl Fn() + Send + 'static) -> Option<Finished> {
        // A computation kept aside has let go once it has sent what came of
        // it, or gone without sending: the request to stop is withdrawn then.
        if self.abandoned.as_ref().is_some_and(|a| !matches!(a.rx.try_recv(), Err(TryRecvError::Empty))) {
            self.abandoned = None;
            (self.lower)();
        }
        let mut finished = None;
        if let Some(r) = self.running.take() {
            let (name, took) = (r.name.clone(), r.started.elapsed());
            let done = move |result: OpResult, cancelled: bool| Some(Finished { name, took, result, cancelled });
            match (r.asked, r.rx.try_recv()) {
                // Asked to stop: reported now, whatever it is doing. If it
                // has ended already (unwound, or run to its end) the request
                // is withdrawn; otherwise it is kept aside until it has.
                (Some(_), Ok(_) | Err(TryRecvError::Disconnected)) => {
                    finished = done(Err(CANCELLED.into()), true);
                    (self.lower)();
                }
                (Some(asked), Err(TryRecvError::Empty)) => {
                    finished = done(Err(CANCELLED.into()), true);
                    self.abandoned = Some(Abandoned { name: r.name, asked, rx: r.rx });
                }
                (None, Ok(Some(result))) => finished = done(result, false),
                // Unwound as a cancelled step does, without having been asked to by this queue.
                (None, Ok(None)) => finished = done(Err(CANCELLED.into()), true),
                (None, Err(TryRecvError::Disconnected)) => finished = done(Err("the step stopped without a result".into()), false),
                (None, Err(TryRecvError::Empty)) => self.running = Some(r),
            }
        }
        if self.running.is_none() && self.abandoned.is_none() {
            if let Some((name, work)) = self.queue.pop_front() {
                let (tx, rx) = channel();
                std::thread::spawn(move || {
                    // None: the work unwound because it was cancelled.
                    let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
                        Ok(result) => Some(result),
                        Err(p) if p.is::<sylva_rs::util::progress::Cancelled>() => None,
                        Err(p) => {
                            let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "unknown cause".into());
                            Some(Err(format!("the step failed unexpectedly: {why}")))
                        }
                    };
                    let _ = tx.send(result);
                    wake();
                });
                self.running = Some(Running { name, started: Instant::now(), rx, asked: None });
            }
        }
        finished
    }

    /// Run everything queued to the end, in order (for use without a window),
    /// and wait for a cancelled computation to let go.
    pub fn drain(&mut self) -> Vec<Finished> {
        let mut out = Vec::new();
        while self.busy() || self.stopping() {
            if let Some(f) = self.poll(|| {}) {
                out.push(f);
            } else {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Outcome;

    #[test]
    fn steps_run_in_order_and_a_panic_is_an_error() {
        let mut jobs = Jobs::default();
        jobs.push("one", || Ok(Outcome::Note("1".into())));
        jobs.push("two", || panic!("boom"));
        jobs.push("three", || Err("no".into()));
        assert!(jobs.busy());
        let done = jobs.drain();
        assert!(!jobs.busy());
        assert_eq!(done.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["one", "two", "three"]);
        assert!(matches!(&done[0].result, Ok(Outcome::Note(s)) if s == "1"));
        assert!(matches!(&done[1].result, Err(e) if e.contains("boom")));
        assert!(matches!(&done[2].result, Err(e) if e == "no"));
        assert!(done.iter().all(|f| !f.cancelled));
    }

    /// The library's own flag stops a real computation. It is one flag for
    /// the whole process, so this runs only when asked for, on its own:
    /// `cargo test -p sylva-gui -- --ignored --test-threads=1`.
    #[test]
    #[ignore = "sets the process-wide cancel flag"]
    fn a_real_computation_stops_when_cancelled() {
        use crate::ops;
        let Ok(Outcome::Layer { cloud, .. }) = ops::synthetic_plot() else { unreachable!() };
        let mut cloud = cloud;
        let Ok(Outcome::Update { attrs, .. }) = ops::ground_and_heights(1, &cloud, &ops::GroundMethod::Csf(Default::default()), 0.5) else { panic!("no ground") };
        for (name, a) in attrs {
            cloud.set_attr(name, a).unwrap();
        }
        let Ok(Outcome::Update { trees: Some(trees), .. }) = ops::detect_stems(1, &cloud, &Default::default()) else { panic!("no stems") };
        // How long the models take when left alone, then how soon they stop.
        let trees = trees_segmented(&mut cloud, &trees);
        let started = Instant::now();
        assert!(crate::analysis::build_qsms(1, &cloud, &trees, &Default::default()).is_ok());
        let whole = started.elapsed();
        let mut jobs = Jobs::default();
        let (c, t) = (cloud.clone(), trees.clone());
        jobs.push("models", move || crate::analysis::build_qsms(1, &c, &t, &Default::default()));
        assert!(jobs.poll(|| {}).is_none());
        std::thread::sleep(whole / 10);
        let seen = jobs.progress();
        let asked = Instant::now();
        jobs.cancel();
        let done = jobs.drain();
        println!("models take {whole:.1?}; cancelled a tenth of the way in, they stopped {:.1?} later; progress seen: {seen:?}", asked.elapsed());
        assert!(done.len() == 1 && done[0].cancelled);
        assert!(asked.elapsed() < whole / 2, "the computation unwound rather than running to its end");
        assert!(!sylva_rs::util::progress::cancelled());
    }

    fn trees_segmented(cloud: &mut sylva_rs::PointCloud, trees: &[sylva_rs::trees::Tree]) -> Vec<sylva_rs::trees::Tree> {
        let Ok(Outcome::Update { attrs, trees: Some(t), .. }) = crate::ops::segment_trees(1, cloud, trees, &Default::default(), 100.0) else { panic!("no segmentation") };
        for (name, a) in attrs {
            cloud.set_attr(name, a).unwrap();
        }
        t
    }

    /// How long a step takes when left alone, and how long after it is asked
    /// to stop its computation lets go, asked about a third of the way in.
    /// Whether it unwound, or ran to its end with a result.
    fn stop_latency(work: &(dyn Fn() -> OpResult + Sync)) -> (Duration, Duration, bool) {
        let started = Instant::now();
        if let Err(e) = work() {
            panic!("the step failed when left alone: {e}");
        }
        let whole = started.elapsed();
        std::thread::scope(|s| {
            let running = s.spawn(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)));
            std::thread::sleep(whole.mul_f64(0.3));
            let asked = Instant::now();
            sylva_rs::util::progress::cancel();
            let ended = running.join().expect("the unwinding was caught");
            let latency = asked.elapsed();
            sylva_rs::util::progress::clear_cancel();
            let unwound = matches!(&ended, Err(p) if p.is::<sylva_rs::util::progress::Cancelled>());
            assert!(unwound || ended.is_ok(), "the step failed otherwise than by being cancelled");
            (whole, latency, unwound)
        })
    }

    /// How soon every kind of step the interface runs lets go when cancelled:
    /// a table, for looking at. Run on its own, since the flag is one for
    /// the whole process:
    /// `cargo test -p sylva-gui --release -- --ignored --test-threads=1 --nocapture every_step`.
    #[test]
    #[ignore = "sets the process-wide cancel flag; prints a table of timings"]
    fn every_step_lets_go_when_cancelled() {
        use crate::{analysis, epochs, ops, pulses, survey};
        use sylva_rs::PointCloud;
        fn with(cloud: &mut PointCloud, outcome: OpResult) -> Outcome {
            let mut outcome = outcome.expect("the step ran");
            match &mut outcome {
                Outcome::Update { attrs, .. } => {
                    for (name, a) in std::mem::take(attrs) {
                        cloud.set_attr(name, a).unwrap();
                    }
                }
                Outcome::Quality { residual, .. } => cloud.set_attr("stem_residual", residual.clone()).unwrap(),
                _ => {}
            }
            outcome
        }
        let size: f64 = std::env::var("SYLVA_CANCEL_PLOT").ok().and_then(|s| s.parse().ok()).unwrap_or(60.0);
        let n_trees = (14.0 * (size / 30.0) * (size / 30.0)) as usize;
        let stand = sylva_rs::synthetic::als::stand(n_trees, size, 4.0, (12.0, 22.0), 7).unwrap();
        let mut cloud = sylva_rs::synthetic::forest(&stand, size, (150_000.0 * (size / 30.0) * (size / 30.0)) as usize, 3.0, 7);
        // The labels the plot was made with would do the tools' work for them.
        cloud.attrs.remove("tree_id");
        cloud.attrs.remove("classification");
        let raw = std::sync::Arc::new(cloud.clone());
        let dir = std::env::temp_dir().join(format!("sylva-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("plot.laz");
        let mut rows: Vec<(&str, Duration, Duration, bool)> = Vec::new();
        let mut measure = |name: &'static str, work: &(dyn Fn() -> OpResult + Sync)| {
            let (whole, latency, unwound) = stop_latency(work);
            println!("{name:28} {:8.2} s alone   let go {:7.3} s after the request   {}", whole.as_secs_f64(), latency.as_secs_f64(), if unwound { "unwound" } else { "ran to its end" });
            rows.push((name, whole, latency, unwound));
        };
        println!("{} points, {} trees planted", cloud.len(), stand.len());

        measure("write LAZ", &|| ops::save(1, &raw, &file));
        // A write that is cancelled leaves no file behind: write it again for the reading.
        assert!(!file.exists(), "a cancelled write left a file");
        ops::save(1, &raw, &file).unwrap();
        measure("read LAZ", &|| ops::load(&file));
        measure("voxel downsample 2 cm", &|| ops::voxel_downsample("plot", &raw, 0.02, false));
        measure("outlier removal", &|| ops::outlier_removal("plot", &raw, 8, 2.0));
        measure("ground, PMF", &|| ops::ground_and_heights(1, &raw, &ops::GroundMethod::Pmf(Default::default()), 0.5));
        measure("ground, CSF", &|| ops::ground_and_heights(1, &raw, &ops::GroundMethod::Csf(Default::default()), 0.5));
        let Outcome::Update { dtm, .. } = with(&mut cloud, ops::ground_and_heights(1, &raw, &ops::GroundMethod::Csf(Default::default()), 0.5)) else { unreachable!() };
        let grounded = cloud.clone();
        measure("detect stems", &|| ops::detect_stems(1, &grounded, &Default::default()));
        let Outcome::Update { trees: Some(stems), .. } = with(&mut cloud, ops::detect_stems(1, &grounded, &Default::default())) else { unreachable!() };
        measure("segment trees", &|| ops::segment_trees(1, &grounded, &stems, &Default::default(), 100.0));
        let Outcome::Update { trees: Some(trees), .. } = with(&mut cloud, ops::segment_trees(1, &grounded, &stems, &Default::default(), 100.0)) else { unreachable!() };
        let segmented = cloud.clone();
        measure("prune trees", &|| ops::prune_trees(1, &segmented, &trees, &Default::default()));
        measure("crown metrics", &|| analysis::crown_metrics(1, &segmented, 0.1));
        measure("understorey", &|| analysis::understorey(1, &segmented, &trees, &Default::default()));
        measure("scan quality", &|| analysis::stem_quality(1, &segmented, &trees, &Default::default()));
        measure("PAD profile", &|| analysis::pad_profile(1, &segmented, &Default::default()));
        measure("leaf and wood", &|| analysis::leaf_wood(1, &segmented, &Default::default()));
        with(&mut cloud, analysis::leaf_wood(1, &segmented, &Default::default()));
        let separated = cloud.clone();
        measure("leaf angles", &|| analysis::leaf_angles(1, &separated, &Default::default()));
        measure("structure models", &|| analysis::build_qsms(1, &separated, &trees, &Default::default()));
        let Ok(Outcome::Qsm { set, .. }) = analysis::build_qsms(1, &separated, &trees, &Default::default()) else { panic!("no models") };
        measure("leaves", &|| analysis::add_leaves(1, &separated, &set, &Default::default()));
        measure("tree change", &|| epochs::compare(1, &epochs::Epoch { name: "a", cloud: &separated, trees: &trees, qsm: Some(&set) }, &epochs::Epoch { name: "b", cloud: &separated, trees: &trees, qsm: Some(&set) }, &Default::default()));
        let thin = match ops::voxel_downsample("plot", &raw, 0.05, false) {
            Ok(Outcome::Layer { cloud, .. }) => cloud,
            _ => panic!("no thinned cloud"),
        };
        let moved = thin.transformed(&sylva_rs::transform::Transform::translation(0.05, -0.03, 0.02));
        measure("ICP align", &|| analysis::icp_align("moved", &moved, &thin, &Default::default(), 0.05));
        measure("M3C2", &|| analysis::m3c2_change(1, &thin, &moved, "moved", &analysis::m3c2_start()));

        let scan = pulses::ScanSettings { resolution_deg: 0.05, ..Default::default() };
        let origin = [0.5 * size, 0.5 * size, 1.6];
        measure("simulate scan", &|| pulses::simulate_scan("scan", &grounded, origin, &scan));
        let Ok(Outcome::Pulses { shots, .. }) = pulses::simulate_scan("scan", &grounded, origin, &scan) else { panic!("no scan") };
        let mut echoes = shots.to_pointcloud();
        let heights = ops::ground_and_heights(1, &echoes, &ops::GroundMethod::Csf(Default::default()), 0.5);
        with(&mut echoes, heights);
        println!("{} pulses, {} echoes", shots.n_shots(), echoes.len());
        measure("gap profile", &|| pulses::gap_profile(1, &echoes, &shots, &Default::default()));
        measure("hemispherical image", &|| pulses::hemispherical(1, &echoes, &shots, &Default::default()));
        let grid = pulses::VoxelSettings { params: sylva_rs::voxel::VoxelParams { voxel_size: 0.25 * (size / 60.0).max(1.0), ..Default::default() }, ..Default::default() };
        measure("ray-traced voxels", &|| pulses::voxels(1, "scan", &shots, dtm.as_ref(), &grid));
        let source = survey::synthetic(5, 3);
        measure("coregistration", &|| survey::run(&source, &Default::default(), &|_| {}).map(|(survey, merged)| Outcome::Survey { survey: Box::new(survey), merged, note: String::new() }));

        std::fs::remove_dir_all(&dir).unwrap();
        println!("\n| Step | Alone (s) | Lets go after (s) | How |\n|---|---|---|---|");
        for (name, whole, latency, unwound) in &rows {
            println!("| {name} | {:.2} | {:.3} | {} |", whole.as_secs_f64(), latency.as_secs_f64(), if *unwound { "unwound" } else { "ran to its end" });
        }
        assert!(!sylva_rs::util::progress::cancelled());
    }

    /// A stand-in for the library's flag, which is one for the whole process
    /// and would stop the computations of the tests running beside this one.
    static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    fn test_jobs() -> Jobs {
        use std::sync::atomic::Ordering::SeqCst;
        Jobs { raise: || STOP.store(true, SeqCst), lower: || STOP.store(false, SeqCst), ..Default::default() }
    }

    #[test]
    fn a_cancelled_step_unwinds_and_the_queue_is_dropped() {
        use std::sync::atomic::Ordering::SeqCst;
        let mut jobs = test_jobs();
        // A computation that counts: it unwinds as the library's does once asked to stop.
        jobs.push("long", || loop {
            if STOP.load(SeqCst) {
                std::panic::resume_unwind(Box::new(sylva_rs::util::progress::Cancelled));
            }
            std::thread::sleep(Duration::from_millis(1));
        });
        jobs.push("after", || Ok(Outcome::Note("never".into())));
        assert!(jobs.poll(|| {}).is_none() && jobs.current().is_some());
        jobs.cancel();
        assert!(jobs.stopping() && jobs.queued() == 0);
        let done = jobs.drain();
        assert_eq!(done.len(), 1);
        assert!(done[0].cancelled && done[0].result.as_ref().err().map(String::as_str) == Some(CANCELLED));
        assert!(!STOP.load(SeqCst), "the request is withdrawn once the step has let go");
        assert!(!jobs.busy() && !jobs.stopping());

        // A computation that does not look at the flag runs on. The step is
        // reported as cancelled at once all the same, and the computation
        // kept aside until it lets go.
        let (tx, rx) = channel::<()>();
        jobs.push("deaf", move || {
            rx.recv().ok();
            Ok(Outcome::Note("finished anyway".into()))
        });
        assert!(jobs.poll(|| {}).is_none());
        jobs.cancel();
        jobs.cancel();
        let reported = jobs.poll(|| {}).expect("a cancelled step is reported without waiting for it");
        assert!(reported.cancelled && reported.name == "deaf" && reported.result.as_ref().err().map(String::as_str) == Some(CANCELLED));
        assert!(!jobs.busy() && jobs.current().is_none(), "the interface is free");
        assert!(jobs.stopping() && jobs.letting_go().map(|(name, _)| name) == Some("deaf"));
        assert!(STOP.load(SeqCst), "the request stands until the computation lets go");
        // What is queued meanwhile waits: started under the request, it would be stopped by it.
        jobs.push("next", || if STOP.load(SeqCst) { Err("started under a standing request".into()) } else { Ok(Outcome::Note("ran".into())) });
        for _ in 0..20 {
            assert!(jobs.poll(|| {}).is_none());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(jobs.current().is_none() && jobs.queued() == 1 && jobs.busy());
        tx.send(()).unwrap();
        let done = jobs.drain();
        assert!(done.len() == 1 && !done[0].cancelled && matches!(&done[0].result, Ok(Outcome::Note(s)) if s == "ran"), "the result of the abandoned step is discarded and the next one runs");
        assert!(!STOP.load(SeqCst) && !jobs.stopping() && jobs.letting_go().is_none());

        // Cancelling while a computation is kept aside drops what was queued behind it.
        let (tx, rx) = channel::<()>();
        jobs.push("deaf again", move || {
            rx.recv().ok();
            Ok(Outcome::Note("finished anyway".into()))
        });
        assert!(jobs.poll(|| {}).is_none());
        jobs.cancel();
        assert!(jobs.poll(|| {}).is_some_and(|f| f.cancelled));
        jobs.push("never", || Ok(Outcome::Note("never".into())));
        jobs.cancel();
        assert!(jobs.queued() == 0 && !jobs.busy() && jobs.stopping());
        tx.send(()).unwrap();
        assert!(jobs.drain().is_empty());
        assert!(!STOP.load(SeqCst) && !jobs.stopping());
        // With nothing running there is nothing to cancel, and no request is left standing.
        jobs.cancel();
        assert!(!STOP.load(SeqCst));
    }
}
