// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Work off the interface thread: one step at a time, the rest queued.
//!
//! A running step can be cancelled. The library's long computations count
//! their progress, and a cancelled one unwinds at its next count (see
//! `sylva_rs::util::progress`); a computation that does not count runs to
//! its end, and its result is then thrown away. Either way nothing else
//! starts until the cancelled step has let go.

use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use crate::ops::OpResult;

type Work = Box<dyn FnOnce() -> OpResult + Send + 'static>;

struct Running {
    name: String,
    started: Instant,
    rx: Receiver<Option<OpResult>>,
    /// Asked to stop: whatever it returns is discarded.
    cancelled: bool,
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
    /// Ask the running computation to stop, and withdraw the request once
    /// it has. The request is one flag for the whole process.
    raise: fn(),
    lower: fn(),
}

impl Default for Jobs {
    fn default() -> Self {
        Jobs { queue: VecDeque::new(), running: None, raise: sylva_rs::util::progress::cancel, lower: sylva_rs::util::progress::clear_cancel }
    }
}

/// What a cancelled step reports.
pub const CANCELLED: &str = "cancelled";

impl Jobs {
    /// Queue a step.
    pub fn push(&mut self, name: impl Into<String>, work: impl FnOnce() -> OpResult + Send + 'static) {
        self.queue.push_back((name.into(), Box::new(work)));
    }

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

    /// Whether the running step was asked to stop and has not yet let go.
    pub fn stopping(&self) -> bool {
        self.running.as_ref().is_some_and(|r| r.cancelled)
    }

    /// Cancel the running step and everything queued behind it. The step
    /// stops at its next progress count, or where it does not count runs
    /// to its end and is discarded; [`poll`](Self::poll) reports it then.
    pub fn cancel(&mut self) {
        self.queue.clear();
        if let Some(r) = self.running.as_mut().filter(|r| !r.cancelled) {
            r.cancelled = true;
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
        let mut finished = None;
        if let Some(r) = &self.running {
            let done = |result: OpResult, cancelled: bool| Some(Finished { name: r.name.clone(), took: r.started.elapsed(), result, cancelled });
            match r.rx.try_recv() {
                // A step asked to stop is cancelled whether it unwound or ran to its end.
                Ok(Some(result)) if !r.cancelled => finished = done(result, false),
                Ok(_) => finished = done(Err(CANCELLED.into()), true),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => finished = done(Err("the step stopped without a result".into()), false),
            }
            if finished.is_some() {
                if r.cancelled {
                    // The work has let go: the next step must not find the request still standing.
                    (self.lower)();
                }
                self.running = None;
            }
        }
        if self.running.is_none() {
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
                self.running = Some(Running { name, started: Instant::now(), rx, cancelled: false });
            }
        }
        finished
    }

    /// Run everything queued to the end, in order (for use without a window).
    pub fn drain(&mut self) -> Vec<Finished> {
        let mut out = Vec::new();
        while self.busy() {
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

        // A computation that does not count runs to its end; its result is discarded all the same.
        let (tx, rx) = channel::<()>();
        jobs.push("deaf", move || {
            rx.recv().ok();
            Ok(Outcome::Note("finished anyway".into()))
        });
        assert!(jobs.poll(|| {}).is_none());
        jobs.cancel();
        jobs.cancel();
        assert!(jobs.poll(|| {}).is_none() && jobs.busy(), "nothing else starts until it lets go");
        tx.send(()).unwrap();
        let done = jobs.drain();
        assert!(done.len() == 1 && done[0].cancelled && done[0].result.is_err());
        assert!(!STOP.load(SeqCst));
        // With nothing running there is nothing to cancel, and no request is left standing.
        jobs.cancel();
        assert!(!STOP.load(SeqCst));
    }
}
