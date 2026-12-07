// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Work off the interface thread: one step at a time, the rest queued.

use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use crate::ops::OpResult;

type Work = Box<dyn FnOnce() -> OpResult + Send + 'static>;

struct Running {
    name: String,
    started: Instant,
    rx: Receiver<OpResult>,
}

/// A finished step.
pub struct Finished {
    pub name: String,
    pub took: Duration,
    pub result: OpResult,
}

#[derive(Default)]
pub struct Jobs {
    queue: VecDeque<(String, Work)>,
    running: Option<Running>,
}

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

    /// Start the next step if none is running, and collect a finished one.
    /// `wake` is called from the worker when its step ends, to make the interface look.
    pub fn poll(&mut self, wake: impl Fn() + Send + 'static) -> Option<Finished> {
        let mut finished = None;
        if let Some(r) = &self.running {
            match r.rx.try_recv() {
                Ok(result) => finished = Some(Finished { name: r.name.clone(), took: r.started.elapsed(), result }),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => finished = Some(Finished { name: r.name.clone(), took: r.started.elapsed(), result: Err("the step stopped without a result".into()) }),
            }
            if finished.is_some() {
                self.running = None;
            }
        }
        if self.running.is_none() {
            if let Some((name, work)) = self.queue.pop_front() {
                let (tx, rx) = channel();
                std::thread::spawn(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|p| {
                        let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "unknown cause".into());
                        Err(format!("the step failed unexpectedly: {why}"))
                    });
                    let _ = tx.send(result);
                    wake();
                });
                self.running = Some(Running { name, started: Instant::now(), rx });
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
    }
}
