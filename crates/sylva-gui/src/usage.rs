// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Processor and memory use of the machine and of this program, for the
//! status bar: a long step on a large plot can fill the memory, and it is
//! better seen coming.

use std::time::{Duration, Instant};

use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

/// How often the figures are read again.
pub const INTERVAL: Duration = Duration::from_secs(1);

/// The figures as last read.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Reading {
    /// Processor use of the whole machine, all cores together (0 to 100 %).
    pub cpu: f32,
    /// Logical cores.
    pub cores: usize,
    /// Memory in use on the machine and its total (bytes).
    pub memory_used: u64,
    pub memory_total: u64,
    /// Memory this program holds (bytes); 0 where it cannot be read.
    pub own_memory: u64,
    /// Processor use of this program in cores (1.0 is one core busy).
    pub own_cores: f32,
}

impl Reading {
    /// Share of the machine's memory in use (0 to 1).
    pub fn memory_fraction(&self) -> f32 {
        if self.memory_total == 0 {
            return 0.0;
        }
        (self.memory_used as f64 / self.memory_total as f64) as f32
    }
}

/// Bytes as gigabytes with one decimal, or megabytes below one gigabyte.
pub fn bytes(n: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let gb = n as f64 / GB;
    if gb >= 0.95 {
        format!("{gb:.1} GB")
    } else {
        format!("{:.0} MB", n as f64 / (1024.0 * 1024.0))
    }
}

pub struct Usage {
    /// None where the machine cannot be asked, in which case nothing is reported.
    system: Option<System>,
    pid: Option<Pid>,
    read: Option<Instant>,
    reading: Reading,
}

impl Default for Usage {
    fn default() -> Self {
        Usage { system: System::new().ok(), pid: sysinfo::get_current_pid().ok(), read: None, reading: Reading::default() }
    }
}

impl Usage {
    /// The current figures, read again if the last reading is older than
    /// [`INTERVAL`]. Processor use is measured between two readings, so the
    /// first one reports none. Where the machine cannot be asked the total
    /// memory stays 0.
    pub fn reading(&mut self) -> Reading {
        if self.read.is_some_and(|t| t.elapsed() < INTERVAL) {
            return self.reading;
        }
        self.read = Some(Instant::now());
        let Some(system) = self.system.as_mut() else { return self.reading };
        system.refresh_cpu_usage();
        system.refresh_memory();
        let mut reading = Reading { cpu: system.global_cpu_usage(), cores: system.cpus().len(), memory_used: system.used_memory(), memory_total: system.total_memory(), ..Default::default() };
        if let Some(pid) = self.pid {
            system.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), false, ProcessRefreshKind::nothing().with_cpu().with_memory());
            if let Some(process) = system.process(pid) {
                reading.own_memory = process.memory();
                reading.own_cores = process.cpu_usage() / 100.0;
            }
        }
        self.reading = reading;
        reading
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_machine_is_read() {
        let mut usage = Usage::default();
        let first = usage.reading();
        assert!(first.memory_total > 0 && first.memory_used > 0 && first.memory_used <= first.memory_total);
        assert!(first.cores >= 1 && (0.0..=1.0).contains(&first.memory_fraction()));
        assert!(first.own_memory > 0 && first.own_memory < first.memory_total, "{first:?}");
        // Within the interval the same reading comes back without the machine being asked again.
        assert_eq!(usage.reading(), first);
        assert_eq!(Reading::default().memory_fraction(), 0.0);
    }

    #[test]
    fn sizes_read_well() {
        assert_eq!(bytes(512 * 1024 * 1024), "512 MB");
        assert_eq!(bytes(3 * 1024 * 1024 * 1024 / 2), "1.5 GB");
        assert_eq!(bytes(64 * 1024 * 1024 * 1024), "64.0 GB");
    }
}
