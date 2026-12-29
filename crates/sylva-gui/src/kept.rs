// Sylva: LiDAR processing for forest ecology and remote sensing research.
// Copyright (C) 2026 Tim Devereux, The University of Queensland.
// Free software under the GNU General Public License v3.0 or later;
// see the LICENSE file. There is no warranty, to the extent permitted by law.
//! Results that took long to compute from a file, kept on disk for the next
//! time: the scans of a survey as they were prepared for coregistration, and
//! the targets found in them.
//!
//! Every result is a file of its own in a folder of the user's cache, under
//! a key that spells out all it was made from (the file with its size and
//! time of change, and the settings). The key is written into the file and
//! compared when it is read: a result is used only for the very same input,
//! and one that is damaged is made again. The results used longest ago are
//! deleted when all together grow larger than allowed.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::project::{pack_file, unpack_file, Pack};

const EXTENSION: &str = "kept";

/// The folder of the kept results.
#[derive(Debug, Clone)]
pub struct Kept {
    dir: PathBuf,
    /// Bytes they may take up together.
    most: u64,
}

/// The folder for what can be made again, as the system has it.
fn cache_home() -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).map(PathBuf::from).filter(|p| p.is_absolute());
    if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|h| h.join("Library/Caches"))
    } else {
        var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
    }
}

/// FNV-1a of 128 bits: the same in every build, unlike the hashes of the standard library.
fn name_of(key: &str) -> String {
    let hash = key.bytes().fold(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d_u128, |h, b| (h ^ b as u128).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b));
    format!("{hash:032x}")
}

impl Kept {
    /// The folder of the user, holding at most `most` bytes; None on a system without one.
    pub fn of_user(most: u64) -> Option<Kept> {
        Some(Kept::new(cache_home()?.join("sylva").join("scans"), most))
    }

    pub fn new(dir: PathBuf, most: u64) -> Kept {
        Kept { dir, most }
    }

    fn file(&self, key: &str) -> PathBuf {
        self.dir.join(name_of(key)).with_extension(EXTENSION)
    }

    /// What was kept under `key`; None if nothing was, or it cannot be read.
    pub fn recall<T: Pack>(&self, key: &str) -> Option<T> {
        let path = self.file(key);
        let what = unpack_file(&path, key).ok()?;
        // The time of change says when it was last of use.
        if let Ok(f) = std::fs::File::options().append(true).open(&path) {
            let _ = f.set_modified(SystemTime::now());
        }
        Some(what)
    }

    /// Keep `what` under `key`, and delete what was not used for longest if there is too much.
    pub fn keep<T: Pack>(&self, key: &str, what: &T) -> Result<(), String> {
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        let path = self.file(key);
        pack_file(what, key, &path).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        self.trim(&path);
        Ok(())
    }

    /// The files of this folder that are its own, with their size and time of last use.
    fn files(&self, extension: &str) -> Vec<(PathBuf, u64, SystemTime)> {
        let Ok(dir) = std::fs::read_dir(&self.dir) else { return Vec::new() };
        dir.flatten()
            .filter(|e| Path::new(&e.file_name()).extension().is_some_and(|x| x == extension))
            .filter_map(|e| {
                let m = e.metadata().ok().filter(|m| m.is_file())?;
                Some((e.path(), m.len(), m.modified().unwrap_or(SystemTime::UNIX_EPOCH)))
            })
            .collect()
    }

    fn trim(&self, newest: &Path) {
        // What a run that was killed left half written.
        for (path, _, at) in self.files("part") {
            if at.elapsed().is_ok_and(|age| age > Duration::from_secs(24 * 3600)) {
                let _ = std::fs::remove_file(path);
            }
        }
        let mut files = self.files(EXTENSION);
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        files.sort_by_key(|f| f.2);
        for (path, size, _) in files {
            if total <= self.most {
                break;
            }
            if path != newest && std::fs::remove_file(&path).is_ok() {
                total -= size;
            }
        }
    }

    /// Bytes that are taken up.
    pub fn size(&self) -> u64 {
        self.files(EXTENSION).iter().map(|f| f.1).sum()
    }

    /// Delete everything that was kept.
    pub fn clear(&self) {
        for (path, _, _) in self.files(EXTENSION) {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A folder that is deleted at the end of a test.
    pub struct Scratch(pub PathBuf);

    impl Scratch {
        pub fn new(name: &str) -> Scratch {
            let dir = std::env::temp_dir().join(format!("sylva-kept-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn what_is_kept_comes_back_under_its_key_alone() {
        let dir = Scratch::new("key");
        let kept = Kept::new(dir.0.join("made"), 1 << 20);
        assert_eq!(kept.recall::<Vec<f64>>("a"), None);
        let what = vec![1.5, f64::NAN, -0.0];
        kept.keep("a", &what).unwrap();
        let back: Vec<f64> = kept.recall("a").unwrap();
        assert!(back.iter().zip(&what).all(|(a, b)| a.to_bits() == b.to_bits()) && back.len() == 3);
        assert_eq!(kept.recall::<Vec<f64>>("b"), None);
        // A file under the name of another key, one cut short, and one of another kind.
        std::fs::copy(kept.file("a"), kept.file("b")).unwrap();
        assert_eq!(kept.recall::<Vec<f64>>("b"), None);
        assert_eq!(kept.recall::<Vec<u32>>("a"), None);
        let bytes = std::fs::read(kept.file("a")).unwrap();
        std::fs::write(kept.file("a"), &bytes[..bytes.len() - 5]).unwrap();
        assert_eq!(kept.recall::<Vec<f64>>("a"), None);
        kept.keep("a", &what).unwrap();
        assert!(kept.recall::<Vec<f64>>("a").is_some());
    }

    #[test]
    fn what_was_not_used_for_longest_goes_first_and_nothing_else_does() {
        let dir = Scratch::new("trim");
        let kept = Kept::new(dir.0.clone(), 20_000);
        std::fs::write(dir.0.join("notes.txt"), "not a kept result").unwrap();
        let what = vec![0u8; 8000];
        let aged = |key: &str, hours: u64| std::fs::File::options().append(true).open(kept.file(key)).unwrap().set_modified(SystemTime::now() - Duration::from_secs(3600 * hours)).unwrap();
        kept.keep("old", &what).unwrap();
        aged("old", 3);
        kept.keep("older", &what).unwrap();
        aged("older", 5);
        // Used again, the older one is the newer.
        assert!(kept.recall::<Vec<u8>>("older").is_some());
        kept.keep("new", &what).unwrap();
        assert!(kept.recall::<Vec<u8>>("old").is_none() && kept.recall::<Vec<u8>>("older").is_some() && kept.recall::<Vec<u8>>("new").is_some());
        assert!(kept.size() <= 20_000);
        kept.clear();
        assert_eq!(kept.size(), 0);
        assert!(dir.0.join("notes.txt").exists());
    }
}
