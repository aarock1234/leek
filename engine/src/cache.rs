//! Where leek keeps results that are slow to produce and safe to lose.
//!
//! Entries are named by a hash of everything they depend on, plus leek's own
//! version, so a changed input simply misses. Losing the directory costs the
//! next run some start-up time and nothing else.

use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;

const DIRECTORY: &str = "leek-cache";

/// The file for an entry of the given kind, such as `ptx`, and key.
fn path(kind: &str, key: &impl Hash) -> PathBuf {
    let mut hasher = DefaultHasher::new();
    env!("CARGO_PKG_VERSION").hash(&mut hasher);
    key.hash(&mut hasher);

    std::env::temp_dir()
        .join(DIRECTORY)
        .join(format!("{:016x}.{kind}", hasher.finish()))
}

pub fn read(kind: &str, key: &impl Hash) -> Option<String> {
    fs::read_to_string(path(kind, key)).ok()
}

/// Store an entry. Failure is ignored: the cache is only an optimisation.
pub fn write(kind: &str, key: &impl Hash, contents: &str) {
    let path = path(kind, key);

    if let Some(directory) = path.parent() {
        let _ = fs::create_dir_all(directory);
    }
    let _ = fs::write(path, contents);
}
