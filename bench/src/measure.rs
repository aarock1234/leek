//! Running one generator for a fixed time and counting what it wrote.
//!
//! The rate is derived from results on disk, never from a tool's own counter:
//! a prefix of `D` bits is hit once per `2^D` keys on average, so
//!
//! ```text
//! rate = hits * 2^D / elapsed
//! ```
//!
//! which cannot be inflated by how a tool defines "an attempt", and which a tool
//! writing malformed keys would fail rather than pass.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::catalog::Tool;
use crate::prefix::Prefix;

/// Files Tor needs in a hidden-service directory. A directory missing any of
/// them was interrupted mid-write and does not count.
const KEY_FILES: [&str; 3] = ["hostname", "hs_ed25519_public_key", "hs_ed25519_secret_key"];

/// How often to check whether a tool exited before its time was up.
const EXIT_CHECK_INTERVAL: Duration = Duration::from_millis(100);

/// Everything needed to run one tool once.
pub struct Run<'a> {
    pub tool: &'a Tool,
    pub prefix: &'a Prefix,
    pub duration: Duration,
    pub search_path: &'a OsStr,
    /// Fresh directory the tool runs in and writes keys to.
    pub out_dir: PathBuf,
    /// Where the tool's stdout and stderr go.
    pub log_path: PathBuf,
}

/// What one run produced.
#[derive(Debug, Clone, Copy)]
pub struct Outcome {
    /// From launch to stop, so start-up costs are included.
    pub elapsed: Duration,
    /// Complete key directories written.
    pub hits: usize,
}

/// One scored run of one tool.
#[derive(Debug, Clone)]
pub struct Measurement {
    pub tool: String,
    pub round: usize,
    pub prefix: Prefix,
    pub outcome: Outcome,
}

impl Measurement {
    /// Keys examined per second, as implied by the hits found.
    pub fn rate(&self) -> f64 {
        let keys_per_hit = 2f64.powi(self.prefix.difficulty_bits() as i32);

        self.outcome.hits as f64 * keys_per_hit / self.outcome.elapsed.as_secs_f64()
    }
}

impl Run<'_> {
    pub fn execute(&self) -> Result<Outcome> {
        fs::create_dir_all(&self.out_dir)
            .with_context(|| format!("creating {}", self.out_dir.display()))?;

        let elapsed = self.run_for_duration()?;
        let hits = count_key_directories(&self.out_dir)?;

        Ok(Outcome {
            elapsed,
            hits,
        })
    }

    fn run_for_duration(&self) -> Result<Duration> {
        let log = File::create(&self.log_path)
            .with_context(|| format!("creating {}", self.log_path.display()))?;

        let started = Instant::now();

        let mut child = Command::new(self.tool.program())
            .args(self.tool.args(self.prefix, &self.out_dir))
            .current_dir(&self.out_dir)
            .env("PATH", self.search_path)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()
            .with_context(|| format!("launching {}", self.tool.name))?;

        while started.elapsed() < self.duration {
            if let Some(status) = child.try_wait()? {
                bail!(
                    "{} exited early with {status}; see {}",
                    self.tool.name,
                    self.log_path.display()
                );
            }

            thread::sleep(EXIT_CHECK_INTERVAL);
        }

        child.kill()?;
        child.wait()?;

        Ok(started.elapsed())
    }
}

fn count_key_directories(out_dir: &Path) -> Result<usize> {
    let mut count = 0;

    for entry in fs::read_dir(out_dir)? {
        let path = entry?.path();

        let is_onion = path
            .extension()
            .is_some_and(|extension| extension == "onion");
        let is_complete = KEY_FILES.iter().all(|file| path.join(file).is_file());

        if is_onion && is_complete {
            count += 1;
        }
    }

    Ok(count)
}
