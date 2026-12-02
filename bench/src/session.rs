//! One benchmark session: its directory on disk and its raw results.
//!
//! ```text
//! runs/<timestamp>/
//!   results.csv           one row per scored run
//!   <label>-<tool>.log    each run's stdout and stderr
//!   <label>-<tool>/       each run's key directories, removed after counting
//! ```

use std::ffi::OsString;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::catalog::Tool;
use crate::measure::{Measurement, Outcome, Run};
use crate::prefix::Prefix;

pub struct Session {
    root: PathBuf,
    results: csv::Writer<File>,
    search_path: OsString,
    keep_keys: bool,
}

/// One line of `results.csv`.
#[derive(Serialize)]
struct ResultRow<'a> {
    round: usize,
    tool: &'a str,
    device: &'a str,
    prefix: &'a str,
    difficulty_bits: u32,
    seconds: f64,
    hits: usize,
    keys_per_second: f64,
}

impl Session {
    /// Start a session in a new timestamped directory under `runs_dir`.
    ///
    /// The root is absolute because tools run with their output directory as
    /// the working directory; a relative `{out}` would nest inside itself.
    pub fn create(runs_dir: &Path, search_path: OsString, keep_keys: bool) -> Result<Self> {
        let stamp = jiff::ZonedDateTime::now()
            .strftime("%Y-%m-%d_%H-%M-%S")
            .to_string();
        let root = std::path::absolute(runs_dir.join(stamp))
            .with_context(|| format!("resolving {}", runs_dir.display()))?;

        fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;

        let results_path = root.join("results.csv");
        let results = csv::Writer::from_path(&results_path)
            .with_context(|| format!("creating {}", results_path.display()))?;

        Ok(Self {
            root,
            results,
            search_path,
            keep_keys,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Run `tool` once. `label` names the run's files, such as `warmup` or `r01`.
    pub fn run(
        &self,
        label: &str,
        tool: &Tool,
        prefix: &Prefix,
        duration: Duration,
    ) -> Result<Outcome> {
        let name = format!("{label}-{}", tool.name);
        let out_dir = self.root.join(&name);

        let run = Run {
            tool,
            prefix,
            duration,
            search_path: &self.search_path,
            out_dir: out_dir.clone(),
            log_path: self.root.join(format!("{name}.log")),
        };

        let outcome = run.execute()?;

        // These are real secret keys for throwaway addresses; nothing needs them.
        if !self.keep_keys {
            fs::remove_dir_all(&out_dir)
                .with_context(|| format!("removing {}", out_dir.display()))?;
        }

        Ok(outcome)
    }

    /// Append a scored run to `results.csv`, flushing so a crash loses nothing.
    pub fn record(&mut self, tool: &Tool, measurement: &Measurement) -> Result<()> {
        self.results.serialize(ResultRow {
            round: measurement.round,
            tool: &tool.name,
            device: &tool.device,
            prefix: measurement.prefix.as_str(),
            difficulty_bits: measurement.prefix.difficulty_bits(),
            seconds: measurement.outcome.elapsed.as_secs_f64(),
            hits: measurement.outcome.hits,
            keys_per_second: measurement.rate(),
        })?;

        self.results.flush()?;

        Ok(())
    }
}
