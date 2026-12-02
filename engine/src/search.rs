//! The search loop: launch, collect, verify, write, repeat.
//!
//! The next launch is queued before the previous one's hits are verified and
//! written, so the GPU never waits on the CPU or the disk.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::gpu::{Device, DeviceConfig, DeviceHit};
use crate::key::{SecretScalar, Verification, VerifiedKey};
use crate::keyfile::write_service_dir;
use crate::pattern::Prefix;
use crate::tune::{self, TuneRequest};
use crate::walk::{Position, WalkLayout};

/// Hits a launch may report before some are dropped. At 12 G/s and the
/// shortest prefixes worth benchmarking this is far more than a launch finds.
const MAX_HITS_PER_LAUNCH: u32 = 1 << 16;

/// How often the progress line is refreshed.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(2);

pub struct SearchOptions {
    pub prefixes: Vec<Prefix>,
    pub out_dir: PathBuf,
    /// Stop after this many keys; `None` runs until interrupted.
    pub count: Option<u64>,
    /// Stop after searching this long, reporting the rate; `None` runs on.
    pub duration: Option<Duration>,
    pub half: u32,
    pub threads: Option<u32>,
    /// Blocks per multiprocessor the kernel is compiled for; `None` uses
    /// whichever is fastest on this GPU.
    pub min_blocks: Option<u32>,
    /// Measure the fastest `min_blocks` again instead of using the cache.
    pub retune: bool,
    /// Target duration of one launch. Short enough to stay well under the
    /// Windows display-driver watchdog, long enough that launch overhead is
    /// noise.
    pub launch_time: Duration,
    pub quiet: bool,
}

/// Running totals for the progress line.
struct Progress {
    started: Instant,
    last_report: Instant,
    examined: u64,
    found: u64,
}

/// A launch in flight: which batches of the walks it covers.
#[derive(Clone, Copy)]
struct Launch {
    first_batch: u64,
    batches: u32,
    started: Instant,
}

pub fn run(options: &SearchOptions) -> Result<()> {
    let layout = WalkLayout::new(SecretScalar::random_origin()?, options.half);
    let filters: Vec<_> = options.prefixes.iter().map(Prefix::filter).collect();

    let min_blocks = match options.min_blocks {
        Some(min_blocks) => min_blocks,
        None => tune::min_blocks(&TuneRequest {
            layout: &layout,
            filters: &filters,
            threads: options.threads,
            max_hits: MAX_HITS_PER_LAUNCH,
            retune: options.retune,
            quiet: options.quiet,
        })?,
    };

    let config = DeviceConfig {
        threads: options.threads,
        min_blocks,
        max_hits: MAX_HITS_PER_LAUNCH,
    };
    let mut device = Device::open(&config, &layout, &filters)?;

    if !options.quiet {
        report_start(&device, &layout, options);
    }

    std::fs::create_dir_all(&options.out_dir)
        .with_context(|| format!("creating {}", options.out_dir.display()))?;

    let keys_per_batch = u64::from(device.info().threads) * layout.candidates_per_batch();

    let mut progress = Progress {
        started: Instant::now(),
        last_report: Instant::now(),
        examined: 0,
        found: 0,
    };

    let mut current = Launch {
        first_batch: 0,
        batches: 1,
        started: Instant::now(),
    };
    device.launch(current.batches)?;

    loop {
        let hits = device.collect()?;
        let finished = current;

        current = Launch {
            first_batch: finished.first_batch + u64::from(finished.batches),
            batches: next_batch_count(finished, options.launch_time),
            started: Instant::now(),
        };
        device.launch(current.batches)?;

        progress.examined += keys_per_batch * u64::from(finished.batches);

        if save_hits(&hits, finished, &layout, options, &mut progress)?.is_break() {
            return Ok(());
        }

        if options
            .duration
            .is_some_and(|limit| progress.started.elapsed() >= limit)
        {
            report_progress(&mut progress);
            return Ok(());
        }

        if !options.quiet && progress.last_report.elapsed() >= PROGRESS_INTERVAL {
            report_progress(&mut progress);
        }
    }
}

/// Verify and write each hit of a finished launch, stopping once `count`
/// keys have been found.
fn save_hits(
    hits: &[DeviceHit],
    launch: Launch,
    layout: &WalkLayout,
    options: &SearchOptions,
    progress: &mut Progress,
) -> Result<ControlFlow<()>> {
    for &hit in hits {
        let key = match verify_hit(layout, &options.prefixes, launch.first_batch, hit)? {
            Verification::Verified(key) => key,
            Verification::NotAMatch(address) => {
                eprintln!(
                    "warning: skipping {address}, which the device flagged but matches no prefix"
                );
                continue;
            }
        };

        let dir = write_service_dir(&options.out_dir, &key)?;

        println!("{}", key.address().hostname());
        if !options.quiet {
            eprintln!("  written to {}", dir.display());
        }

        progress.found += 1;
        if options.count.is_some_and(|count| progress.found >= count) {
            return Ok(ControlFlow::Break(()));
        }
    }

    Ok(ControlFlow::Continue(()))
}

/// Scale the next launch toward the target duration, growing at most fourfold
/// per launch so the first, tiny measurement cannot overshoot.
fn next_batch_count(finished: Launch, target: Duration) -> u32 {
    let elapsed = finished.started.elapsed().as_secs_f64().max(1e-6);
    let ratio = target.as_secs_f64() / elapsed;
    let scaled = (f64::from(finished.batches) * ratio.min(4.0)).round();

    scaled.clamp(1.0, f64::from(u32::MAX)) as u32
}

fn verify_hit(
    layout: &WalkLayout,
    prefixes: &[Prefix],
    first_batch: u64,
    hit: DeviceHit,
) -> Result<Verification> {
    let position = Position {
        thread: hit.thread,
        batch: first_batch + u64::from(hit.batch),
        step: hit.step,
    };

    let scalar = layout.scalar_at(position)?;

    VerifiedKey::verify(scalar, prefixes)
        .with_context(|| format!("verifying the candidate at {position:?}"))
}

fn report_start(device: &Device, layout: &WalkLayout, options: &SearchOptions) {
    let info = device.info();

    let prefixes: Vec<&str> = options.prefixes.iter().map(Prefix::as_str).collect();
    let easiest = options
        .prefixes
        .iter()
        .map(Prefix::difficulty_bits)
        .min()
        .unwrap_or(0);

    eprintln!(
        "leek: searching for {} ({easiest} bits)",
        prefixes.join(", ")
    );
    eprintln!(
        "  {}, {} SMs, {} walks, {} registers, {} KB local memory per walk",
        info.name,
        info.multiprocessors,
        info.threads,
        info.registers,
        info.local_bytes / 1024
    );
    eprintln!(
        "  {} candidates per batch, one inversion each",
        layout.candidates_per_batch()
    );
}

fn report_progress(progress: &mut Progress) {
    let seconds = progress.started.elapsed().as_secs_f64();
    let rate = progress.examined as f64 / seconds;

    eprintln!(
        "  {:>8.2} G examined  {:>6.2} G/s  {:>7.1}s  {} found",
        progress.examined as f64 / 1e9,
        rate / 1e9,
        seconds,
        progress.found
    );

    progress.last_report = Instant::now();
}
