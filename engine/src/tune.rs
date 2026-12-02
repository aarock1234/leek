//! Choosing the register cap that is fastest on this GPU.
//!
//! Capping the search kernel's registers lets more blocks of threads share a
//! multiprocessor. That puts more walks in flight, which hides memory latency,
//! but the compiler must then spill values to memory, which costs
//! instructions. Which side wins depends on the card, measured here in
//! billions of keys per second:
//!
//! | GPU | 1 block | 2 blocks | 3 blocks |
//! |---|---|---|---|
//! | RTX 5080 | 9.6 | 10.5 | 10.9 |
//! | RTX PRO 6000 Blackwell | 23.5 | 25.1 | 24.3 |
//!
//! A card running at its power limit, as the PRO 6000 does, pays for every
//! spilled instruction in watts and so prefers fewer blocks than a card that
//! is mostly waiting on memory.
//!
//! So the candidates are timed once per GPU and kernel, and the winner is
//! cached. Keys found while timing are discarded.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::cache;
use crate::compile;
use crate::gpu::{self, Device, DeviceConfig};
use crate::pattern::Filter;
use crate::walk::WalkLayout;

/// Blocks per multiprocessor to try. Four leaves the kernel 64 registers,
/// where spilling costs more than the extra walks return on every card tried.
const CANDIDATES: [u32; 3] = [1, 2, 3];

const CACHE_KIND: &str = "tune";

/// Each candidate is timed over several launches and scored on its fastest,
/// because other programs sharing the GPU can only slow a launch down. The
/// launches are short enough to stay well under the Windows display-driver
/// watchdog.
const LAUNCHES: u32 = 4;
const LAUNCH_TIME: Duration = Duration::from_millis(250);

pub struct TuneRequest<'a> {
    pub layout: &'a WalkLayout,
    pub filters: &'a [Filter],
    pub threads: Option<u32>,
    pub max_hits: u32,
    /// Measure again even if a choice is cached.
    pub retune: bool,
    pub quiet: bool,
}

/// The fastest `min_blocks` for this GPU, measured unless already cached.
pub fn min_blocks(request: &TuneRequest) -> Result<u32> {
    let device_name = gpu::device_name()?;
    let cache_key = (
        compile::source(),
        &device_name,
        request.layout.half(),
        request.threads,
    );

    if !request.retune
        && let Some(cached) = cache::read(CACHE_KIND, &cache_key)
        && let Ok(min_blocks) = cached.trim().parse()
    {
        return Ok(min_blocks);
    }

    if !request.quiet {
        eprintln!("leek: tuning for {device_name}, which happens once");
    }

    let mut fastest: Option<(u32, f64)> = None;

    for min_blocks in CANDIDATES {
        let rate = measure(request, min_blocks)?;

        if !request.quiet {
            eprintln!(
                "  {min_blocks} blocks per multiprocessor: {:.2} G/s",
                rate / 1e9
            );
        }

        if fastest.is_none_or(|(_, fastest_rate)| rate > fastest_rate) {
            fastest = Some((min_blocks, rate));
        }
    }

    let (min_blocks, _) = fastest.context("no register cap could be measured")?;
    cache::write(CACHE_KIND, &cache_key, &min_blocks.to_string());

    Ok(min_blocks)
}

/// Keys per second with the kernel compiled for `min_blocks`.
fn measure(request: &TuneRequest, min_blocks: u32) -> Result<f64> {
    let config = DeviceConfig {
        threads: request.threads,
        min_blocks,
        max_hits: request.max_hits,
    };
    let mut device = Device::open(&config, request.layout, request.filters)?;

    let keys_per_batch = u64::from(device.info().threads) * request.layout.candidates_per_batch();

    // The first launch pays one-time costs; the second sizes the timed ones.
    timed_launch(&mut device, 1)?;
    let one_batch = timed_launch(&mut device, 1)?;

    let batches = (LAUNCH_TIME.as_secs_f64() / one_batch.as_secs_f64().max(1e-6))
        .clamp(1.0, f64::from(u32::MAX)) as u32;

    let mut fastest = Duration::MAX;
    for _ in 0..LAUNCHES {
        fastest = fastest.min(timed_launch(&mut device, batches)?);
    }

    let keys = keys_per_batch * u64::from(batches);

    Ok(keys as f64 / fastest.as_secs_f64())
}

fn timed_launch(device: &mut Device, batches: u32) -> Result<Duration> {
    let started = Instant::now();

    device.launch(batches)?;
    device.collect()?;

    Ok(started.elapsed())
}
