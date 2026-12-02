//! What a search prints about itself: the summary before it starts, and the
//! progress line while it runs.

use std::time::{Duration, Instant};

use crate::gpu::DeviceInfo;
use crate::pattern::{self, Prefix};
use crate::walk::WalkLayout;

/// How often the progress line is refreshed.
const REPORT_INTERVAL: Duration = Duration::from_secs(2);

/// Running totals of a search.
pub struct Progress {
    started: Instant,
    last_report: Instant,
    examined: u64,
    found: u64,
    /// Keys examined, on average, per key found.
    expected_attempts: f64,
}

impl Progress {
    pub fn start(prefixes: &[Prefix]) -> Self {
        Self {
            started: Instant::now(),
            last_report: Instant::now(),
            examined: 0,
            found: 0,
            expected_attempts: pattern::expected_attempts(prefixes),
        }
    }

    pub fn add_examined(&mut self, keys: u64) {
        self.examined += keys;
    }

    /// Count one more key found, returning the new total.
    pub fn add_found(&mut self) -> u64 {
        self.found += 1;
        self.found
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn report_is_due(&self) -> bool {
        self.last_report.elapsed() >= REPORT_INTERVAL
    }

    /// Print the progress line: totals, the rate, and how long a key takes on
    /// average at that rate.
    pub fn report(&mut self) {
        let seconds = self.elapsed().as_secs_f64();
        let rate = self.examined as f64 / seconds;

        eprintln!(
            "  {:>8.2} G examined  {:>6.2} G/s  {:>7.1}s  about {} per key  {} found",
            self.examined as f64 / 1e9,
            rate / 1e9,
            seconds,
            format_duration(self.expected_attempts / rate),
            self.found
        );

        self.last_report = Instant::now();
    }
}

/// Print what is being searched for, how unlikely it is, and what it runs on.
pub fn report_start(prefixes: &[Prefix], device: &DeviceInfo, layout: &WalkLayout) {
    let names: Vec<&str> = prefixes.iter().map(Prefix::as_str).collect();

    eprintln!(
        "leek: searching for {}, which 1 key in {} matches",
        names.join(", "),
        format_count(pattern::expected_attempts(prefixes))
    );
    eprintln!(
        "  {}, {} SMs, {} walks, {} registers, {} KB local memory per walk",
        device.name,
        device.multiprocessors,
        device.threads,
        device.registers,
        device.local_bytes / 1024
    );
    eprintln!(
        "  {} candidates per batch, one inversion each",
        layout.candidates_per_batch()
    );
}

/// A count in words, such as `34.4 billion`.
fn format_count(count: f64) -> String {
    const UNITS: [(f64, &str); 5] = [
        (1e15, "quadrillion"),
        (1e12, "trillion"),
        (1e9, "billion"),
        (1e6, "million"),
        (1e3, "thousand"),
    ];

    match UNITS.iter().find(|(scale, _)| count >= *scale) {
        Some((scale, unit)) => format!("{:.1} {unit}", count / scale),
        None => format!("{count:.0}"),
    }
}

/// A duration in the largest unit that keeps it readable, such as `1.7 minutes`.
fn format_duration(seconds: f64) -> String {
    const UNITS: [(f64, &str); 5] = [
        (365.25 * 86_400.0, "years"),
        (86_400.0, "days"),
        (3_600.0, "hours"),
        (60.0, "minutes"),
        (1.0, "seconds"),
    ];

    if !seconds.is_finite() {
        return "forever".to_string();
    }

    match UNITS.iter().find(|(scale, _)| seconds >= *scale) {
        Some((scale, unit)) => format!("{:.1} {unit}", seconds / scale),
        None => "under a second".to_string(),
    }
}
