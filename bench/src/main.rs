//! Benchmarks Tor v3 vanity generators by counting the keys they actually write.

mod catalog;
mod measure;
mod prefix;
mod report;
mod session;

use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::Parser;

use crate::catalog::Catalog;
use crate::measure::Measurement;
use crate::prefix::Prefix;
use crate::session::Session;

/// Run every generator in turn on the same prefix and compare real throughput.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Cli {
    /// Random prefix length per round. Each character is 5 bits of difficulty.
    #[arg(long, default_value_t = 6)]
    length: usize,

    /// Search this exact prefix every round instead of a random one.
    #[arg(long, conflicts_with = "length")]
    prefix: Option<String>,

    /// Seconds each tool runs per round, start-up included.
    #[arg(long, default_value_t = 60)]
    seconds: u64,

    /// Rounds to run. Tools take turns within a round, so drift is shared.
    #[arg(long, default_value_t = 3)]
    rounds: usize,

    /// Seconds of unscored warm-up per tool, so compile and tuning caches fill.
    #[arg(long, default_value_t = 20)]
    warmup_seconds: u64,

    /// Only run these tools, by name from the catalog.
    #[arg(long, value_delimiter = ',')]
    tools: Vec<String>,

    /// The catalog of tools to run.
    #[arg(long, default_value = "tools.toml")]
    catalog: PathBuf,

    /// Where session directories are created.
    #[arg(long, default_value = "runs")]
    runs_dir: PathBuf,

    /// Keep generated key directories instead of deleting them after counting.
    #[arg(long)]
    keep_keys: bool,

    /// Shortest prefix in the expected-time table.
    #[arg(long, default_value_t = 5)]
    table_from: usize,

    /// Longest prefix in the expected-time table.
    #[arg(long, default_value_t = 12)]
    table_to: usize,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let fixed_prefix = cli.prefix.as_deref().map(Prefix::parse).transpose()?;
    let catalog = Catalog::load(&cli.catalog)?.select(&cli.tools)?;
    let mut session = Session::create(&cli.runs_dir, catalog.search_path()?, cli.keep_keys)?;

    let draw_prefix = || match &fixed_prefix {
        Some(prefix) => prefix.clone(),
        None => Prefix::random(cli.length),
    };

    println!("writing results to {}", session.root().display());

    if cli.warmup_seconds > 0 {
        let duration = Duration::from_secs(cli.warmup_seconds);

        for tool in &catalog.tools {
            let outcome = session.run("warmup", tool, &draw_prefix(), duration)?;

            println!(
                "warmed up {} for {}s: {} hits",
                tool.name, cli.warmup_seconds, outcome.hits
            );
        }
    }

    let duration = Duration::from_secs(cli.seconds);
    let mut measurements = Vec::new();

    for round in 1..=cli.rounds {
        let prefix = draw_prefix();
        println!(
            "round {round}/{}: prefix {prefix} ({} bits)",
            cli.rounds,
            prefix.difficulty_bits()
        );

        // Rotate the starting tool each round so none always runs first or last.
        let tools = &catalog.tools;
        let order = (0..tools.len()).map(|offset| &tools[(round - 1 + offset) % tools.len()]);

        for tool in order {
            let outcome = session.run(&format!("r{round:02}"), tool, &prefix, duration)?;

            let measurement = Measurement {
                tool: tool.name.clone(),
                round,
                prefix: prefix.clone(),
                outcome,
            };

            println!(
                "  {:<14} {:>6} hits in {:>5.1}s  {}",
                tool.name,
                outcome.hits,
                outcome.elapsed.as_secs_f64(),
                report::format_rate(measurement.rate())
            );

            session.record(tool, &measurement)?;
            measurements.push(measurement);
        }
    }

    let summaries = report::summarize(&catalog.tools, &measurements);

    println!();
    report::print_rates(&summaries);
    report::print_expected_times(&summaries, cli.table_from..=cli.table_to);

    Ok(())
}
