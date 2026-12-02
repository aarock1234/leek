//! leek: a CUDA vanity address generator for Tor v3 onion services.

mod address;
mod cache;
mod compile;
mod gpu;
mod key;
mod keyfile;
mod pattern;
mod progress;
mod search;
mod tune;
mod walk;

use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand};

use crate::pattern::Prefix;
use crate::search::SearchOptions;

#[derive(Parser, Debug)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Find keys whose address starts with a prefix.
    Search(SearchArgs),
}

#[derive(clap::Args, Debug)]
struct SearchArgs {
    /// Prefix to search for, in base32 (a-z, 2-7). Repeat to search several.
    #[arg(long = "prefix", required = true, value_parser = Prefix::parse)]
    prefixes: Vec<Prefix>,

    /// Directory to write keys into, one `<address>.onion` folder each.
    #[arg(long, short)]
    out: PathBuf,

    /// Stop after this many keys. Zero runs until interrupted.
    #[arg(long, default_value_t = 1)]
    count: u64,

    /// Stop after searching this many seconds and report the rate.
    #[arg(long)]
    seconds: Option<u64>,

    /// Offsets per side of each batch, an even number; a batch covers
    /// 2 * half + 1 keys and needs 16 bytes of device memory per key per walk.
    #[arg(long, default_value_t = 1024, value_parser = parse_half)]
    half: u32,

    /// Concurrent walks. Defaults to exactly what the GPU keeps resident.
    #[arg(long)]
    threads: Option<u32>,

    /// Blocks of 256 threads each multiprocessor must fit. Higher values cap
    /// registers per thread, trading spills for occupancy. Defaults to
    /// whichever is fastest on this GPU, measured once and remembered.
    #[arg(long)]
    min_blocks: Option<u32>,

    /// Measure the fastest --min-blocks again instead of using the remembered one.
    #[arg(long)]
    retune: bool,

    /// Target milliseconds per kernel launch.
    #[arg(long, default_value_t = 400)]
    launch_ms: u64,

    /// Print only the addresses found.
    #[arg(long, short)]
    quiet: bool,
}

/// The kernel pairs offsets up into two chains, so it needs an even number.
fn parse_half(text: &str) -> Result<u32, String> {
    let half: u32 = text
        .parse()
        .map_err(|_| format!("'{text}' is not a number"))?;

    if half == 0 || !half.is_multiple_of(2) {
        return Err(format!("{half} is not a positive even number"));
    }

    Ok(half)
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Search(args) => {
            let options = SearchOptions {
                prefixes: args.prefixes,
                out_dir: args.out,
                count: (args.count > 0).then_some(args.count),
                duration: args.seconds.map(Duration::from_secs),
                half: args.half,
                threads: args.threads,
                min_blocks: args.min_blocks,
                retune: args.retune,
                launch_time: Duration::from_millis(args.launch_ms),
                quiet: args.quiet,
            };

            search::run(&options)
        }
    }
}
