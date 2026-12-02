//! Compiling the CUDA kernels with NVRTC.
//!
//! Compilation takes seconds, and its output depends only on the source, the
//! options and the GPU architecture, so the PTX is cached under all three.

use anyhow::{Result, anyhow};
use cudarc::nvrtc::{CompileError, CompileOptions, Ptx, compile_ptx_with_opts};

use crate::cache;

/// Kernel sources, concatenated in dependency order.
const SOURCES: [&str; 3] = [
    include_str!("kernel/field.cuh"),
    include_str!("kernel/curve.cuh"),
    include_str!("kernel/search.cu"),
];

const CACHE_KIND: &str = "ptx";

pub const BLOCK_SIZE: u32 = 256;

/// Values compiled into the kernel as preprocessor definitions.
pub struct KernelDefines {
    pub half: u32,
    pub min_blocks: u32,
}

impl KernelDefines {
    fn options(&self) -> Vec<String> {
        [
            ("HALF", self.half),
            ("BLOCK_SIZE", BLOCK_SIZE),
            ("MIN_BLOCKS", self.min_blocks),
        ]
        .into_iter()
        .map(|(name, value)| format!("-D{name}={value}"))
        .collect()
    }
}

/// The complete kernel source, which anything derived from the kernels
/// should be cached under.
pub fn source() -> String {
    SOURCES.join("\n")
}

/// PTX for a GPU of the given compute capability, from the cache if possible.
pub fn compile(compute_capability: (i32, i32), defines: &KernelDefines) -> Result<Ptx> {
    let (major, minor) = compute_capability;
    let source = source();

    let mut options = vec![
        format!("--gpu-architecture=compute_{major}{minor}"),
        "--std=c++17".to_string(),
    ];
    options.extend(defines.options());

    let cache_key = (&source, &options);

    if let Some(ptx) = cache::read(CACHE_KIND, &cache_key) {
        return Ok(Ptx::from_src(ptx));
    }

    let compile_options = CompileOptions {
        options: options.clone(),
        ..Default::default()
    };

    let ptx = compile_ptx_with_opts(&source, compile_options).map_err(describe)?;
    cache::write(CACHE_KIND, &cache_key, &ptx.to_src());

    Ok(ptx)
}

fn describe(error: CompileError) -> anyhow::Error {
    match error {
        CompileError::CompileError {
            log,
            ..
        } => {
            anyhow!("compiling the kernel failed:\n{}", log.to_string_lossy())
        }
        other => anyhow!("compiling the kernel failed: {other:?}"),
    }
}
