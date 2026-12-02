//! Driving the CUDA kernels in `kernel/`.
//!
//! Into the device go public points and prefix filters; out come positions of
//! candidates. Walk state lives on the device between launches, so a launch
//! simply continues every walk for a number of batches.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};

use crate::compile::{BLOCK_SIZE, KernelDefines, compile};
use crate::pattern::Filter;
use crate::walk::WalkLayout;

/// The CUDA device searches run on.
const DEVICE_ORDINAL: usize = 0;

/// 32-bit words in one field element, and in the device structs built from them.
const FE_WORDS: usize = 8;
const BASE_WORDS: usize = 4 * FE_WORDS;
const NIELS_WORDS: usize = 3 * FE_WORDS;
const HIT_WORDS: usize = 4;

// Must match the STATUS_ bits in `kernel/search.cu`.
const STATUS_BAD_POINT: u32 = 1;
const STATUS_SINGULAR: u32 = 2;
const STATUS_OVERFLOW: u32 = 4;

pub struct DeviceConfig {
    /// Concurrent walks; defaults to exactly what the GPU keeps resident.
    pub threads: Option<u32>,
    /// Blocks per multiprocessor the search kernel must fit, which caps its
    /// registers per thread.
    pub min_blocks: u32,
    /// Candidates the device may report per launch before it drops some.
    pub max_hits: u32,
}

/// What the device turned out to be, for the start-up report.
pub struct DeviceInfo {
    pub name: String,
    pub multiprocessors: u32,
    pub threads: u32,
    pub registers: i32,
    pub local_bytes: i32,
}

/// A candidate as the device reports it: batch is relative to the launch.
#[derive(Debug, Clone, Copy)]
pub struct DeviceHit {
    pub thread: u32,
    pub batch: u32,
    pub step: i32,
}

pub struct Device {
    stream: Arc<CudaStream>,
    search: CudaFunction,
    info: DeviceInfo,

    states: CudaSlice<u32>,
    table_x: CudaSlice<u32>,
    table_w: CudaSlice<u32>,
    table_v: CudaSlice<u32>,
    table_w2: CudaSlice<u32>,
    giant: CudaSlice<u32>,
    filters: CudaSlice<u64>,
    num_filters: u32,

    hits: CudaSlice<u32>,
    hit_count: CudaSlice<u32>,
    status: CudaSlice<u32>,
    max_hits: u32,
}

/// The GPU's model name, such as `NVIDIA GeForce RTX 5080`.
pub fn device_name() -> Result<String> {
    Ok(open_context()?.name()?)
}

fn open_context() -> Result<Arc<CudaContext>> {
    CudaContext::new(DEVICE_ORDINAL)
        .with_context(|| format!("opening CUDA device {DEVICE_ORDINAL}"))
}

impl Device {
    /// Compile the kernels for the GPU present, build the offset table, and
    /// place every walk at its start.
    pub fn open(config: &DeviceConfig, layout: &WalkLayout, filters: &[Filter]) -> Result<Self> {
        let context = open_context()?;
        let stream = context.default_stream();

        let defines = KernelDefines {
            half: layout.half(),
            min_blocks: config.min_blocks,
        };

        let ptx = compile(context.compute_capability()?, &defines)?;
        let module = context.load_module(ptx)?;

        let search = module.load_function("leek_search")?;
        let build_table = module.load_function("leek_build_table")?;
        let start_walks = module.load_function("leek_start_walks")?;

        let multiprocessors =
            context.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let resident_blocks =
            search.occupancy_max_active_blocks_per_multiprocessor(BLOCK_SIZE, 0, None)?;
        let threads = config
            .threads
            .unwrap_or(multiprocessors * resident_blocks * BLOCK_SIZE);

        let info = DeviceInfo {
            name: context.name()?,
            multiprocessors,
            threads,
            registers: search.num_regs()?,
            local_bytes: search.local_size_bytes()?,
        };

        let half = layout.half() as usize;
        let flat_filters: Vec<u64> = filters
            .iter()
            .flat_map(|filter| [filter.mask, filter.target])
            .collect();

        let mut device = Self {
            search,
            info,
            states: stream.alloc_zeros(threads as usize * BASE_WORDS)?,
            table_x: stream.alloc_zeros(half * FE_WORDS)?,
            table_w: stream.alloc_zeros(half * FE_WORDS)?,
            table_v: stream.alloc_zeros(half * FE_WORDS)?,
            table_w2: stream.alloc_zeros(half * FE_WORDS)?,
            giant: stream.alloc_zeros(NIELS_WORDS)?,
            filters: stream.clone_htod(&flat_filters)?,
            num_filters: u32::try_from(filters.len())?,
            hits: stream.alloc_zeros(config.max_hits as usize * HIT_WORDS)?,
            hit_count: stream.alloc_zeros(1)?,
            status: stream.alloc_zeros(1)?,
            max_hits: config.max_hits,
            stream,
        };

        device.build_table(&build_table, layout)?;
        device.start_walks(&start_walks, layout)?;

        Ok(device)
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Continue every walk for `batches` batches, without waiting.
    pub fn launch(&mut self, batches: u32) -> Result<()> {
        self.stream.memset_zeros(&mut self.hit_count)?;
        self.stream.memset_zeros(&mut self.status)?;

        let threads = self.info.threads;
        let mut launch = self.stream.launch_builder(&self.search);
        launch
            .arg(&mut self.states)
            .arg(&threads)
            .arg(&batches)
            .arg(&self.table_x)
            .arg(&self.table_w)
            .arg(&self.table_v)
            .arg(&self.table_w2)
            .arg(&self.giant)
            .arg(&self.filters)
            .arg(&self.num_filters)
            .arg(&mut self.hits)
            .arg(&mut self.hit_count)
            .arg(&self.max_hits)
            .arg(&mut self.status);

        // Safety: the arguments match `leek_search` in order and type, and every
        // buffer was allocated at the size the kernel indexes.
        unsafe { launch.launch(grid_for(threads)) }?;

        Ok(())
    }

    /// Wait for the launch and read back its candidates.
    pub fn collect(&mut self) -> Result<Vec<DeviceHit>> {
        self.stream.synchronize()?;
        self.check_status()?;

        let found = self.stream.clone_dtoh(&self.hit_count)?[0];
        let kept = found.min(self.max_hits) as usize;

        if kept == 0 {
            return Ok(Vec::new());
        }

        let words = self.stream.clone_dtoh(&self.hits)?;
        let (records, _) = words.as_chunks::<HIT_WORDS>();

        let hits = records
            .iter()
            .take(kept)
            .map(|&[thread, batch, step, _filter]| DeviceHit {
                thread,
                batch,
                step: step as i32,
            })
            .collect();

        Ok(hits)
    }

    fn build_table(&mut self, kernel: &CudaFunction, layout: &WalkLayout) -> Result<()> {
        let step_point = self.stream.clone_htod(&layout.step_point())?;

        let mut launch = self.stream.launch_builder(kernel);
        launch
            .arg(&mut self.table_x)
            .arg(&mut self.table_w)
            .arg(&mut self.table_v)
            .arg(&mut self.table_w2)
            .arg(&mut self.giant)
            .arg(&step_point)
            .arg(&mut self.status);

        let single_thread = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };

        // Safety: matches `leek_build_table`; the tables hold `half` entries.
        unsafe { launch.launch(single_thread) }?;

        self.stream.synchronize()?;
        self.check_status()
    }

    fn start_walks(&mut self, kernel: &CudaFunction, layout: &WalkLayout) -> Result<()> {
        let origin = self.stream.clone_htod(&layout.origin_point())?;
        let stride = self.stream.clone_htod(&layout.stride_point())?;
        let threads = self.info.threads;

        let mut launch = self.stream.launch_builder(kernel);
        launch
            .arg(&mut self.states)
            .arg(&threads)
            .arg(&origin)
            .arg(&stride)
            .arg(&mut self.status);

        // Safety: matches `leek_start_walks`; `states` holds one base per thread.
        unsafe { launch.launch(grid_for(threads)) }?;

        self.stream.synchronize()?;
        self.check_status()
    }

    fn check_status(&self) -> Result<()> {
        let status = self.stream.clone_dtoh(&self.status)?[0];

        if status & STATUS_BAD_POINT != 0 {
            bail!(
                "the device could not decode a point the host sent; the field arithmetic is broken"
            );
        }

        if status & STATUS_SINGULAR != 0 {
            bail!(
                "a batch denominator vanished, which a valid walk cannot do; suspect the arithmetic"
            );
        }

        if status & STATUS_OVERFLOW != 0 {
            eprintln!("warning: more candidates than the hit buffer holds; some were dropped");
        }

        Ok(())
    }
}

impl Drop for Device {
    /// A launch may still be running when a search stops. Wait for it, so no
    /// kernel outlives the buffers it reads and writes.
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

fn grid_for(threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (threads.div_ceil(BLOCK_SIZE), 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: 0,
    }
}
