//! Which key every position in the search names.
//!
//! Thread `t` walks from `origin + t * THREAD_STRIDE` steps, and batch `b` of
//! its walk is centred `b * (2 * half + 1)` steps further on, covering `half`
//! steps either side. A step adds 8 to the scalar and 8B to the public key.

use curve25519_dalek::{EdwardsPoint, Scalar};

use crate::address::PUBLIC_KEY_LEN;
use crate::key::SecretScalar;

/// Steps between the starts of neighbouring threads' walks. At a billion keys
/// per second per thread a walk would take nine days to run into the next one.
const THREAD_STRIDE: u64 = 1 << 48;

/// Scalar difference of one walk step.
const STEP: u64 = 8;

/// A candidate the device reported, as a position in the walks.
#[derive(Debug, Clone, Copy)]
pub struct Position {
    pub thread: u32,
    /// Batches since the walks started, across all launches.
    pub batch: u64,
    /// Steps from the batch centre, in `-half..=half`.
    pub step: i32,
}

pub struct WalkLayout {
    origin: SecretScalar,
    half: u32,
}

impl WalkLayout {
    pub fn new(origin: SecretScalar, half: u32) -> Self {
        Self {
            origin,
            half,
        }
    }

    pub fn half(&self) -> u32 {
        self.half
    }

    pub fn candidates_per_batch(&self) -> u64 {
        2 * u64::from(self.half) + 1
    }

    /// Public key of the first thread's start.
    pub fn origin_point(&self) -> [u8; PUBLIC_KEY_LEN] {
        self.origin.public_key()
    }

    /// The public difference between neighbouring threads' starts.
    pub fn stride_point(&self) -> [u8; PUBLIC_KEY_LEN] {
        base_multiple(STEP * THREAD_STRIDE)
    }

    /// The public difference of one step, 8B.
    pub fn step_point(&self) -> [u8; PUBLIC_KEY_LEN] {
        base_multiple(STEP)
    }

    /// The secret scalar at `position`, rebuilt from the origin.
    pub fn scalar_at(&self, position: Position) -> anyhow::Result<SecretScalar> {
        let thread_start = i128::from(position.thread) * i128::from(THREAD_STRIDE);
        let batch_centre = i128::from(position.batch) * i128::from(self.candidates_per_batch());
        let steps = thread_start + batch_centre + i128::from(position.step);

        self.origin.step(steps)
    }
}

fn base_multiple(multiple: u64) -> [u8; PUBLIC_KEY_LEN] {
    EdwardsPoint::mul_base(&Scalar::from(multiple))
        .compress()
        .to_bytes()
}
