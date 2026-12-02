//! Secret scalars, and the verification every candidate must pass.
//!
//! The device walks public keys only. Each candidate it reports is rebuilt here
//! from the host's own scalar, re-derived with `curve25519-dalek`, re-addressed,
//! re-matched, and made to sign, so a miscompiled kernel or a flipped bit can
//! waste time but can never produce a key file that disagrees with its address.

use anyhow::{Context, Result, ensure};
use curve25519_dalek::{EdwardsPoint, Scalar};
use ed25519_dalek::{Signature, Verifier, VerifyingKey};

use crate::address::{OnionAddress, PUBLIC_KEY_LEN};
use crate::pattern::Prefix;

pub const SCALAR_LEN: usize = 32;

const NONCE_LEN: usize = 32;

/// Consecutive keys in a walk differ by 8 in the scalar, keeping its three
/// low bits clear as Ed25519 clamping requires.
const STEP: i128 = 8;

const PROBE_MESSAGE: &[u8] = b"leek key self-check";

/// A clamped Ed25519 scalar: a little-endian integer in `[2^254, 2^255)` with
/// its low three bits clear.
#[derive(Clone)]
pub struct SecretScalar([u8; SCALAR_LEN]);

/// A key in the expanded form Tor stores: the scalar, then a nonce prefix.
pub struct ExpandedKey {
    scalar: SecretScalar,
    nonce: [u8; NONCE_LEN],
}

/// A key that passed every check, with its public key and address.
pub struct VerifiedKey {
    key: ExpandedKey,
    public_key: [u8; PUBLIC_KEY_LEN],
    address: OnionAddress,
}

impl SecretScalar {
    /// A random walk origin, placed so that no reachable walk can leave the
    /// clamped range.
    ///
    /// Bit 252 is set and bit 253 cleared on top of the usual clamping, which
    /// puts the origin in `[2^254 + 2^252, 2^254 + 2^253)`: at least 2^252 from
    /// either edge, against walks that move far less than 2^90.
    pub fn random_origin() -> Result<Self> {
        let mut bytes = [0u8; SCALAR_LEN];
        getrandom::fill(&mut bytes).context("reading the system random source")?;

        bytes[0] &= 0b1111_1000;
        bytes[31] &= 0b0001_1111;
        bytes[31] |= 0b0101_0000;

        Ok(Self(bytes))
    }

    /// This scalar plus `steps` walk steps of 8.
    pub fn step(&self, steps: i128) -> Result<Self> {
        let delta = steps.checked_mul(STEP).context("walk offset overflows")?;
        let limbs = add_signed(self.limbs(), delta);

        let mut bytes = [0u8; SCALAR_LEN];
        let (chunks, _) = bytes.as_chunks_mut::<8>();
        for (chunk, limb) in chunks.iter_mut().zip(limbs) {
            *chunk = limb.to_le_bytes();
        }

        let stepped = Self(bytes);
        ensure!(
            stepped.is_clamped(),
            "the walk left the clamped scalar range"
        );

        Ok(stepped)
    }

    pub fn as_bytes(&self) -> &[u8; SCALAR_LEN] {
        &self.0
    }

    /// The compressed public key, derived with `curve25519-dalek`.
    pub fn public_key(&self) -> [u8; PUBLIC_KEY_LEN] {
        EdwardsPoint::mul_base(&self.to_dalek())
            .compress()
            .to_bytes()
    }

    fn to_dalek(&self) -> Scalar {
        Scalar::from_bytes_mod_order(self.0)
    }

    fn is_clamped(&self) -> bool {
        let low_bits_clear = self.0[0] & 0b0000_0111 == 0;
        let top_bits = self.0[31] & 0b1100_0000;

        low_bits_clear && top_bits == 0b0100_0000
    }

    fn limbs(&self) -> [u64; 4] {
        let mut limbs = [0u64; 4];
        let (chunks, _) = self.0.as_chunks::<8>();
        for (limb, chunk) in limbs.iter_mut().zip(chunks) {
            *limb = u64::from_le_bytes(*chunk);
        }
        limbs
    }
}

/// `value + delta` on a 256-bit little-endian integer.
fn add_signed(value: [u64; 4], delta: i128) -> [u64; 4] {
    let magnitude = delta.unsigned_abs();
    let operand = [magnitude as u64, (magnitude >> 64) as u64, 0, 0];

    let mut out = [0u64; 4];
    let mut carry = false;

    for index in 0..4 {
        let (partial, first) = if delta >= 0 {
            value[index].overflowing_add(operand[index])
        } else {
            value[index].overflowing_sub(operand[index])
        };

        let (result, second) = if delta >= 0 {
            partial.overflowing_add(u64::from(carry))
        } else {
            partial.overflowing_sub(u64::from(carry))
        };

        out[index] = result;
        carry = first || second;
    }

    out
}

impl ExpandedKey {
    /// Pair a scalar with a fresh random nonce prefix. The nonce only has to be
    /// secret and fixed for the key; it need not come from the same hash.
    pub fn new(scalar: SecretScalar) -> Result<Self> {
        let mut nonce = [0u8; NONCE_LEN];
        getrandom::fill(&mut nonce).context("reading the system random source")?;

        Ok(Self {
            scalar,
            nonce,
        })
    }

    /// The 64 bytes Tor stores: scalar, then nonce.
    pub fn to_bytes(&self) -> [u8; SCALAR_LEN + NONCE_LEN] {
        let mut bytes = [0u8; SCALAR_LEN + NONCE_LEN];
        bytes[..SCALAR_LEN].copy_from_slice(self.scalar.as_bytes());
        bytes[SCALAR_LEN..].copy_from_slice(&self.nonce);
        bytes
    }

    fn sign(&self, message: &[u8], public_key: &VerifyingKey) -> Signature {
        let hazmat = ed25519_dalek::hazmat::ExpandedSecretKey {
            scalar: self.scalar.to_dalek(),
            hash_prefix: self.nonce,
        };

        ed25519_dalek::hazmat::raw_sign::<sha2::Sha512>(&hazmat, message, public_key)
    }
}

/// What re-deriving a candidate from the device showed.
pub enum Verification {
    /// A real match, with a key proven to work.
    Verified(VerifiedKey),
    /// Its true address starts with none of the prefixes.
    ///
    /// The device tests an approximation of each key that is wrong for about
    /// one candidate in 4 * 10^8, and such a candidate lands on a prefix by
    /// chance about once in years of searching. Seeing this often instead
    /// means the kernel is broken.
    NotAMatch(OnionAddress),
}

impl VerifiedKey {
    /// Rebuild a reported candidate and prove it: its independently derived
    /// address starts with one of `prefixes`, and the key signs a message
    /// that verifies. A key that matches but cannot sign is an error.
    pub fn verify(scalar: SecretScalar, prefixes: &[Prefix]) -> Result<Verification> {
        let public_key = scalar.public_key();
        let address = OnionAddress::from_public_key(&public_key);

        if !prefixes.iter().any(|prefix| prefix.matches(&address)) {
            return Ok(Verification::NotAMatch(address));
        }

        let key = ExpandedKey::new(scalar)?;
        let verifying_key =
            VerifyingKey::from_bytes(&public_key).context("the derived public key is invalid")?;

        let signature = key.sign(PROBE_MESSAGE, &verifying_key);
        verifying_key
            .verify(PROBE_MESSAGE, &signature)
            .context("the key failed to verify its own signature")?;

        Ok(Verification::Verified(Self {
            key,
            public_key,
            address,
        }))
    }

    pub fn key(&self) -> &ExpandedKey {
        &self.key
    }

    pub fn public_key(&self) -> &[u8; PUBLIC_KEY_LEN] {
        &self.public_key
    }

    pub fn address(&self) -> &OnionAddress {
        &self.address
    }
}
