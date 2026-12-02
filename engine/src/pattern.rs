//! Address prefixes, and the filters the device tests them with.

use std::fmt;

use anyhow::{Result, bail};

use crate::address::OnionAddress;

/// The RFC 4648 base32 alphabet, lowercase, as used in onion addresses.
const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";

const BITS_PER_CHARACTER: u32 = 5;

/// The device filter covers the first eight key bytes, so 12 characters (60
/// bits). Thirteen would take centuries to find on one card anyway.
pub const MAX_PREFIX_LEN: usize = 12;

/// A validated prefix of base32 characters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prefix(String);

/// How the device tests a prefix: `(low64 & mask) == target`, where `low64` is
/// the first eight bytes of the public key read as a little-endian integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Filter {
    pub mask: u64,
    pub target: u64,
}

impl Prefix {
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.to_ascii_lowercase();

        if text.is_empty() {
            bail!("the prefix is empty");
        }

        if text.len() > MAX_PREFIX_LEN {
            bail!("'{text}' is longer than {MAX_PREFIX_LEN} characters, which is beyond reach");
        }

        if let Some(invalid) = text.bytes().find(|byte| !ALPHABET.contains(byte)) {
            bail!(
                "'{}' is not in the base32 alphabet (a-z, 2-7); try o for 0, l for 1, s for 5 or z for 2",
                char::from(invalid)
            );
        }

        Ok(Self(text))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Bits a key must match by chance: one key in `2^bits` is a hit.
    pub fn difficulty_bits(&self) -> u32 {
        let length = u32::try_from(self.0.len()).expect("prefixes are at most 12 characters");

        length * BITS_PER_CHARACTER
    }

    /// The reference check, applied to an address derived on the host.
    pub fn matches(&self, address: &OnionAddress) -> bool {
        address.as_str().starts_with(&self.0)
    }

    /// The device filter for this prefix.
    ///
    /// Base32 reads the key bytes in order, most significant bit first, so the
    /// prefix fixes the top bits of the first eight bytes read big-endian. The
    /// device holds those bytes little-endian, so both words are byte-swapped.
    pub fn filter(&self) -> Filter {
        let bits = self.difficulty_bits();

        let value = self.0.bytes().fold(0u64, |value, character| {
            let index = ALPHABET
                .iter()
                .position(|&letter| letter == character)
                .expect("validated in parse");

            (value << BITS_PER_CHARACTER) | index as u64
        });

        let big_endian_mask = u64::MAX << (u64::BITS - bits);
        let big_endian_target = value << (u64::BITS - bits);

        Filter {
            mask: big_endian_mask.swap_bytes(),
            target: big_endian_target.swap_bytes(),
        }
    }
}

/// Keys examined, on average, before one matches any of `prefixes`.
///
/// Treats the prefixes as disjoint. Where one starts with another, this
/// counts their overlap twice and so reads slightly low.
pub fn expected_attempts(prefixes: &[Prefix]) -> f64 {
    let match_probability: f64 = prefixes
        .iter()
        .map(|prefix| 0.5f64.powi(prefix.difficulty_bits() as i32))
        .sum();

    1.0 / match_probability
}

impl fmt::Display for Prefix {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}
