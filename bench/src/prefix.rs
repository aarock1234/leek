//! Onion address prefixes and how hard they are to find.

use std::fmt;

use anyhow::{Result, bail};
use rand::RngExt;

/// The RFC 4648 base32 alphabet, lowercase, as used in onion addresses.
const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";

/// Each base32 character fixes five bits of the public key.
const BITS_PER_CHARACTER: u32 = 5;

/// A prefix of base32 characters that an address must start with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prefix(String);

impl Prefix {
    /// Validate a prefix typed by the user.
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.to_ascii_lowercase();

        if text.is_empty() {
            bail!("the prefix is empty");
        }

        if let Some(invalid) = text.bytes().find(|byte| !ALPHABET.contains(byte)) {
            bail!(
                "'{}' is not in the base32 alphabet (a-z, 2-7); try o for 0, l for 1, s for 5 or z for 2",
                char::from(invalid)
            );
        }

        Ok(Self(text))
    }

    /// Draw a fresh prefix, so no round can benefit from an earlier one.
    pub fn random(length: usize) -> Self {
        let mut rng = rand::rng();

        let text = (0..length)
            .map(|_| char::from(ALPHABET[rng.random_range(0..ALPHABET.len())]))
            .collect();

        Self(text)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Bits a key must match by chance, so one in `2^bits` keys is a hit.
    pub fn difficulty_bits(&self) -> u32 {
        difficulty_bits(self.len())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Prefix {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Bits of difficulty for a prefix of `length` characters.
pub fn difficulty_bits(length: usize) -> u32 {
    let length = u32::try_from(length).expect("prefix lengths are tiny");

    length * BITS_PER_CHARACTER
}

/// Keys that must be examined, on average, per prefix of `length` characters.
pub fn expected_attempts(length: usize) -> f64 {
    2f64.powi(difficulty_bits(length) as i32)
}
