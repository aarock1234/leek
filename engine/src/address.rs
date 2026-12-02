//! Tor v3 onion addresses.
//!
//! ```text
//! address  = base32(public_key || checksum || version)
//! checksum = SHA3-256(".onion checksum" || public_key || version)[..2]
//! version  = 3
//! ```

use std::fmt;

use sha3::{Digest, Sha3_256};

pub const PUBLIC_KEY_LEN: usize = 32;

const VERSION: u8 = 3;
const CHECKSUM_PREFIX: &[u8] = b".onion checksum";
const CHECKSUM_LEN: usize = 2;

/// The 56 base32 characters of an address, without `.onion`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnionAddress(String);

impl OnionAddress {
    pub fn from_public_key(public_key: &[u8; PUBLIC_KEY_LEN]) -> Self {
        let checksum = Sha3_256::new()
            .chain_update(CHECKSUM_PREFIX)
            .chain_update(public_key)
            .chain_update([VERSION])
            .finalize();

        let mut bytes = Vec::with_capacity(PUBLIC_KEY_LEN + CHECKSUM_LEN + 1);
        bytes.extend_from_slice(public_key);
        bytes.extend_from_slice(&checksum[..CHECKSUM_LEN]);
        bytes.push(VERSION);

        let encoded = data_encoding::BASE32_NOPAD.encode(&bytes);

        Self(encoded.to_ascii_lowercase())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The address as Tor writes it, such as `abc…xyz.onion`.
    pub fn hostname(&self) -> String {
        format!("{}.onion", self.0)
    }
}

impl fmt::Display for OnionAddress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}
