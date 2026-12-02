//! Writing a hidden-service directory in the layout Tor reads.
//!
//! | file | contents |
//! |---|---|
//! | `hs_ed25519_secret_key` | `== ed25519v1-secret: type0 ==`, NUL-padded to 32 bytes, then the 64-byte expanded key |
//! | `hs_ed25519_public_key` | `== ed25519v1-public: type0 ==`, NUL-padded to 32 bytes, then the 32-byte public key |
//! | `hostname` | the address, `.onion`, and a newline |
//!
//! On Unix the directory is created `0700` and the files `0600`: Tor refuses a
//! hidden-service directory other users can read. Windows has no mode bits;
//! the files inherit the ACL of the user's directory.

use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::key::VerifiedKey;

const SECRET_TAG: &[u8] = b"== ed25519v1-secret: type0 ==";
const PUBLIC_TAG: &[u8] = b"== ed25519v1-public: type0 ==";
const TAG_LEN: usize = 32;

/// Write `<address>.onion/` under `parent`, refusing to replace an existing
/// directory, since that would destroy a key nobody can recover.
pub fn write_service_dir(parent: &Path, key: &VerifiedKey) -> Result<PathBuf> {
    let dir = parent.join(key.address().hostname());

    if dir.exists() {
        bail!(
            "{} already exists; refusing to overwrite a key",
            dir.display()
        );
    }

    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(&dir)
        .with_context(|| format!("creating {}", dir.display()))?;

    let secret = tagged(SECRET_TAG, &key.key().to_bytes());
    let public = tagged(PUBLIC_TAG, key.public_key());
    let hostname = format!("{}\n", key.address().hostname());

    write_atomically(&dir.join("hs_ed25519_secret_key"), &secret)?;
    write_atomically(&dir.join("hs_ed25519_public_key"), &public)?;
    write_atomically(&dir.join("hostname"), hostname.as_bytes())?;

    Ok(dir)
}

/// A fixed-width tag field, NUL-padded, followed by `body`.
fn tagged(tag: &[u8], body: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0u8; TAG_LEN];
    bytes[..tag.len()].copy_from_slice(tag);
    bytes.extend_from_slice(body);
    bytes
}

/// Write through a temporary file and rename it into place, so an interrupted
/// run leaves either nothing or the complete file.
fn write_atomically(path: &Path, contents: &[u8]) -> Result<()> {
    let file_name = path.file_name().context("key files have names")?;
    let temporary = path.with_file_name(format!(".{}.tmp", file_name.to_string_lossy()));

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);

    let mut file = options
        .open(&temporary)
        .with_context(|| format!("creating {}", temporary.display()))?;
    file.write_all(contents)?;
    file.sync_all()?;
    drop(file);

    fs::rename(&temporary, path).with_context(|| format!("writing {}", path.display()))
}
