# leek

[![CI](https://github.com/aarock1234/leek/actions/workflows/ci.yaml/badge.svg)](https://github.com/aarock1234/leek/actions/workflows/ci.yaml)
[![License](https://img.shields.io/badge/License-MIT-blue)](LICENSE)
![Rust](https://img.shields.io/badge/rust-1.88%2B-orange)
![CUDA](https://img.shields.io/badge/GPU-NVIDIA_CUDA-76b900)

leek finds [Tor onion service](https://community.torproject.org/onion-services/) addresses that start with text you choose, using an NVIDIA GPU. It checked 23.9 billion keys per second on an RTX PRO 6000 Blackwell, about twice the rate of the two generators it raced.

```console
$ leek search --prefix leekgpu --out keys
leek: searching for leekgpu, which 1 key in 34.4 billion matches
  NVIDIA GeForce RTX 5080, 84 SMs, 64512 walks, 80 registers, 32 KB local memory per walk
  2049 candidates per batch, one inversion each
leekgpuj7fizbuffwiwhmolyfz2vpucsyipeqyito22n3xtfex4cbfyd.onion
  written to keys/leekgpuj7fizbuffwiwhmolyfz2vpucsyipeqyito22n3xtfex4cbfyd.onion
```

## Install

leek needs an NVIDIA GPU with a current driver, and NVRTC, NVIDIA's runtime compiler. Pick one of three ways to get the binary:

- **Download it**: take the Windows or Linux archive from the [latest release](https://github.com/aarock1234/leek/releases/latest) and check it against `SHA256SUMS`
- **Install it with Cargo**: `cargo install --locked --git https://github.com/aarock1234/leek leek`
- **Build it from source**: run `cargo build --release` in the repository root; the binary is `target/release/leek`

The last two need [Rust](https://rustup.rs) 1.88 or newer. The Linux download needs glibc 2.39 or newer, which Ubuntu 24.04 has.

### Where NVRTC comes from

NVRTC ships with the CUDA toolkit. On Windows the toolkit is optional: put `nvrtc64_130_0.dll` and `nvrtc-builtins64_131.dll` from NVIDIA's [NVRTC archive](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/windows-x86_64/) beside `leek.exe`. leek is tested with CUDA 13.1 on Windows and CUDA 12.8 on Linux.

## Usage

Search for one address and write its keys to `keys/`:

```sh
leek search --prefix yourname --out keys
```

| Option | Description |
| --- | --- |
| `--prefix abc` | Text the address must start with; repeat it to search several at once |
| `--out keys` | Where keys go, one `<address>.onion` folder each |
| `--count 5` | Stop after 5 keys; `0` runs until you press `Ctrl+C` |
| `--quiet` | Print only the addresses found |
| `--retune` | Time the kernel variants for this GPU again |

A prefix uses the letters `a` to `z` and the digits `2` to `7`, up to 12 characters. Each folder holds `hostname`, `hs_ed25519_public_key` and `hs_ed25519_secret_key`, ready to use as a Tor `HiddenServiceDir`. Tor 0.4.9.17 started an onion service from a leek key, and a page fetched through Tor from that address loaded.

The first run on a GPU takes a few seconds longer: leek compiles three variants of its kernel, times each, and remembers the fastest.

### Stopping and starting again

leek has no checkpoint to resume from, because a search has nothing to resume. Every key is an independent try, so a search you restart has the same expected time left as one that kept running. A checkpoint would also put the secret starting point on disk.

### How long a prefix takes

Each extra character multiplies the search by 32. These are averages, so a search can finish sooner or run several times longer:

| Characters | RTX 5080, 10 billion keys/s | RTX PRO 6000, 24 billion keys/s |
| --- | --- | --- |
| 6 | 0.1s | 0.05s |
| 7 | 3s | 1.4s |
| 8 | 2 minutes | 46s |
| 9 | 1 hour | 24 minutes |
| 10 | 1.3 days | 13 hours |
| 11 | 42 days | 17 days |

## Speed

In a race on one RTX PRO 6000 Blackwell Workstation card under Linux, leek checked about twice as many keys as the other two generators:

| Generator | Keys per second |
| --- | --- |
| leek | 23.9 billion |
| [prefix32](https://github.com/0xROOTPLS/Prefix32) 2.2.0 | 11.1 billion |
| [honion](https://github.com/Splinters-io/honion) | 10.4 billion |

The race ran two 30s rounds per generator, taking turns on the same random 6-character prefix. Each rate comes from the key folders a generator wrote to disk, not from its own counter.

Read the table with these limits in mind:

- honion's figure is its second round. In the first it was still compiling its kernel and scored 2.5 billion. honion's documentation reports 12.5 billion on this card model.
- Rented cards differ: a second card of the same model ran prefix32 20% slower.
- An RTX 5080 shared with desktop applications measured 9.7 to 11.6 billion on leek's own counter.

## How it works

Neighbouring keys differ by a fixed point, so each GPU thread walks from key to key by adding points. An address prefix depends only on a key's `y` coordinate, and each addition produces `y` as a fraction, so a batch of 2,049 keys shares one modular inversion.

Three changes make each key cheaper than in the generators leek raced:

- **Free denominators**: dividing the addition formula by `y1 * y2` turns each denominator into `r - w` or `r + w`, where `r` is computed once per batch and `w` is read from a table
- **One inversion per pair**: the denominators of `P + Q` and `P - Q` multiply to `r^2 - w^2`, which is also free, so leek inverts and stores one value per pair of keys
- **Only the bits it reads**: the prefix test reads 64 bits of each key, so the last multiplication computes only those, at about a third of the cost

That last shortcut misjudges about 1 candidate in 400 million. leek passes over those keys and never writes one.

### What the GPU can see

The GPU sees public points only. The CPU rebuilds every candidate the GPU reports from the secret scalar, derives the key again with [curve25519-dalek](https://github.com/dalek-cryptography/curve25519-dalek), checks the address against your prefix, and signs a message with the key before writing anything. A faulty GPU or a kernel bug can waste time, but it can't produce a key file that disagrees with its address.

Generated keys are real secrets. Generate your own, and never use a key someone else generated for you.

## Race it yourself

On a fresh Linux machine with an NVIDIA GPU and CUDA, one script installs Rust, fetches the other generators, builds everything and runs the race:

```sh
bash bench/race.sh
```

`onion-bench` is the harness behind it. To add a generator, add a `[[tool]]` entry to `bench/tools.toml` on Windows or `bench/tools.linux.toml` on Linux.

## Credits

leek builds on ideas that other projects published first:

- [mkp224o](https://github.com/cathugger/mkp224o): walking keys by point addition and batching the inversions
- [prefix32](https://github.com/0xROOTPLS/Prefix32): computing `y` for `P + Q` and `P - Q` together
- [honion](https://github.com/Splinters-io/honion): folding the next base point into the batch inversion, and scoring a benchmark by keys written

## License

[MIT](LICENSE)
