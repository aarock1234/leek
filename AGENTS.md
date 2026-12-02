# Repository guidance

- This is a Cargo workspace. `engine/` is leek, the generator; `bench/` is onion-bench, the harness that races generators. Build both from the root with `cargo build --release`.
- Check a change with `cargo fmt --check` and `cargo clippy --release`. Never add, write, run, propose, or plan tests unless explicitly requested.
- Expand every nonempty struct literal to one field per line; `rustfmt.toml` enforces it. Write log and progress messages in lowercase except proper nouns.
- `engine/src/kernel/` holds the CUDA sources, compiled at run time by NVRTC and embedded with `include_str!`. `field.cuh` is arithmetic in GF(2^255 - 19), `curve.cuh` is the curve setup that runs once, and `search.cu` is the search loop. A carry chain must stay inside one `asm` statement, because the carry flag does not survive between statements.
- The host never trusts the device. `key.rs` rebuilds every reported candidate from the secret scalar and verifies it before `keyfile.rs` writes anything. Keep secrets out of everything sent to the GPU.
- `gpu.rs` mirrors the kernel's structs and status bits by hand. Change both sides together: the word counts at the top of `gpu.rs`, and the kernel argument lists.
- `tune.rs` picks the register cap per GPU by timing it, and `cache.rs` stores that choice and the compiled PTX under a hash of the kernel sources. A kernel edit invalidates both without any version bump.
- `search.rs` runs the loop and `progress.rs` owns everything a search prints. Keep formatting out of the loop.
- Releases are built by `.github/workflows/release.yaml` when a `v*.*.*` tag is pushed. Never upload a locally built binary: Rust embeds local file paths in it.
- A speed claim needs a measurement. Use `leek search --prefix zzzzzzzzzzzz --count 0 --seconds 20` for leek's own rate, alternate builds when comparing them, and use `bench/` to compare against other generators by keys written to disk.
- `tools/`, `runtime/`, `keys/` and `bench/runs/` are local only and ignored by git. Generated keys are real secrets and must never be committed.
